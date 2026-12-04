#!/usr/bin/env python
"""Curate ChEMBL 29 into DrugOOD-style IC50 assay datasets (real, large-n).

Products
--------
``{out}/all.csv``    single-target assay: the target with the most qualifying
                     molecules.  Cleanest semantics ("does this molecule
                     inhibit target T with IC50 <= 1 uM") and directly
                     comparable to BBBP/BACE, which are also single-endpoint.
``{out}/multi.csv``  union of the top-K targets, molecules de-duplicated and
                     labelled by the *median* activity across targets.  This is
                     the large-n arm: BBBP caps the scaffold-disjoint pool at
                     413 molecules, which is exactly why Sec. 7.21 could not go
                     past n=256.
``{pool}``           unique SMILES for the scope benchmark
                     (build_scope_bench.py), i.e. real chemistry on which
                     SMARTS atom/bond predicates give exact ground truth.

Protocol (stated, and copied into DATA_CARD.md):
  standard_type = 'IC50', standard_units = 'nM', standard_relation = '='
  label = 1 iff standard_value <= --threshold-nm (default 1000 nM)
  replicates are collapsed by median
  keep targets with >= --min-pos positives and >= --min-neg negatives
  MW <= --max-mw (a DrugOOD-style drug-likeness filter)

The scaffold split is NOT done here -- the CSV goes through build_molnet.py so
that the protocol is byte-identical to BBBP/BACE (group-disjoint Murcko
scaffolds, two-sided class quota).

Usage:
  python scripts/curate_chembl.py --db results/drugood/chembl_29/chembl_29_sqlite/chembl_29.db
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections import defaultdict

import numpy as np


def cols(con, table):
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def pick(have, *cands):
    for c in cands:
        if c in have:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="results/good/CHEMBL_IC50")
    ap.add_argument("--pool", default="results/drugood/chembl_pool.txt")
    ap.add_argument("--threshold-nm", type=float, default=1000.0)
    ap.add_argument("--min-pos", type=int, default=60)
    ap.add_argument("--min-neg", type=int, default=60)
    ap.add_argument("--max-mw", type=float, default=600.0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--target-type", default="SINGLE PROTEIN",
                    help="restrict to a ChEMBL target_type; the largest raw "
                         "targets are 'Unchecked'/'NON-PROTEIN TARGET' or cell "
                         "lines, which are not single endpoints")
    ap.add_argument("--pool-cap", type=int, default=200_000)
    args = ap.parse_args()

    if not os.path.exists(args.db):
        sys.exit(f"missing {args.db}")
    con = sqlite3.connect(args.db)

    have_tables = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    ca, ccs = cols(con, "activities"), cols(con, "compound_structures")
    cp = cols(con, "compound_properties") if "compound_properties" in have_tables else set()

    c_mol = pick(ca, "molregno")
    c_std = pick(ca, "standard_type")
    c_val = pick(ca, "standard_value")
    c_uni = pick(ca, "standard_units")
    c_rel = pick(ca, "standard_relation")
    c_tid = pick(ca, "tid", "target_chembl_id", "molregno")
    c_smi = pick(ccs, "canonical_smiles")
    c_mw = pick(cp, "mw_freebase") if cp else None
    print(f"columns: mol={c_mol} type={c_std} val={c_val} units={c_uni} "
          f"rel={c_rel} tid={c_tid} smiles={c_smi} mw={c_mw}")

    where = [f"a.{c_std} = 'IC50'", f"a.{c_val} IS NOT NULL"]
    if c_uni:
        where.append(f"a.{c_uni} = 'nM'")
    if c_rel:
        where.append(f"(a.{c_rel} = '=' OR a.{c_rel} IS NULL)")
    # In the real dump `tid` lives on assays, not on activities -- join when the
    # activity table does not carry a target id itself.
    if "tid" in cols(con, "activities") or "target_chembl_id" in ca:
        frm = "activities a"
        tid_expr = f"a.{c_tid}"
    else:
        frm = "activities a JOIN assays s ON s.assay_id = a.assay_id"
        tid_expr = "s.tid"
    if "target_dictionary" in have_tables:
        frm += " LEFT JOIN target_dictionary td ON td.tid = " + tid_expr
        if args.target_type:
            where.append(f"(td.target_type = '{args.target_type}' "
                         f"OR td.target_type IS NULL)")
    print(f"querying activities ({frm}, tid={tid_expr}) ...", flush=True)
    rows = con.execute(
        f"SELECT a.{c_mol}, a.{c_val}, {tid_expr} FROM {frm} "
        f"WHERE {' AND '.join(where)}").fetchall()
    print(f"  {len(rows):,} IC50 records")

    per_mol = defaultdict(list)
    mol_tid = {}
    for mol, val, tid in rows:
        try:
            v = float(val)
        except (TypeError, ValueError):
            continue
        if not v > 0:
            continue
        per_mol[mol].append(v)
        mol_tid.setdefault(mol, tid)

    name_of = {}
    if "target_dictionary" in have_tables:
        for tid, cid, nm in con.execute(
                "SELECT tid, chembl_id, pref_name FROM target_dictionary"):
            name_of[tid] = f"{cid} {nm or ''}".strip()

    print("fetching structures ...", flush=True)
    sel = f"m.molregno, m.{c_smi}"
    frm = "compound_structures m"
    if c_mw:
        sel += f", p.{c_mw}"
        frm += (" LEFT JOIN compound_properties p ON p.molregno = m.molregno")
    smiles, mw = {}, {}
    for rec in con.execute(f"SELECT {sel} FROM {frm}"):
        mol, smi = rec[0], rec[1]
        if not smi or len(smi) > 200 or "." in smi:      # drop salts/mixtures
            continue
        if c_mw and len(rec) > 2 and rec[2] is not None and float(rec[2]) > args.max_mw:
            continue
        smiles[mol] = smi
        if c_mw and len(rec) > 2 and rec[2] is not None:
            mw[mol] = float(rec[2])
    print(f"  {len(smiles):,} structures pass filters")

    # molecule -> median activity and its target
    by_tid = defaultdict(dict)
    for mol, vals in per_mol.items():
        if mol not in smiles:
            continue
        tid = mol_tid.get(mol)
        if tid is None:
            continue
        by_tid[tid][mol] = float(np.median(vals))

    stats = []
    for tid, d in by_tid.items():
        y = [int(v <= args.threshold_nm) for v in d.values()]
        npos = sum(y); nneg = len(y) - npos
        if npos >= args.min_pos and nneg >= args.min_neg:
            stats.append((len(y), tid, npos, nneg))
    stats.sort(reverse=True)
    if not stats:
        sys.exit("no target passes min_pos/min_neg")
    print(f"  {len(stats):,} targets pass filters; top:")
    for n, tid, p, q in stats[:12]:
        print(f"    tid={tid:>10} n={n:6d} pos={p:5d} neg={q:5d} "
              f"rate={p/n:.2f}  {name_of.get(tid, '')}")

    os.makedirs(args.out, exist_ok=True)

    # ---- A. single largest target -------------------------------------
    n0, tid0, p0, q0 = stats[0]
    with open(f"{args.out}/all.csv", "w", encoding="utf-8") as f:
        f.write("smiles,y,tid\n")
        for mol, v in sorted(by_tid[tid0].items()):
            f.write(f"{smiles[mol]},{int(v <= args.threshold_nm)},{tid0}\n")
    print(f"wrote all.csv: tid {tid0}, n={n0} (pos {p0}/neg {q0})")

    # ---- B. top-K union, median label per molecule --------------------
    topk = [t for _, t, _, _ in stats[:args.top_k]]
    merged = {}
    for tid in topk:
        for mol, v in by_tid[tid].items():
            merged.setdefault(mol, []).append(v)
    with open(f"{args.out}/multi.csv", "w", encoding="utf-8") as f:
        f.write("smiles,y,n_targets\n")
        for mol, vals in merged.items():
            f.write(f"{smiles[mol]},{int(np.median(vals) <= args.threshold_nm)},"
                    f"{len(vals)}\n")
    npos = sum(1 for v in merged.values() if np.median(v) <= args.threshold_nm)
    print(f"wrote multi.csv: {len(merged)} molecules over {len(topk)} targets "
          f"(pos {npos}, rate {npos/len(merged):.3f})")

    # ---- C. SMILES pool for the scope benchmark -----------------------
    os.makedirs(os.path.dirname(args.pool), exist_ok=True)
    uniq = sorted({smiles[m] for m in smiles})
    rng = np.random.RandomState(0)
    rng.shuffle(uniq)
    uniq = uniq[:args.pool_cap]
    with open(args.pool, "w", encoding="utf-8") as f:
        f.write("\n".join(uniq) + "\n")
    print(f"wrote pool {args.pool} ({len(uniq):,} SMILES)")

    with open(f"{args.out}/PROVENANCE.txt", "w", encoding="utf-8") as f:
        f.write(f"source_db={args.db}\n")
        f.write("standard_type=IC50 units=nM relation=='='\n")
        f.write(f"threshold_nm={args.threshold_nm}\n")
        f.write(f"min_pos={args.min_pos} min_neg={args.min_neg}\n")
        f.write(f"max_mw={args.max_mw}; salts/mixtures dropped; len(smiles)<=200\n")
        f.write(f"targets_passing={len(stats)}\n")
        f.write(f"single_target=tid{tid0} {name_of.get(tid0, '')} n={n0}\n")
        f.write(f"target_type_filter={args.target_type}\n")
        f.write(f"multi_target={' '.join(str(t) for t in topk)}\n")
        f.write(f"multi_n={len(merged)} pool={len(uniq)}\n")
        f.write("split=delegated to build_molnet.py (Murcko, group-disjoint)\n")
    print("DONE")


if __name__ == "__main__":
    main()
