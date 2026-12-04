"""Build the third real molecular benchmark: BBBP with a Murcko scaffold split.

DrugOOD's `lbap_core_ic50_scaffold` needs the 4.2 GB chembl_29 sqlite dump, whose
download stalls at ~10-70 KB/s from this host (see results/drugood/fetch2.log).
So the third real set is built here instead, from MoleculeNet **BBBP**
(2 039 compounds, 76% positive -- deliberately *balanced* relative to GOOD-HIV's
3.5%, which lets us test whether the "no gain" of §7.12 is a label-imbalance
artefact).

Split (standard scaffold OOD protocol):
  no_shift_train   80% of molecules, grouped by Murcko scaffold, 10% held out
  scaffold_id_test held-out molecules from the *same* scaffolds (ID probe)
  scaffold_test    the remaining 20% of molecules = scaffolds never seen in
                   training (this is the deployment domain: support + OOD probe)

Usage: python scripts/build_bbbp.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results/good/BBBP/raw/bbbp.csv")
OUT = os.path.join(ROOT, "results/good/BBBP/scaffold/processed")


def atom_feat(a):
    """9-d atom descriptor, matching the GOOD-HIV feature width."""
    hyb = a.GetHybridization()
    return [a.GetAtomicNum() / 50.0,
            a.GetDegree() / 4.0,
            a.GetFormalCharge() / 2.0,
            float(a.GetIsAromatic()),
            a.GetTotalNumHs() / 4.0,
            float(a.IsInRing()),
            a.GetMass() / 100.0,
            float(hyb == Chem.rdchem.HybridizationType.SP2),
            float(hyb == Chem.rdchem.HybridizationType.SP3)]


def graph_of(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_feat(a) for a in m.GetAtoms()], dtype=torch.float)
    src, dst = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    ei = torch.tensor([src, dst], dtype=torch.long)
    return x, ei


def pack(graphs, name):
    xs, eis, ys, smis, envs = [], [], [], [], []
    for i, g in enumerate(graphs):
        xs.append(g["x"])
        eis.append(g["ei"])
        ys.append([g["y"]])
        smis.append(g["smiles"])
        envs.append(g["env"])
    data = Data(x=torch.cat(xs, 0), edge_index=torch.cat(eis, 1),
                y=torch.tensor(ys, dtype=torch.float),
                smiles=smis,
                env_id=torch.tensor(envs, dtype=torch.long))
    n = len(graphs)
    data.idx = torch.arange(n)
    slices = {"x": torch.tensor([0] + list(np.cumsum([g["x"].shape[0] for g in graphs]))),
              "edge_index": torch.tensor([0] + list(np.cumsum([g["ei"].shape[1] for g in graphs])))}
    os.makedirs(OUT, exist_ok=True)
    torch.save((data, slices), os.path.join(OUT, name + ".pt"))
    print(f"  {name}: {n} graphs, pos {sum(g['y'] for g in graphs)}")


def main():
    rows = []
    with open(RAW, newline="") as f:
        for r in csv.DictReader(f):
            g = graph_of(r["SMILES"])
            if g is None:
                continue
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=r["SMILES"])
            except Exception:
                scaf = ""
            rows.append(dict(x=g[0], ei=g[1], y=int(float(r["label"])),
                             smiles=r["SMILES"], env=0, scaf=scaf))
    print(f"parsed {len(rows)} molecules, pos rate "
          f"{np.mean([r['y'] for r in rows]):.3f}")

    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["scaf"], []).append(i)
    print(f"unique scaffolds {len(groups)}")
    # BBBP's negatives are concentrated in a handful of large series, so a
    # size-ordered 80/20 cut puts *every* singleton scaffold (all positive) in
    # test.  Split at group level but balance the classes explicitly:
    #   * test gets negative-containing groups until ~20% of the negatives;
    #   * then positive-only groups until ~20% of the molecules.
    rng = np.random.RandomState(0)
    items = list(groups.items())
    rng.shuffle(items)
    n_neg = sum(1 for r in rows if r["y"] == 0)
    neg_groups = [(s, ids) for s, ids in items
                  if any(rows[i]["y"] == 0 for i in ids)]
    pos_groups = [(s, ids) for s, ids in items
                  if all(rows[i]["y"] == 1 for i in ids)]
    neg_groups.sort(key=lambda kv: -len(kv[1]))
    pos_groups.sort(key=lambda kv: -len(kv[1]))
    target_n = int(0.2 * len(rows))
    target_neg = int(0.2 * n_neg)
    te_idx, neg_have = [], 0
    for s, ids in neg_groups:
        if len(te_idx) >= target_n or neg_have >= target_neg:
            break
        te_idx += ids
        neg_have += sum(1 for i in ids if rows[i]["y"] == 0)
    for s, ids in pos_groups:
        if len(te_idx) >= target_n:
            break
        te_idx += ids
        neg_have += sum(1 for i in ids if rows[i]["y"] == 0)
    te_set = set(te_idx)
    tr_idx = [i for i in range(len(rows)) if i not in te_set]
    print(f"train-domain {len(tr_idx)} / unseen-scaffold {len(te_idx)} "
          f"(pos rate train {np.mean([rows[i]['y'] for i in tr_idx]):.3f}, "
          f"test {np.mean([rows[i]['y'] for i in te_idx]):.3f})")

    rng = np.random.RandomState(0)
    tr_idx = list(rng.permutation(tr_idx))
    cut = int(0.9 * len(tr_idx))
    fit_idx, id_idx = tr_idx[:cut], tr_idx[cut:]
    # env_id = scaffold group index (for env-based penalties / diagnostics)
    order = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    scaf_id = {s: k for k, (s, _) in enumerate(order)}
    for r in rows:
        r["env"] = scaf_id.get(r["scaf"], 0)

    pack([rows[i] for i in fit_idx], "no_shift_train")
    pack([rows[i] for i in id_idx], "scaffold_id_test")
    pack([rows[i] for i in te_idx], "scaffold_test")


if __name__ == "__main__":
    main()
