"""Build any MoleculeNet single-task classification set with the same Murcko
scaffold protocol as BBBP (`build_bbbp.py`).

Motivation (2026-11-14): the phase curve of §7.20 rests on one dataset.  BACE
(1 513 compounds, 46% positive) is a *different* target family (beta-secretase
inhibition) and much smaller, so it tests whether the rho(n) rise survives a
change of endpoint and a halved pool.

Split (identical to build_bbbp.py):
  no_shift_train    90% of the train-domain molecules (scaffold groups)
  scaffold_id_test  10% of the train-domain molecules, same scaffolds
  scaffold_test     ~20% of molecules whose scaffolds never appear in training

Usage:
  python scripts/build_molnet.py --csv results/good/BACE/raw/bace.csv \
      --smiles-col mol --label-col Class --out results/good/BACE/scaffold/processed
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_bbbp import atom_feat, graph_of          # noqa: E402

RDLogger.DisableLog("rdApp.*")


def pack(graphs, name, out_dir):
    xs, eis, ys, smis, envs = [], [], [], [], []
    for g in graphs:
        xs.append(g["x"])
        eis.append(g["ei"])
        ys.append([g["y"]])
        smis.append(g["smiles"])
        envs.append(g["env"])
    data = Data(x=torch.cat(xs, 0), edge_index=torch.cat(eis, 1),
                y=torch.tensor(ys, dtype=torch.float), smiles=smis,
                env_id=torch.tensor(envs, dtype=torch.long))
    data.idx = torch.arange(len(graphs))
    slices = {"x": torch.tensor([0] + list(np.cumsum(
                  [g["x"].shape[0] for g in graphs]))),
              "edge_index": torch.tensor([0] + list(np.cumsum(
                  [g["ei"].shape[1] for g in graphs])))}
    os.makedirs(out_dir, exist_ok=True)
    torch.save((data, slices), os.path.join(out_dir, name + ".pt"))
    print(f"  {name}: {len(graphs)} graphs, pos "
          f"{sum(int(g['y']) for g in graphs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--smiles-col", default="SMILES")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()

    rows = []
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            smi = r[args.smiles_col]
            lab = r[args.label_col]
            if lab in ("", None):
                continue
            g = graph_of(smi)
            if g is None:
                continue
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi)
            except Exception:
                scaf = ""
            rows.append(dict(x=g[0], ei=g[1], y=int(float(lab)),
                             smiles=smi, env=0, scaf=scaf))
    print(f"parsed {len(rows)} molecules, pos rate "
          f"{np.mean([r['y'] for r in rows]):.3f}")

    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["scaf"], []).append(i)
    print(f"unique scaffolds {len(groups)}")

    rng = np.random.RandomState(0)
    items = list(groups.items())
    rng.shuffle(items)
    n_pos = sum(1 for r in rows if r["y"] == 1)
    n_neg = len(rows) - n_pos
    target_n = int(args.test_frac * len(rows))
    target_pos = args.test_frac * n_pos
    target_neg = args.test_frac * n_neg
    # two-sided quota greedy: accept a scaffold group only if it does not
    # overshoot either class quota by >20% (keeps the test prevalence close to
    # the overall one -- a size-ordered cut gave .605 vs .419 on BACE)
    te_idx, pos_have, neg_have = [], 0, 0
    for _, ids in items:
        gp = sum(1 for i in ids if rows[i]["y"] == 1)
        gn = len(ids) - gp
        if (pos_have + gp > 1.2 * target_pos
                or neg_have + gn > 1.2 * target_neg):
            continue
        te_idx += ids
        pos_have += gp
        neg_have += gn
        if len(te_idx) >= target_n:
            break
    te_set = set(te_idx)
    tr_idx = [i for i in range(len(rows)) if i not in te_set]
    print(f"train-domain {len(tr_idx)} / unseen-scaffold {len(te_idx)} "
          f"(pos train {np.mean([rows[i]['y'] for i in tr_idx]):.3f}, "
          f"test {np.mean([rows[i]['y'] for i in te_idx]):.3f})")

    rng = np.random.RandomState(0)
    tr_idx = list(rng.permutation(tr_idx))
    cut = int(0.9 * len(tr_idx))
    fit_idx, id_idx = tr_idx[:cut], tr_idx[cut:]
    order = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    scaf_id = {s: k for k, (s, _) in enumerate(order)}
    for r in rows:
        r["env"] = scaf_id.get(r["scaf"], 0)

    pack([rows[i] for i in fit_idx], "no_shift_train", args.out)
    pack([rows[i] for i in id_idx], "scaffold_id_test", args.out)
    pack([rows[i] for i in te_idx], "scaffold_test", args.out)


if __name__ == "__main__":
    main()
