"""Convert the *official* DrugOOD curation output into this repo's split format.

`scripts/curate_drugood.py` runs DrugOOD's own curator (`external/DrugOOD`,
config `lbap_core_ic50_scaffold`, seed 12345) on the verified `chembl_29.db`
and writes `results/drugood/lbap_core_ic50_scaffold.json`. That JSON is the
official protocol's artifact; this script only re-featurises its SMILES with the
9-d atom descriptor used by every other dataset here, so the same encoder and
the same gate code can be trained on it.

Split mapping (official name -> local name):
    train     -> no_shift_train     (source domain, 60% of scaffold clusters)
    iid_val   -> id_val             (same scaffolds as train)
    iid_test  -> id_test
    ood_val   -> scaffold_val       (held-out scaffolds)
    ood_test  -> scaffold_test      (deployment domain: support + OOD probe)

Usage:
  python scripts/build_drugood.py \
      --json results/drugood/lbap_core_ic50_scaffold.json \
      --out results/good/DRUGOOD_IC50/scaffold/processed --jobs 4
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_bbbp import atom_feat                        # noqa: E402

RDLogger.DisableLog("rdApp.*")

SPLIT_MAP = {"train": "no_shift_train", "iid_val": "scaffold_id_val",
             "ood_val": "scaffold_val", "iid_test": "scaffold_id_test",
             "ood_test": "scaffold_test"}


def graph_np(smiles):
    """(x[n,9], src[e], dst[e]) as numpy; None if RDKit cannot parse."""
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumAtoms() == 0:
        return None
    x = np.asarray([atom_feat(a) for a in m.GetAtoms()], dtype=np.float32)
    src, dst = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    return x, np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)


def pack(rows, graphs, name, out_dir):
    xs, eis, ys, smis, envs = [], [], [], [], []
    for r in rows:
        g = graphs[r["smiles"]]
        xs.append(torch.from_numpy(g[0]))
        eis.append(torch.from_numpy(np.stack([g[1], g[2]])))
        ys.append([float(r["cls_label"])])
        smis.append(r["smiles"])
        envs.append(int(r.get("domain_id", 0)))
    data = Data(x=torch.cat(xs, 0), edge_index=torch.cat(eis, 1),
                y=torch.tensor(ys, dtype=torch.float), smiles=smis,
                env_id=torch.tensor(envs, dtype=torch.long))
    data.idx = torch.arange(len(rows))
    slices = {"x": torch.tensor([0] + list(np.cumsum(
                  [g[0].shape[0] for g in
                   [graphs[r["smiles"]] for r in rows]])), dtype=torch.long),
              "edge_index": torch.tensor([0] + list(np.cumsum(
                  [graphs[r["smiles"]][1].shape[0] for r in rows])),
                  dtype=torch.long)}
    os.makedirs(out_dir, exist_ok=True)
    torch.save((data, slices), os.path.join(out_dir, name + ".pt"))
    pos = int(sum(int(r["cls_label"]) for r in rows))
    print(f"  {name}: {len(rows)} graphs, pos {pos} ({pos / max(1, len(rows)):.3f})",
          flush=True)
    return dict(name=name, n=len(rows), pos=pos,
                pos_rate=pos / max(1, len(rows)),
                domains=len({r.get("domain_id", 0) for r in rows}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cap-train", type=int, default=0,
                    help="0 = use the official train split as-is")
    args = ap.parse_args()

    obj = json.load(open(args.json))
    split, stats = obj["split"], obj.get("statistics", {})
    print("curator statistics:", {k: stats[k] for k in list(stats)[:8]})
    rows = {k: v for k, v in split.items()}
    for k, v in rows.items():
        print(f"  raw {k}: {len(v)} rows", flush=True)

    smis = sorted({r["smiles"] for v in rows.values() for r in v})
    print(f"unique SMILES: {len(smis)}", flush=True)
    if args.jobs > 1:
        with mp.Pool(args.jobs) as pool:
            out = pool.map(graph_np, smis, chunksize=200)
    else:
        out = [graph_np(s) for s in smis]
    graphs = {s: g for s, g in zip(smis, out) if g is not None}
    print(f"featurised: {len(graphs)} / {len(smis)}", flush=True)

    meta = dict(source=os.path.basename(args.json), seed=12345,
                protocol="DrugOOD official curator (lbap_core_ic50_scaffold)",
                thr_for_cls=stats.get("thr_for_cls"), splits=[])
    for k, name in SPLIT_MAP.items():
        keep = [r for r in rows[k] if r["smiles"] in graphs]
        if k == "train" and args.cap_train:
            keep = keep[:args.cap_train]
        meta["splits"].append(pack(keep, graphs, name, args.out))
    with open(os.path.join(args.out, "META.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", os.path.join(args.out, "META.json"))


if __name__ == "__main__":
    main()
