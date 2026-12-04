"""Build OGBG official-split cells (E2, v13-18 plan): download ogbg-mol*
datasets, convert to the project's (data, slices) .pt format consumed by
run_good_gate.load_split, keeping the OGB OFFICIAL scaffold split:
  no_shift_train.pt <- split['train']
  scaffold_val.pt   <- split['valid']
  scaffold_test.pt  <- split['test']
Single-task datasets only: molhiv, molbace, molbbbp, molclintox (task 0).
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")

JOBS = [
    ("ogbg-molhiv", "OGBHIV", None),
    ("ogbg-molbace", "OGBBACE", None),
    ("ogbg-molbbbp", "OGBBBBP", None),
    ("ogbg-molclintox", "OGBCLINTOX", 0),
    # multi-label (128 tasks, NaN-masked) -> separate bundle layout
    ("ogbg-molpcba", "OGBPCBA", "multi"),
]

# molpcba stores 437,929 graphs; materialising all of them as a Python list
# exhausts RAM.  Keep OFFICIAL split membership but cap the size with a
# deterministic subsample (seed 0).  CaMeT reads at most 4k source / 2k
# target graphs anyway (W4 SRC_CAP/TGT_CAP).
MULTI_CAPS = {"no_shift_train": 20000, "scaffold_val": 4000,
              "scaffold_test": 8000}


def _patch_ogb_offline():
    """Bypass ogb's network stack: the version server (ogb-data.stanford.edu)
    is down (403/502).  Zips are pre-downloaded from snap.stanford.edu into
    external/ogbg_zips/; monkeypatch decide_download/download_url so PygGraph-
    PropPredDataset never touches the network.  Also suppress the interactive
    RELEASE version prompt by pre-seeding RELEASE_v1.txt markers.
    """
    import os
    import shutil

    import ogb.graphproppred.dataset_pyg as dpyg

    ZIPS = os.path.join("external", "ogbg_zips")

    dpyg.decide_download = lambda url: True

    # PyG creates raw/ dirs at init, which trips ogb's RELEASE version check
    # into an interactive prompt that hangs non-interactive runs.  Auto-yes.
    import builtins
    builtins.input = lambda *a, **k: "y"

    # torch>=2.6 defaults weights_only=True, which rejects ogb's saved
    # InMemory data.pt.  Restore the legacy behaviour for this build only.
    _orig_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _load

    def _local_download_url(url, folder, log=True):
        fname = url.rpartition("/")[2]
        dst = os.path.join(folder, fname)
        src = os.path.join(ZIPS, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"local zip missing: {src} (url={url})")
        os.makedirs(folder, exist_ok=True)
        shutil.copyfile(src, dst)
        return dst

    dpyg.download_url = _local_download_url


def build(name, cell, task_idx):
    import gzip
    import csv as _csv

    _patch_ogb_offline()
    from ogb.graphproppred import PygGraphPropPredDataset
    ds = PygGraphPropPredDataset(name=name, root="external/ogbg")
    split = ds.get_idx_split()
    data = ds.data
    N = data.y.shape[0]
    multi = task_idx == "multi"
    # this ogb/PyG combo drops smiles in processing; read from the raw csv
    # (row order == graph index order)
    dir_name = "_".join(name.split("-"))
    with gzip.open(f"external/ogbg/{dir_name}/mapping/mol.csv.gz", "rt") as f:
        smiles = [r["smiles"] for r in _csv.DictReader(f)]
    assert len(smiles) == N, (len(smiles), N)

    # this PyG combo's internal data has no ptr; access graphs lazily by
    # index (materialising all 437k molpcba graphs exhausts RAM)
    root = f"results/good/{cell}/scaffold/processed"
    import os
    os.makedirs(root, exist_ok=True)
    for fname, idx in [("no_shift_train", split["train"]),
                       ("scaffold_val", split["valid"]),
                       ("scaffold_test", split["test"])]:
        idx = np.array(sorted(int(i) for i in idx))
        # molpcba: deterministic subsample of the OFFICIAL split (membership
        # preserved, size capped) -- documented in the results note
        cap = MULTI_CAPS.get(fname)
        if multi and cap is not None and len(idx) > cap:
            rs = np.random.RandomState(0)
            idx = np.sort(rs.choice(idx, size=cap, replace=False))
        xs, eis, ys, sms = [], [], [], []
        sx, se, sy = [0], [0], [0]
        for i in idx:
            d = ds[int(i)]
            xi, eii = d.x, d.edge_index
            if multi:
                y = d.y[0].clone()
            else:
                y = float(d.y[0][task_idx if task_idx is not None else 0])
            xs.append(xi.float())
            eis.append(eii.long())
            if multi:
                yv = y.float()          # keep NaN as validity mask
                ys.append(yv.unsqueeze(0) if yv.dim() == 1 else yv)
                sy.append(sy[-1] + 1)
            else:
                ys.append(0.0 if not np.isfinite(y) else y)
            sms.append(smiles[int(i)])
            sx.append(sx[-1] + xi.shape[0])
            se.append(se[-1] + eii.shape[1])
        if multi:
            y_t = torch.cat(ys, 0)
        else:
            y_t = torch.tensor(ys, dtype=torch.float)
        b = Data(x=torch.cat(xs, 0), edge_index=torch.cat(eis, 1),
                 y=y_t, smiles=sms)
        b.idx = torch.arange(len(idx))
        slices = {"x": torch.tensor(sx), "edge_index": torch.tensor(se)}
        if multi:
            slices["y"] = torch.tensor(sy)
        torch.save((b, slices), f"{root}/{fname}.pt")
    print(cell, "built:", {k: len(v) for k, v in
                           {"train": split["train"], "valid": split["valid"],
                            "test": split["test"]}.items()})


if __name__ == "__main__":
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for name, cell, tidx in JOBS:
        if only is not None and cell not in only:
            continue
        try:
            build(name, cell, tidx)
        except Exception as e:
            print(cell, "FAILED:", repr(e)[:200])
