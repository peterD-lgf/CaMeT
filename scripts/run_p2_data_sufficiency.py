# -*- coding: utf-8 -*-
"""P2: source-data sufficiency curve (the data axis of the budget law).

Reviewer's question: is the CaMeT gain an artifact of a data-starved
encoder?  Sweep the source training fraction {0.25, 0.5, 1.0} at the
fixed 60-epoch budget; at each fraction EVERYTHING source-side is rebuilt
from the subsample (strata, presence histograms, readout fits), the target
slice stays fixed.  Readouts refit per fraction, exactly as e1.

Cells: BBBP (marginal-driven, decays with budget), HIV:covariate and
DRUGOOD (label-side, gains persist at 240 ep in Table 4).
3 seeds x 3 fractions x 3 cells = 27 ERM trainings.

Output: results/p2_data_sufficiency{,_shard*}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import run_good_gate as rg  # noqa: E402
from run_good_gate import (StrataNet, load_split, assign_strata,  # noqa: E402
                           kmeans_centers, DS)
from analyze_subgraph_rel import (build_presence, select_pairs,  # noqa: E402
                                  rel_feats, std_block)
from run_e1_sufficiency import erm_epoch, eval_snapshot  # noqa: E402

CELLS = [
    ("BBBP", "scaffold", 256),
    ("HIV", "covariate", 128),
    ("DRUGOOD", "scaffold", 512),
]
SEEDS = [0, 1, 2]
FRACS = [0.25, 0.5, 1.0]
EPOCHS = 60
MAX_OOD = 2500
LR = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(f"{d}:{s}" for d, s, _ in CELLS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--fracs", default=",".join(map(str, FRACS)))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="results/p2_data_sufficiency.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    done, records = set(), []
    if args.resume:
        try:
            records = json.load(open(args.out))
            done = {(r["cell"], r["seed"], r["frac"]) for r in records}
        except FileNotFoundError:
            pass

    cell_max_sup = {f"{d}:{s}": m for d, s, m in CELLS}
    for dspec in args.cells.split(","):
        ds, shift = dspec.split(":")
        cfg = DS[ds]
        max_sup = cell_max_sup[dspec]
        cap = min(cfg["train_cap"] or 6000, 6000)
        for seed in [int(x) for x in args.seeds.split(",")]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            src_full = load_split(cfg["root"], "no_shift_train", cap, seed,
                                  cfg["task"])
            pool = load_split(cfg["root"], f"{shift}_test", 0, seed,
                              cfg["task"])
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]

            # fixed subsample order per (cell, seed) so fractions nest
            rngf = np.random.RandomState(900 + seed)
            fidx = rngf.permutation(len(src_full))

            for frac in [float(x) for x in args.fracs.split(",")]:
                if (dspec, seed, frac) in done:
                    print(f"[skip] {dspec} s{seed} f{frac}", flush=True)
                    continue
                t0 = time.time()
                nf = max(50, int(round(frac * len(src_full))))
                src = [src_full[j] for j in fidx[:nf]]
                torch.manual_seed(seed)
                np.random.seed(seed)
                stats = np.stack([g["stats"] for g in src])
                centers = kmeans_centers(stats, seed=seed)
                src = assign_strata(src, centers)
                ood_s = assign_strata([dict(g) for g in ood], centers)
                ys = (np.array([int(g["label"]) for g in src]) > 0
                      ).astype(int)
                yt = (np.array([int(g["label"]) for g in ood_s]) > 0
                      ).astype(int)

                Ps_raw, Pt_raw, _ = build_presence("fg", src, ood_s)
                pairs = select_pairs(Ps_raw, Pt_raw)
                Ms, Mt = std_block(Ps_raw, Pt_raw)
                Rs, Rt = std_block(rel_feats(Ps_raw, pairs),
                                   rel_feats(Pt_raw, pairs))
                Cs = np.hstack([Ms, Rs])
                Ct = np.hstack([Mt, Rt])

                in_dim = src[0]["x"].shape[1]
                model = StrataNet(in_dim=in_dim, method="eerm")
                opt = torch.optim.Adam(model.parameters(), lr=LR,
                                       weight_decay=1e-5)
                for ep in range(1, args.epochs + 1):
                    erm_epoch(model, src, opt)
                res = eval_snapshot(model, src, ood_s, ys, yt, Cs, Ct)
                rec = dict(cell=dspec, seed=seed, frac=frac, n_src=nf,
                           **res,
                           minutes=round((time.time() - t0) / 60, 2))
                records.append(rec)
                json.dump(records, open(args.out, "w"), indent=1)
                print(f"[done] {dspec} s{seed} f{frac} n={nf} "
                      f"erm {res['erm']:.4f} fuse {res['fuseFree']:.4f} "
                      f"({rec['minutes']} min)", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
