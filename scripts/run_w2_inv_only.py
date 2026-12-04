"""W2-lean (v13-19): train ONLY the invariant-learning baselines
(IRM / GroupDRO / CORAL) per cell/seed with the EXACT same data pipeline as
run_sota_crt (same OOD subsample), so their scores pair with the existing
results in results/sota_crt.json (seeds 0,1) and results/sota_crt_s5.json
(seed 2).

Usage: python scripts/run_w2_inv_only.py --cells ... --seeds 0,1,2
"""

import sys
import json
import time

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from run_good_gate import (load_split, assign_strata, kmeans_centers,
                           DS, collate)
from run_sota_crt import train_inv, MAX_OOD, BATCH

# must match run_sota_crt.CELLS max_sup so the OOD subsample pairs exactly
# with the existing erm/tsa/disco scores in sota_crt.json / sota_crt_s5.json
MAX_SUP = {"BBBP": 256, "BACE": 128, "HIV": 128, "CHEMBL": 128,
           "CHEMBLM": 128, "DRUGOOD": 512, "OGBHIV": 128, "OGBBACE": 128,
           "OGBBBBP": 128, "OGBCLINTOX": 128}
from analyze_brics import auc_of


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(
        f"{d}:{s}" for d, s in [("BBBP", "scaffold"), ("BACE", "scaffold"),
                                ("HIV", "concept"), ("HIV", "covariate"),
                                ("CHEMBL", "scaffold"),
                                ("CHEMBLM", "scaffold"),
                                ("DRUGOOD", "scaffold")]))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="results/w2_inv_only.json")
    args = ap.parse_args()

    t0 = time.time()
    records = []
    import gc
    for dspec in args.cells.split(","):
        ds, shift = dspec.split(":")
        cfg = DS[ds]
        cap = min(cfg["train_cap"] or 6000, 6000)
        for seed in [int(x) for x in args.seeds.split(",")]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            src = load_split(cfg["root"], "no_shift_train", cap, seed,
                             cfg["task"])
            pool = load_split(cfg["root"], f"{shift}_test", 0, seed,
                              cfg["task"])
            stats = np.stack([g["stats"] for g in src])
            centers = kmeans_centers(stats, seed=seed)
            src = assign_strata(src, centers)
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            max_sup = MAX_SUP.get(ds, 128)
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            ood = assign_strata(ood, centers)
            yt = (np.array([int(g["label"]) for g in ood]) > 0).astype(int)
            b_ood = collate(ood)

            in_dim = src[0]["x"].shape[1]
            rec = dict(cell=dspec, seed=seed, n_ood=len(ood),
                       sec=round(time.time() - t0))
            for mode in ("irm", "groupdro", "coral"):
                m = train_inv(src, in_dim, args.epochs, seed, mode)
                rec[mode] = auc_of(m.score(b_ood).detach().numpy(), yt)
            records.append(rec)
            print(f"[{dspec} s{seed}] " + " ".join(
                f"{k}={rec[k]:.4f}" for k in ("irm", "groupdro", "coral")),
                flush=True)
            json.dump(records, open(args.out, "w"), indent=1)
            # the splits are large (DRUGOOD/CHEMBL); drop them before the
            # next cell or the process grows to 5 GB and starts thrashing
            del src, pool, ood, b_ood, stats, centers, m
            gc.collect()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
