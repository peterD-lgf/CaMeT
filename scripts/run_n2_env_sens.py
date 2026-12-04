"""N2 (v13-19 post-check): pseudo-environment count sensitivity for the
invariant-learning baselines.

Reviewer attack: "the invariant baselines lose to ERM because YOUR strata
choice (K=4) is a bad environment split."  This script re-runs
IRM / GroupDRO / CORAL with K in {2, 4, 8} pseudo-environments (same
kmeans-over-graph-statistics construction, only K varies) on two cells with
different shift types (BBBP:scaffold, HIV:concept) x 3 seeds, and pairs each
score with the existing ERM value on the same (cell, seed) from
results/sota_crt*.json.

If the negative gap were a K artifact, the sign should flip for some K.
Output: results/n2_env_sens.json / .md
"""
import json
import sys
import time
import gc

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from run_good_gate import (load_split, assign_strata, kmeans_centers,
                           DS, collate)
from run_sota_crt import train_inv, BATCH, MAX_OOD
from analyze_brics import auc_of

CELLS = [("BBBP", "scaffold"), ("HIV", "concept")]
KS = [2, 4, 8]
SEEDS = [0, 1, 2]
MAX_SUP = {"BBBP": 256, "BACE": 128, "HIV": 128}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/n2_env_sens.json")
    args = ap.parse_args()

    base = {(r["cell"], r["seed"]): r
            for r in json.load(open("results/sota_crt.json"))
            + json.load(open("results/sota_crt_s5.json"))}
    t0 = time.time()
    records = []
    for ds, shift in CELLS:
        cfg = DS[ds]
        cap = min(cfg["train_cap"] or 6000, 6000)
        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            src = load_split(cfg["root"], "no_shift_train", cap, seed,
                             cfg["task"])
            pool = load_split(cfg["root"], f"{shift}_test", 0, seed,
                              cfg["task"])
            stats = np.stack([g["stats"] for g in src])
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            max_sup = MAX_SUP.get(ds, 128)
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            yt = (np.array([int(g["label"]) for g in ood]) > 0).astype(int)
            b_ood = None
            for k in KS:
                centers = kmeans_centers(stats, k=k, seed=seed)
                src_k = assign_strata(src, centers)
                ood_k = assign_strata(ood, centers)
                if b_ood is None:
                    b_ood = collate(ood_k)   # scores don't depend on q/env
                in_dim = src_k[0]["x"].shape[1]
                rec = dict(cell=f"{ds}:{shift}", seed=seed, k=k,
                           erm=base[(f"{ds}:{shift}", seed)]["erm"],
                           sec=round(time.time() - t0))
                for mode in ("irm", "groupdro", "coral"):
                    m = train_inv(src_k, in_dim, 60, seed, mode)
                    rec[mode] = auc_of(m.score(b_ood).detach().numpy(), yt)
                    print(f"      k={k} {mode}={rec[mode]:.4f}", flush=True)
                    del m
                records.append(rec)
                print(f"[{ds}:{shift} s{seed} k={k}] " + " ".join(
                    f"{a}={rec[a]:.4f}" for a in
                    ("erm", "irm", "groupdro", "coral")), flush=True)
                json.dump(records, open(args.out, "w"), indent=1)
                del src_k, ood_k
                gc.collect()
            del src, pool, ood, b_ood, stats
            gc.collect()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
