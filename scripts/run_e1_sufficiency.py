"""E1 (v13-18 plan): training-sufficiency control for the undertrained-
baseline objection.

For each (cell, seed, lr): train the ERM backbone for 240 epochs, snapshot
at ep {60,120,240}; at each snapshot evaluate on the SAME OOD slice:
  erm      the trained backbone's own head
  psiFree  linear probe on frozen pooled psi (source-trained)
  fuseFree linear probe on [psi | CRT] (source-trained)  <- deployment form
  crtFree  linear probe on CRT only (source-trained, zero target labels)
Model selection: per (cell, seed), pick lr by ID-val AUC of the erm head
(85/15 source split), reported alongside.

Also (optional --with-disco): DiSCO-core snapshots for the architecture
objection at the largest budget.

Pre-registered success criterion: at the selected best (lr, snapshot),
paired fuseFree - erm >= +1.5 pt, >=80% seed-cells positive, perm p<.01.
"""
from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import run_good_gate as rg  # noqa: E402
from run_good_gate import (StrataNet, collate, load_split, assign_strata,  # noqa: E402
                           kmeans_centers, DS, auc)
from analyze_subgraph_rel import (build_presence, select_pairs,  # noqa: E402
                                  rel_feats, std_block)
from analyze_brics import fit_logistic, pred, auc_of  # noqa: E402
from run_sota_crt import pooled_psi, train_disco, disco_score, collate_crt  # noqa: E402

CELLS = [
    ("BBBP", "scaffold", 256),
    ("BACE", "scaffold", 128),
    ("HIV", "concept", 128),
    ("HIV", "covariate", 128),
    ("CHEMBL", "scaffold", 128),
    ("CHEMBLM", "scaffold", 128),
    ("DRUGOOD", "scaffold", 512),
]
SEEDS = [0, 1, 2, 3, 4]
LRS = [1e-3, 3e-4]
EPOCHS = 240
SNAPS = [60, 120, 240]
BATCH = 128
MAX_OOD = 2500


def erm_epoch(model, tr, opt):
    model.train()
    n = len(tr)
    perm = torch.randperm(n)
    for i in range(0, n, BATCH):
        b = collate([tr[j] for j in perm[i:i + BATCH]])
        s = model.score(b)
        loss = F.binary_cross_entropy_with_logits(s, b["y"].float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return float(loss)


@torch.no_grad()
def erm_auc(model, gs, yt, bs=128):
    sc = []
    for i in range(0, len(gs), bs):
        b = collate(gs[i:i + bs])
        sc.append(model.score(b).numpy())
    return auc(np.concatenate(sc), yt)


@torch.no_grad()
def erm_val_auc(model, val, yv):
    return erm_auc(model, val, yv)


def eval_snapshot(erm, src, ood, ys, yt, Cs, Ct):
    psi_s, _ = pooled_psi(erm, src)
    psi_t, _ = pooled_psi(erm, ood)
    mu, sd = psi_s.mean(0), np.where(psi_s.std(0) < 1e-8, 1, psi_s.std(0))
    mu_c, sd_c = Cs.mean(0), np.where(Cs.std(0) < 1e-8, 1, Cs.std(0))

    def probe(Xs, Xt):
        b = fit_logistic(Xs, ys, l2=1.0)
        return float(auc_of(pred(b, Xt), yt)) if b is not None else float("nan")

    s_erm = []
    with torch.no_grad():
        for i in range(0, len(ood), 128):
            b = collate(ood[i:i + 128])
            s_erm.append(erm.score(b).numpy())
    a_erm = auc(np.concatenate(s_erm), yt)
    return dict(
        erm=a_erm,
        psiFree=probe((psi_s - mu) / sd, (psi_t - mu) / sd),
        fuseFree=probe(np.hstack([(psi_s - mu) / sd, (Cs - mu_c) / sd_c]),
                       np.hstack([(psi_t - mu) / sd, (Ct - mu_c) / sd_c])),
        crtFree=probe((Cs - mu_c) / sd_c, (Ct - mu_c) / sd_c))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(
        f"{d}:{s}" for d, s, _ in CELLS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--lrs", default=",".join(map(str, LRS)))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--snaps", default="60,120,240")
    ap.add_argument("--with-disco", action="store_true")
    ap.add_argument("--out", default="results/e1_sufficiency.json")
    args = ap.parse_args()

    t0 = time.time()
    snaps = sorted(int(x) for x in args.snaps.split(","))
    cell_max_sup = {f"{d}:{s}": m for d, s, m in CELLS}
    records = []
    for dspec in args.cells.split(","):
        ds, shift = dspec.split(":")
        cfg = DS[ds]
        max_sup = cell_max_sup[dspec]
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
            ys = (np.array([int(g["label"]) for g in src]) > 0).astype(int)
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            ood = assign_strata(ood, centers)
            yt = (np.array([int(g["label"]) for g in ood]) > 0).astype(int)

            # ID val split (85/15) for model selection
            rngv = np.random.RandomState(500 + seed)
            vidx = rngv.permutation(len(src))
            nv = max(1, int(0.15 * len(src)))
            val = [src[j] for j in vidx[:nv]]
            tr = [src[j] for j in vidx[nv:]]
            yv = (np.array([int(g["label"]) for g in val]) > 0).astype(int)

            # CRT features (zero-label, source-fit standardization)
            Ps_raw, Pt_raw, _ = build_presence("fg", src, ood)
            pairs = select_pairs(Ps_raw, Pt_raw)
            Ms, Mt = std_block(Ps_raw, Pt_raw)
            Rs, Rt = std_block(rel_feats(Ps_raw, pairs),
                               rel_feats(Pt_raw, pairs))
            Cs = np.hstack([Ms, Rs])
            Ct = np.hstack([Mt, Rt])

            in_dim = src[0]["x"].shape[1]
            for lr in [float(x) for x in args.lrs.split(",")]:
                torch.manual_seed(seed)
                model = StrataNet(in_dim=in_dim, method="eerm")
                opt = torch.optim.Adam(model.parameters(), lr=lr,
                                       weight_decay=1e-5)
                states, val_aucs = {}, {}
                for ep in range(1, args.epochs + 1):
                    erm_epoch(model, tr, opt)
                    if ep in snaps:
                        states[ep] = copy.deepcopy(model.state_dict())
                        val_aucs[ep] = erm_val_auc(model, val, yv)
                        print(f"      {dspec} s{seed} lr{lr:g} ep{ep} "
                              f"val {val_aucs[ep]:.4f} "
                              f"({time.time() - t0:.0f}s)", flush=True)
                for ep in snaps:
                    model.load_state_dict(states[ep])
                    model.eval()
                    r = eval_snapshot(model, src, ood, ys, yt, Cs, Ct)
                    rec = dict(cell=dspec, seed=seed, lr=lr, snap=ep,
                               erm_val=float(val_aucs[ep]), **r)
                    records.append(rec)
                # optional: DiSCO-core at the final snapshot budget
                if args.with_disco and args.epochs in snaps:
                    disco = train_disco(tr, in_dim, 0, args.epochs, seed)
                    a_d = auc_of(disco_score(disco, ood), yt)
                    records.append(dict(cell=dspec, seed=seed, lr=lr,
                                        snap=args.epochs, disco=a_d))
            # per-seed selection: best lr by final-snapshot val AUC
            json.dump(records, open(args.out, "w"), indent=1)
            best = max((r for r in records
                        if r["cell"] == dspec and r["seed"] == seed
                        and r.get("snap") == snaps[-1]),
                       key=lambda r: r["erm_val"])
            print(f"[{dspec} s{seed}] BEST lr={best['lr']:g} "
                  + " ".join(f"{k}={best[k]:.4f}"
                             for k in ("erm", "psiFree", "fuseFree",
                                       "crtFree")), flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
