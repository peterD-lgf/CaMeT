"""P0 (TPAMI submission hardening): add CIGA and GSAT-core baselines to the
unified-budget comparison of run_sota_crt.

Both arms share the EXACT data pipeline of run_sota_crt (same load_split,
same OOD subsample via MAX_OOD, same strata pseudo-environments, same
60-epoch budget, same Adam schedule), so their per-(cell, seed) AUROCs pair
with the existing results in results/s1_holm_units.json (seeds 0-4).

Arms
  ciga  CIGA-core (Miao et al.): GIN encoder + node-mask selector, masked-pool
        readout + linear head; loss = BCE + lambda*variance of per-stratum
        risks (invariance across pseudo-environments) + sparse hinge on the
        mask size + mask entropy (defaults mirror ctgnn.cfg: lam 1.0,
        rho 0.25, sparse 0.05, ent 0.02).
  gsat  GSAT-core (Miao et al. 2023): same backbone; mask sampled by
        Gumbel-sigmoid with straight-through hard masks; loss = BCE on the
        sampled-mask logits + KL between predictions of two independent mask
        samples of the same graph (intervention invariance) + IRM variance
        across pseudo-environments (environment invariance) + size hinge.

Usage:
  python scripts/run_p0_ciga_gsat.py --cells BBBP:scaffold --seeds 0 \
      --epochs 3 --out results/p0_ciga_gsat_smoke.json   # smoke
  python scripts/run_p0_ciga_gsat.py                      # full
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "2")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from ctgnn.data.batch import degree, readout          # noqa: E402
from ctgnn.nn import make_encoder                     # noqa: E402
from run_good_gate import (collate, load_split, assign_strata,  # noqa: E402
                           kmeans_centers, DS, auc)
from run_sota_crt import MAX_OOD, BATCH, CELLS        # noqa: E402


# ---------------------------------------------------------------------------
# shared backbone
# ---------------------------------------------------------------------------
class MaskGNN(nn.Module):
    """GIN encoder + node mask selector + masked-pool linear head."""

    def __init__(self, in_dim, hidden=64, layers=3, dropout=0.15):
        super().__init__()
        self.enc = make_encoder("gin", in_dim, hidden, layers, dropout)
        d = self.enc.out_dim
        self.sel = nn.Sequential(nn.Linear(d + 1, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.head = nn.Linear(d, 1)

    def raw_mask(self, h, b):
        deg = degree(h, b["edge_index"]).unsqueeze(-1) / 5.0
        return self.sel(torch.cat([h, deg.clamp(0, 2)], dim=-1)).squeeze(-1)

    def soft_mask(self, h, b, temp=1.0):
        return torch.sigmoid(self.raw_mask(h, b) / temp)

    def sample_mask(self, h, b, temp=1.0):
        """Gumbel-sigmoid sample with straight-through hard mask."""
        s = self.raw_mask(h, b) / temp
        u = torch.rand_like(s).clamp(1e-6, 1 - 1e-6)
        g = torch.log(u) - torch.log(1 - u)
        y_hard = ((s + g) > 0).float()
        y_soft = torch.sigmoid(s + g)
        return y_hard + y_soft - y_soft.detach()

    def pool(self, h, b, m):
        return readout(h, b["batch"], b["num_graphs"], weights=m,
                       normalize=True)

    def forward(self, b, m):
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        z = self.pool(h, b, m)
        return self.head(z).squeeze(-1)


def env_risks(per, env_ids):
    es = env_ids.unique()
    return torch.stack([per[env_ids == e].mean() for e in es])


def strata_ids(b):
    return b["q"].argmax(1) if b["q"].dim() > 1 else b["env"]


def _step(model, opt, b):
    opt.zero_grad()
    loss = model.loss(b)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    return float(loss.detach())


def train_ciga(tr, in_dim, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MaskGNN(in_dim)

    def loss(b):
        h = model.enc(b["x"], b["edge_index"], b["batch"])
        m = model.soft_mask(h, b, temp=0.5)
        logits = model.head(model.pool(h, b, m)).squeeze(-1)
        y = b["y"].float()
        per = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        cls = per.mean()
        inv = per.clone()
        q = strata_ids(b)
        risks = env_risks(inv, q)
        lam, rho, sparse, ent_w = 1.0, 0.25, 0.05, 0.02
        var = ((risks - risks.mean()) ** 2).mean()
        hinge = F.relu(m.mean() - rho) ** 2
        ent = -(m * m.clamp(min=1e-6).log()
                + (1 - m) * (1 - m).clamp(min=1e-6).log()).mean()
        return cls + lam * var + sparse * hinge + ent_w * ent

    model.loss = loss
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, BATCH):
            b = collate([tr[j] for j in perm[i:i + BATCH]])
            _step(model, opt, b)
        sched.step()
        if ep % 20 == 0:
            print(f"      ciga ep{ep} loss {_loss_val(model, tr):.4f}",
                  flush=True)
    model.eval()
    return model


def _loss_val(model, tr):
    with torch.no_grad():
        b = collate(tr[: min(64, len(tr))])
        return float(model.loss(b))


def train_gsat(tr, in_dim, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MaskGNN(in_dim)

    def loss(b):
        h = model.enc(b["x"], b["edge_index"], b["batch"])
        m1 = model.sample_mask(h, b, temp=1.0)
        m2 = model.sample_mask(h, b, temp=1.0)
        logits = model.head(model.pool(h, b, m1)).squeeze(-1)
        logits2 = model.head(model.pool(h, b, m2)).squeeze(-1)
        y = b["y"].float()
        per = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        cls = per.mean()
        # intervention invariance: two independent mask samples of the same
        # graph must give the same predictive law
        p1, p2 = torch.sigmoid(logits), torch.sigmoid(logits2)
        kl = (p1 * ((p1 + 1e-6).log() - (p2 + 1e-6).log())
              + (1 - p1) * ((1 - p1 + 1e-6).log()
                            - (1 - p2 + 1e-6).log())).mean()
        # environment invariance: risk with the resampled mask is stable
        # across pseudo-environments
        risks = env_risks(per, strata_ids(b))
        var = ((risks - risks.mean()) ** 2).mean()
        hinge = F.relu(m1.mean() - 0.25) ** 2
        return cls + 1.0 * kl + 1.0 * var + 0.05 * hinge

    model.loss = loss
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, BATCH):
            b = collate([tr[j] for j in perm[i:i + BATCH]])
            _step(model, opt, b)
        sched.step()
        if ep % 20 == 0:
            print(f"      gsat ep{ep} loss {_loss_val(model, tr):.4f}",
                  flush=True)
    model.eval()
    return model


def score(model, gs, bs=64):
    sc = []
    with torch.no_grad():
        for i in range(0, len(gs), bs):
            b = collate(gs[i:i + bs])
            h = model.enc(b["x"], b["edge_index"], b["batch"])
            m = model.soft_mask(h, b, temp=0.5)
            sc.append(model.head(model.pool(h, b, m)).squeeze(-1).numpy())
    return np.concatenate(sc)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(
        f"{d}:{s}" for d, s, _ in CELLS[:11]))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--arms", default="ciga,gsat")
    ap.add_argument("--out", default="results/p0_ciga_gsat.json")
    ap.add_argument("--resume", action="store_true",
                    help="skip (cell, seed) records already in --out")
    args = ap.parse_args()

    trainers = {"ciga": train_ciga, "gsat": train_gsat}
    arms = [a.strip() for a in args.arms.split(",")]
    t0 = time.time()
    records = []
    if args.resume and os.path.exists(args.out):
        records = json.load(open(args.out))
    done = {(r["cell"], r["seed"]) for r in records}
    cell_max_sup = {f"{d}:{s}": m for d, s, m in CELLS}
    for dspec in args.cells.split(","):
        ds, shift = dspec.split(":")
        cfg = DS[ds]
        max_sup = cell_max_sup[dspec]
        cap = min(cfg["train_cap"] or 6000, 6000)
        for seed in [int(x) for x in args.seeds.split(",")]:
            if (dspec, seed) in done:
                print(f"skip {dspec} s{seed} (done)", flush=True)
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            src = load_split(cfg["root"], "no_shift_train", cap, seed,
                             cfg["task"])
            pool = load_split(cfg["root"], f"{shift}_test", 0, seed,
                              cfg["task"])
            stats = np.stack([g["stats"] for g in src])
            centers = kmeans_centers(stats, seed=seed)
            src = assign_strata(src, centers)
            pool = assign_strata(pool, centers)
            yt = (np.array([int(g["label"]) for g in pool]) > 0).astype(int)
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            yt = yt[pidx[max_sup:max_sup + MAX_OOD]]
            in_dim = src[0]["x"].shape[1]
            b_ood = collate(ood)
            rec = dict(cell=dspec, seed=seed, n_ood=len(ood))
            for arm in arms:
                m = trainers[arm](src, in_dim, args.epochs, seed)
                rec[arm] = float(auc(score(m, ood), yt))
                del m
                print(f"[{dspec} s{seed}] {arm}={rec[arm]:.4f}", flush=True)
            rec["sec"] = round(time.time() - t0)
            records.append(rec)
            json.dump(records, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
