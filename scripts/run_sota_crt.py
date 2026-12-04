"""v13-17: Do 2026 SOTA methods, COMBINED with CRT (co-occurrence-relation
transfer features), reach the strongest performance on the 7 molecular cells
under the SAME splits and a MATCHED budget?

Arms (all same split, paired per seed, 60 epochs = DiSCO's native protocol):
  erm60      StrataNet ERM backbone (same protocol as the goodbl e80 anchor)
  disco      DiSCO-core (ICLR'26) ported to molecular graphs (faithful core:
             shared encoder, K=4 edge-mask experts, sparse gate, diversity/
             sparsity losses; binary heads)
  discoCRT   DiSCO-core + CRT: each expert's readout sees [masked-pool | CRT];
             the gate sees [full pool | CRT]
  tsa        TSA-core (AISTATS'26): ERM backbone, label-free test-time
             adaptation of the readout head (SNR-blended repr + entropy +
             confident pseudo-labels), faithful core
  tsaCRT     TSA-core on the fusion head: adapt theta over [psi | CRT]
  psiFree    freeze GNN + linear probe on psi (source-trained)
  fuseFree   linear probe on [psi | CRT] (source-trained)
  crtFree    linear probe on CRT only, source-trained, zero-target-label
             (the v13-15/16 CRT standalone)

CRT features: fg (SMARTS) vocabulary -- best vocabulary in 7/7 cells (v13-16);
marginal presence + top co-occurrence pairs, standardized source-fit.
"""
from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from ctgnn.data.batch import degree, readout          # noqa: E402
from ctgnn.nn import make_encoder                     # noqa: E402
import run_good_gate as rg                            # noqa: E402
from run_good_gate import (StrataNet, collate, load_split, assign_strata,  # noqa: E402
                           kmeans_centers, DS, auc)
from analyze_subgraph_rel import (build_presence, select_pairs,  # noqa: E402
                                  rel_feats, std_block)
from analyze_brics import fit_logistic, pred, auc_of  # noqa: E402

CELLS = [
    ("BBBP", "scaffold", 256),
    ("BACE", "scaffold", 128),
    ("HIV", "concept", 128),
    ("HIV", "covariate", 128),
    ("CHEMBL", "scaffold", 128),
    ("CHEMBLM", "scaffold", 128),
    ("DRUGOOD", "scaffold", 512),
    # --- E2 official split (v13-18 plan): OGBG official scaffold splits ---
    ("OGBHIV", "scaffold", 128),
    ("OGBBACE", "scaffold", 128),
    ("OGBBBBP", "scaffold", 128),
    ("OGBCLINTOX", "scaffold", 64),
    # --- N1 (v13-19 post-check): real non-molecular cell, ego vocabulary ---
    ("IMDBB", "size", 50),
    ("IMDBBD", "density", 50),
    ("PROTB", "size", 100),
    ("PROTBD", "density", 100),
    ("CORAE", "degree", 100),
    ("ARXIVE", "time", 100),
]
SEEDS = [0, 1]
EPOCHS = 60
BATCH = 128
MAX_OOD = 2500


# ---------------------------------------------------------------------------
# DiSCO-core (ICLR'26) ported to molecular graphs
# ---------------------------------------------------------------------------
class DiSCOMol(nn.Module):
    K = 4

    def __init__(self, in_dim, hidden=64, layers=3, C=0, dropout=0.15):
        super().__init__()
        self.enc = make_encoder("gin", in_dim, hidden, layers, dropout)
        d = self.enc.out_dim
        self.C = C
        # one mask MLP per expert (node emb + degree -- molecular stand-in
        # for GSC's [h, deg, cc])
        self.sels = nn.ModuleList(
            [nn.Sequential(nn.Linear(d + 1, hidden), nn.ReLU(),
                           nn.Linear(hidden, 1)) for _ in range(self.K)])
        hdim = d + C
        self.heads = nn.ParameterList(
            [nn.Parameter(torch.zeros(hdim)) for _ in range(self.K)])
        for th in self.heads:
            nn.init.normal_(th, 0, 0.1)
        self.gate = nn.Linear(d, self.K)
        self.tau = 0.5

    def _pool(self, h, b, weights=None):
        return readout(h, b["batch"], b["num_graphs"], weights=weights,
                       normalize=True)

    def forward(self, b):
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        deg = degree(h, b["edge_index"]).unsqueeze(-1) / 5.0
        feat = torch.cat([h, deg.clamp(0, 2)], dim=-1)
        crt = b.get("crt") if self.C > 0 else None
        masks, zs = [], []
        for sel in self.sels:
            m = torch.sigmoid(sel(feat).squeeze(-1))
            masks.append(m)
            zk = self._pool(h, b, weights=m)
            if crt is not None:
                zk = torch.cat([zk, crt], dim=-1)
            zs.append(zk)
        zf = self._pool(h, b)
        pi = torch.softmax(self.gate(zf) / self.tau, dim=-1)
        logits = torch.stack([z @ th for z, th in zip(zs, self.heads)],
                             dim=1)                               # (B, K)
        return dict(zf=zf, masks=masks, zs=zs, pi=pi, logits=logits)

    def loss(self, b):
        out = self.forward(b)
        y = b["y"].float()
        per = F.binary_cross_entropy_with_logits(
            out["logits"], y.unsqueeze(1).expand(-1, self.K), reduction="none")
        cls = (per * out["pi"]).sum(-1).mean()
        M = torch.stack(out["masks"], 0)
        Mc = M - M.mean(-1, keepdim=True)
        G = Mc @ Mc.t()
        dg = G.diag().clamp(min=1e-8).sqrt()
        Cm = G / dg.unsqueeze(-1) / dg.unsqueeze(0)
        div = (Cm - torch.eye(self.K, device=M.device)).abs().mean()
        l1 = torch.stack([m.mean() for m in out["masks"]]).mean()
        ent = -(out["pi"] * out["pi"].clamp(min=1e-8).log()).sum(-1).mean()
        return cls + 0.10 * div + 0.02 * l1 + 0.05 * ent


def collate_crt(graphs):
    b = collate(graphs)
    b["crt"] = torch.tensor(np.stack([g["crt"] for g in graphs]),
                            dtype=torch.float)
    return b


def train_disco(tr, in_dim, C, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DiSCOMol(in_dim, C=C)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, BATCH):
            b = collate_crt([tr[j] for j in perm[i:i + BATCH]])
            opt.zero_grad()
            loss = model.loss(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if ep % 20 == 0:
            print(f"      disco ep{ep} loss {float(loss):.4f}", flush=True)
    model.eval()
    return model


def disco_score(model, gs, bs=64):
    sc = []
    with torch.no_grad():
        for i in range(0, len(gs), bs):
            b = collate_crt(gs[i:i + bs])
            out = model(b)
            pi = out["pi"].unsqueeze(-1)                      # (B, K, 1)
            s = (out["logits"].unsqueeze(-1) * pi).sum(1).squeeze(-1)
            sc.append(s.numpy())
    return np.concatenate(sc)


# ---------------------------------------------------------------------------
# ERM backbone (StrataNet, same protocol as the goodbl anchor)
# ---------------------------------------------------------------------------
def train_erm(tr, in_dim, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StrataNet(in_dim=in_dim, method="eerm")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            b = collate([tr[j] for j in perm[i:i + BATCH]])
            s = model.score(b)
            loss = F.binary_cross_entropy_with_logits(s, b["y"].float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep % 20 == 0:
            print(f"      erm ep{ep} loss {float(loss):.4f}", flush=True)
    model.eval()
    return model


def train_inv(tr, in_dim, epochs, seed, mode):
    """Invariant-learning baselines (W2) on the same ERM backbone with the
    strata as pseudo-environments.  mode: 'irm' | 'groupdro' | 'coral'."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StrataNet(in_dim=in_dim, method="eerm")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n = len(tr)
    eta = 0.5
    w_env = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            b = collate([tr[j] for j in perm[i:i + BATCH]])
            # pseudo-environments = hard strata assignment (argmax of the soft
            # posterior); b["env"] is NOT the strata index
            q = b["q"].argmax(1) if b["q"].dim() > 1 else b["env"]
            s = model.score(b)
            per = F.binary_cross_entropy_with_logits(
                s, b["y"].float(), reduction="none")
            envs = q.unique()
            L = torch.stack([per[q == e].mean() for e in envs])
            if mode == "groupdro":
                if w_env is None or len(w_env) != len(envs):
                    w_env = torch.ones(len(envs))
                loss = (w_env * L).sum()
                with torch.no_grad():
                    w_env = w_env * torch.exp(eta * L.detach())
                    w_env = w_env / w_env.sum()
            elif mode == "irm":
                pen = torch.tensor(0.0)
                p = torch.sigmoid(s)
                for e in envs:
                    pen = pen + (p[q == e] - b["y"][q == e].float()).pow(2).mean()
                loss = per.mean() + 100.0 * pen
            else:  # coral: covariance alignment across pseudo-envs
                z = model.pooled(b)
                K = len(envs)
                covs = []
                for e in envs:
                    ze = z[q == e]
                    ze = ze - ze.mean(0, keepdim=True)
                    covs.append(ze.T @ ze / max(1, ze.shape[0]))
                pen = torch.tensor(0.0)
                for a_i in range(K):
                    for b_i in range(a_i + 1, K):
                        pen = pen + (covs[a_i] - covs[b_i]).pow(2).sum()
                loss = per.mean() + pen / max(1, K * (K - 1) // 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep % 20 == 0:
            print(f"      {mode} ep{ep} loss {float(loss):.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def pooled_psi(model, gs, bs=64):
    """Pooled (rd=64) representation + raw mean pooling for every graph."""
    out_z, out_h = [], []
    for i in range(0, len(gs), bs):
        b = collate(gs[i:i + bs])
        z = model.pooled(b).numpy()
        h = model.enc(b["x"], b["edge_index"], b["batch"])
        zraw = torch.zeros(b["num_graphs"], h.shape[-1])
        zraw.index_add_(0, b["batch"], h)
        zraw = (zraw / torch.bincount(b["batch"],
                                      minlength=b["num_graphs"]
                                      ).unsqueeze(-1).float()).numpy()
        out_z.append(z)
        out_h.append(zraw)
    return np.concatenate(out_z), np.concatenate(out_h)


# ---------------------------------------------------------------------------
# TSA-core (AISTATS'26): SNR-blended representation + head-only TTA
# ---------------------------------------------------------------------------
def _smooth_np(H, ei_of, n_of):
    """One round of mean aggregation per graph (returns per-graph blended z)."""
    zs, zn = [], []
    for gi, (h, ei, n) in enumerate(zip(H, ei_of, n_of)):
        src, dst = ei
        agg = np.zeros_like(h)
        np.add.at(agg, dst, h[src])
        np.add.at(agg, src, h[dst])
        deg = np.bincount(np.concatenate([src, dst]),
                          minlength=n).clip(min=1)[:, None].astype(float)
        hs = 0.5 * h + 0.5 * agg / (2.0 * deg)
        zs.append(h.mean(0))
        zn.append(hs.mean(0))
    return np.stack(zs), np.stack(zn)


@torch.no_grad()
def tsa_repr(model, gs, bs=64):
    """SNR-balanced self/neighbour representation (TSA component ii)."""
    Zs_all, Zn_all = [], []
    for i in range(0, len(gs), bs):
        part = gs[i:i + bs]
        H, ei_of, n_of = [], [], []
        for g in part:
            hh = model.enc(g["x"], g["edge_index"],
                           torch.zeros(g["x"].shape[0], dtype=torch.long)
                           ).detach().numpy()
            H.append(hh)
            ei_of.append(g["edge_index"].numpy())
            n_of.append(g["x"].shape[0])
        zs, zn = _smooth_np(H, ei_of, n_of)
        Zs_all.append(zs)
        Zn_all.append(zn)
    Zs, Zn = np.concatenate(Zs_all), np.concatenate(Zn_all)
    snr_s = (Zs ** 2).sum(1) / (Zs.var(0).sum() + 1e-6)
    snr_n = (Zn ** 2).sum(1) / (Zn.var(0).sum() + 1e-6)
    a = np.clip(snr_s / (snr_s + snr_n + 1e-6), 0.2, 0.8).mean()
    return a * Zs + (1 - a) * Zn, a


def tsa_adapt_head(Z, steps=40, lr=1e-3, seed=0):
    """Adapt a linear head on fixed features by entropy + confident
    pseudo-labels (TSA core, label-free)."""
    rng = np.random.RandomState(seed)
    th = torch.zeros(Z.shape[1], requires_grad=True)
    torch.nn.init.normal_(th, 0, 0.1)
    opt = torch.optim.Adam([th], lr=lr)
    n = len(Z)
    for _ in range(steps):
        idx = rng.choice(n, min(64, n), replace=False)
        z = torch.tensor(Z[idx], dtype=torch.float)
        logits = z @ th
        p = torch.sigmoid(logits)
        ent = -(p * p.clamp(min=1e-6).log()
                + (1 - p) * (1 - p).clamp(min=1e-6).log()).mean()
        conf = (p - 0.5).abs()
        pl = (p > 0.5).float()
        cons = (F.binary_cross_entropy_with_logits(logits, pl,
                                                   reduction="none")
                * (conf > 0.25).float()).mean()
        loss = ent + 0.5 * cons
        opt.zero_grad()
        loss.backward()
        opt.step()
    return th.detach().numpy()


# ---------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(
        f"{d}:{s}" for d, s, _ in CELLS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--vocabs", default="fg")
    ap.add_argument("--inv", action="store_true",
                    help="add IRM/GroupDRO/CORAL arms (W2)")
    ap.add_argument("--out", default="results/sota_crt.json")
    args = ap.parse_args()

    t0 = time.time()
    records = []
    cell_max_sup = {f"{d}:{s}": m for d, s, m in CELLS}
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
            src = assign_strata(src, centers)     # collate needs g["q"]
            ys = (np.array([int(g["label"]) for g in src]) > 0).astype(int)
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            ood = assign_strata(ood, centers)     # collate needs g["q"]
            yt = (np.array([int(g["label"]) for g in ood]) > 0).astype(int)

            # ---- CRT features (fg vocab; zero-label, source-fit standard.) --
            Ps_raw, Pt_raw, _ = build_presence(args.vocabs, src, ood)
            pairs = select_pairs(Ps_raw, Pt_raw)
            Ms, Mt = std_block(Ps_raw, Pt_raw)
            Rs, Rt = (None, None)
            if pairs:
                Rs_raw, Rt_raw = rel_feats(Ps_raw, pairs), rel_feats(
                    Pt_raw, pairs)
                Rs, Rt = std_block(Rs_raw, Rt_raw)
            Cs = np.hstack([Ms] + ([Rs] if Rs is not None else []))
            Ct = np.hstack([Mt] + ([Rt] if Rt is not None else []))
            C = Cs.shape[1]
            for g, cv in zip(src, Cs):
                g["crt"] = cv.astype(np.float32)
            for g, cv in zip(ood, Ct):
                g["crt"] = cv.astype(np.float32)

            # ---- ERM backbone ------------------------------------------------
            erm = train_erm(src, src[0]["x"].shape[1], args.epochs, seed)
            b_ood = collate(ood)
            with torch.no_grad():
                s_erm = erm.score(b_ood).numpy()
            a_erm = auc(s_erm, yt)

            # ---- psi representations ------------------------------------
            psi_s, _ = pooled_psi(erm, src)
            psi_t, _ = pooled_psi(erm, ood)

            # ---- TSA-core on ERM head (adapt theta1 in psi space) --------
            Zt, alpha = tsa_repr(erm, ood)
            mu, sd = psi_s.mean(0), np.where(psi_s.std(0) < 1e-8, 1,
                                             psi_s.std(0))
            Zt_n = (Zt - mu) / sd
            # source head: logistic on standardized psi (the ERM theta1 is
            # entangled with the gate; TSA adapts a clean linear head)
            th_src = fit_logistic((psi_s - mu) / sd, ys, l2=1.0)
            w0 = th_src[1:]
            # TSA adapts the trained source head (warm start), faithful core
            th2 = torch.tensor(w0, dtype=torch.float).requires_grad_(True)
            opt = torch.optim.Adam([th2], lr=1e-3)
            rng2 = np.random.RandomState(seed)
            n = len(Zt_n)
            for _ in range(40):
                idx = rng2.choice(n, min(64, n), replace=False)
                z = torch.tensor(Zt_n[idx], dtype=torch.float)
                logits = z @ th2
                p = torch.sigmoid(logits)
                ent = -(p * p.clamp(min=1e-6).log()
                        + (1 - p) * (1 - p).clamp(min=1e-6).log()).mean()
                conf = (p - 0.5).abs()
                pl = (p > 0.5).float()
                cons = (F.binary_cross_entropy_with_logits(
                    logits, pl, reduction="none")
                    * (conf > 0.25).float()).mean()
                loss = ent + 0.5 * cons
                opt.zero_grad()
                loss.backward()
                opt.step()
            s_tsa = Zt_n @ th2.detach().numpy()
            a_tsa = auc_of(s_tsa, yt)

            # ---- fusion probes (source-trained linear) -------------------
            def probe(Xs, Xt):
                b = fit_logistic(Xs, ys, l2=1.0)
                return auc_of(pred(b, Xt), yt) if b is not None else np.nan

            a_psi = probe((psi_s - mu) / sd, (psi_t - mu) / sd)
            mu_c, sd_c = Cs.mean(0), np.where(Cs.std(0) < 1e-8, 1, Cs.std(0))
            a_fuse = probe(np.hstack([(psi_s - mu) / sd, (Cs - mu_c) / sd_c]),
                           np.hstack([(psi_t - mu) / sd, (Ct - mu_c) / sd_c]))
            a_crt = probe((Cs - mu_c) / sd_c, (Ct - mu_c) / sd_c)

            # TSA on the fusion head (adapt over [psi_blend | CRT])
            Xt_fu = np.hstack([Zt_n, (Ct - mu_c) / sd_c])
            b_fu = fit_logistic(np.hstack([(psi_s - mu) / sd,
                                           (Cs - mu_c) / sd_c]), ys, l2=1.0)
            w0f = b_fu[1:]
            thf = torch.tensor(w0f, dtype=torch.float).requires_grad_(True)
            optf = torch.optim.Adam([thf], lr=1e-3)
            for _ in range(40):
                idx = rng2.choice(n, min(64, n), replace=False)
                z = torch.tensor(Xt_fu[idx], dtype=torch.float)
                logits = z @ thf
                p = torch.sigmoid(logits)
                ent = -(p * p.clamp(min=1e-6).log()
                        + (1 - p) * (1 - p).clamp(min=1e-6).log()).mean()
                conf = (p - 0.5).abs()
                pl = (p > 0.5).float()
                cons = (F.binary_cross_entropy_with_logits(
                    logits, pl, reduction="none")
                    * (conf > 0.25).float()).mean()
                loss = ent + 0.5 * cons
                optf.zero_grad()
                loss.backward()
                optf.step()
            a_tsa_fuse = auc_of(Xt_fu @ thf.detach().numpy(), yt)

            # ---- DiSCO-core and DiSCO+CRT --------------------------------
            disco = train_disco(src, src[0]["x"].shape[1], 0, args.epochs,
                                seed)
            a_disco = auc_of(disco_score(disco, ood), yt)
            disco_c = train_disco(src, src[0]["x"].shape[1], C, args.epochs,
                                  seed)
            a_disco_crt = auc_of(disco_score(disco_c, ood), yt)

            # ---- invariant-learning baselines (W2) ------------------------
            inv = {}
            if args.inv:
                in_dim = src[0]["x"].shape[1]
                for mode in ("irm", "groupdro", "coral"):
                    m = train_inv(src, in_dim, args.epochs, seed, mode)
                    inv[mode] = auc_of(m.score(b_ood).detach().numpy(), yt)
                    print(f"      {mode}={inv[mode]:.4f}", flush=True)

            rec = dict(cell=dspec, seed=seed, C=int(C), alpha=float(alpha),
                       erm=a_erm, disco=a_disco, discoCRT=a_disco_crt,
                       tsa=a_tsa, tsaCRT=a_tsa_fuse, psiFree=a_psi,
                       fuseFree=a_fuse, crtFree=a_crt, **inv,
                       n_ood=len(ood), sec=round(time.time() - t0))
            records.append(rec)
            print(f"[{dspec} s{seed}] " + " ".join(
                f"{k}={v:.4f}" for k, v in rec.items()
                if k in ("erm", "disco", "discoCRT", "tsa", "tsaCRT",
                         "psiFree", "fuseFree", "crtFree",
                         "irm", "groupdro", "coral")),
                flush=True)
            json.dump(records, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
