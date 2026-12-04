# -*- coding: utf-8 -*-
"""P2-4: paper-specified ("official config") DiSCO & TSA on representative cells.

Purpose: answer the rebuttal question "does the ranking survive when DiSCO/TSA
run under their paper-specified configurations rather than our faithful-core
port under a unified budget?"

DiSCO-official (ICLR'26, OpenReview 4XVczusV2K, Appendix C.7):
  - GIN hidden 300, depth 3, dropout 0.5 (GOOD default backbone)
  - K = 8 experts; shared GNN for mask features, then PER-EXPERT GNN on the
    masked graph + per-expert linear head (paper C.1)
  - edge-level Gumbel-sigmoid hard masks, temperature 0.1, straight-through
  - gate: 2-layer MLP (hidden 64, ReLU) over 10 diagnostic features,
    Entmax(alpha=1.38); teacher-student alignment + balance + sparsity losses
  - loss weights: CE 1.0, mask keep-rate reg 1.0 (rho = 0.5), diversity 1.0
    (hinge tau_corr = 0.2, value not given in paper), gate 0.1
  - uniform gating warm-up for the first 10 epochs
  - Adam, weight decay 1e-4, lr 1e-3, batch 256, ReduceLROnPlateau
    (factor 0.5, patience 10, threshold 1e-3) on a held-out source split
  - 60 epochs (unified budget; the paper does not state a total)

  Documented substitutions (paper components needing unavailable signals):
  - H(p_env): entropy of the graph's soft stratum posterior q (k-means strata,
    same pseudo-environments used by our IRM/GroupDRO arms)
  - H(p_spur): entropy of a size-based Bernoulli (nodes vs train median)
  - gate teacher r_k = -CE_k only (wla = wea = 0; the paper gives no values)

TSA-official (Graph-COM/TSA, configs/adapter/TSA_T3A.yaml):
  - frozen ERM backbone (TSA is a GTTA method; the backbone is whatever the
    source model is), graph-level port of the full 3-component algorithm
  - (i) neighborhood alignment: kNN graph (filter_K = 20) over graphs,
    gamma = P_src(Y_v|Y_u) / P_tgt(Y_v|Y_u) from true source labels and
    pseudo-labels; edges touching high-entropy graphs
    (H > pa_ratio * ln C, pa_ratio = 0.1) keep weight 1; degree-normalised
  - (ii) SNR adjustment: per-graph alpha_u = nbr_scale + sigmoid(delta(
    log-norm degree)) - 0.5, trained by CE on confident pseudo-labels
    (H < scale_thre * ln C, scale_thre = 0.1), Adam lr = scale_lr = 1e-3,
    scale_epochs = 1
  - (iii) decision-boundary refinement: T3A pseudo-prototypes with the
    official distance filter (supports per class capped at filter_K = 20)
  - iter_epochs = 1  (two E/M rounds), final prediction = last T3A output

Cells: BBBP:scaffold, BACE:scaffold, OGBCLINTOX:scaffold (two GOOD scaffold
cells + the cell where DiSCO-core collapsed). 5 seeds, paired with Table 1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from ctgnn.nn import make_encoder                     # noqa: E402
from run_good_gate import (load_split, assign_strata,  # noqa: E402
                           kmeans_centers, collate)
from analyze_brics import auc_of                      # noqa: E402
from run_sota_crt import (DS, train_erm)              # noqa: E402

torch.set_num_threads(2)

CELLS = ["BBBP:scaffold", "BACE:scaffold", "OGBCLINTOX:scaffold"]
MAX_OOD = 2500
EPOCHS = 60
K_EXP = 8
HID = 300
TAU_MASK = 0.1
RHO = 0.5
TAU_CORR = 0.2
WARMUP = 10
BATCH = 64          # official tune range {32..512}; 64 keeps RAM in check
                    # under CPU-only parallel shards (hidden 300 x 9 GNNs)
ENTMAX_ALPHA = 1.38
# TSA official (TSA_T3A.yaml)
FILTER_K = 20
PA_RATIO = 0.1
SCALE_THRE = 0.1
SCALE_LR = 1e-3
SCALE_EPOCHS = 1
ITER_EPOCHS = 1


# ---------------------------------------------------------------------------
# generic alpha-entmax (bisection on tau)
# ---------------------------------------------------------------------------
def entmax(z, alpha=ENTMAX_ALPHA, iters=40):
    # p_i = [(alpha-1)(z_i - tau)]_+^{1/(alpha-1)}, row-wise
    a1 = alpha - 1.0
    power = 1.0 / a1
    # tau in [max z - 1/(alpha-1), max z]
    lo = (z.max(-1, keepdim=True).values - 1.0 / a1).expand_as(z).contiguous()
    hi = z.max(-1, keepdim=True).values.expand_as(z).contiguous()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p = (a1 * (z - mid)).clamp(min=0) ** power
        s = p.sum(-1, keepdim=True)
        gt = s > 1.0
        lo = torch.where(gt, mid, lo)
        hi = torch.where(gt, hi, mid)
    tau = 0.5 * (lo + hi)
    return (a1 * (z - tau)).clamp(min=0) ** power


# ---------------------------------------------------------------------------
# edge-weighted GIN (per-expert encoder over the masked graph)
# ---------------------------------------------------------------------------
class WeightedGIN(nn.Module):
    def __init__(self, in_dim, hidden=HID, layers=3, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden] * layers
        for a, b in zip(dims[:-1], dims[1:]):
            self.convs.append(nn.Sequential(
                nn.Linear(a, b), nn.ReLU(), nn.Linear(b, b)))
        self.eps = nn.Parameter(torch.zeros(layers))
        self.dropout = dropout
        self.out_dim = hidden

    def forward(self, x, edge_index, ew):
        h = x
        src, dst = edge_index
        for conv, eps in zip(self.convs, self.eps):
            m = h[src] * ew.unsqueeze(-1)
            agg = torch.zeros(x.shape[0], h.shape[-1], device=h.device)
            agg.index_add_(0, dst, m)
            h = conv((1 + eps) * h + agg)
            h = F.dropout(h, self.dropout, self.training)
        return h


def masked_pool(h, batch, n_graphs, nw):
    s = torch.zeros(n_graphs, h.shape[-1], device=h.device)
    s.index_add_(0, batch, h * nw.unsqueeze(-1))
    w = torch.zeros(n_graphs, device=h.device)
    w.index_add_(0, batch, nw)
    return s / w.clamp(min=1e-6).unsqueeze(-1)


# ---------------------------------------------------------------------------
# DiSCO-official
# ---------------------------------------------------------------------------
class DiSCOOfficial(nn.Module):
    def __init__(self, in_dim, q_dim, size_med):
        super().__init__()
        self.feat_enc = make_encoder("gin", in_dim, HID, 3, 0.5)
        d = self.feat_enc.out_dim
        self.edge_sels = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 1))
            for _ in range(K_EXP)])
        self.expert_gnns = nn.ModuleList([
            WeightedGIN(in_dim) for _ in range(K_EXP)])
        self.heads = nn.ModuleList([
            nn.Linear(HID, 1) for _ in range(K_EXP)])
        self.gate = nn.Sequential(
            nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1))
        self.q_dim = q_dim
        self.size_med = size_med

    def _masks(self, x, edge_index, batch, hard=True):
        h = self.feat_enc(x, edge_index, batch)
        src, dst = edge_index
        ef = torch.cat([h[src], h[dst]], dim=-1)
        masks = []
        for sel in self.edge_sels:
            logit = sel(ef).squeeze(-1)
            if self.training:
                u = torch.rand_like(logit).clamp(1e-8, 1 - 1e-8)
                g = -(-u.log()).clamp(min=1e-8).log()
                soft = torch.sigmoid((logit + g) / TAU_MASK)
            else:
                soft = torch.sigmoid(logit / TAU_MASK)
            if hard:
                m = (soft > 0.5).float() + soft - soft.detach()
            else:
                m = soft
            masks.append(m)
        return masks, h

    def _gate_feats(self, logits, logits_weak, x, edge_index, batch,
                    n_graphs, q):
        feats = []
        for k in range(K_EXP):
            lg = logits[:, k]
            p = torch.sigmoid(lg)
            p2 = torch.stack([1 - p, p], -1).clamp(min=1e-8)
            pw = torch.sigmoid(logits_weak[:, k])
            pw2 = torch.stack([1 - pw, pw], -1).clamp(min=1e-8)
            maxp = p2.max(-1).values
            margin = (p2[..., 1] - 0.5).abs() * 2
            Hp = -(p2 * p2.log()).sum(-1) / np.log(2)
            energy = -torch.logsumexp(torch.stack([-lg, lg], -1), -1)
            kl_weak = (p2 * (p2.log() - pw2.log())).sum(-1)
            kl_peer = torch.zeros_like(maxp)
            for j in range(K_EXP):
                if j == k:
                    continue
                pj = torch.sigmoid(logits[:, j])
                pj2 = torch.stack([1 - pj, pj], -1).clamp(min=1e-8)
                kl_peer = kl_peer + (p2 * (p2.log() - pj2.log())).sum(-1)
            kl_peer = kl_peer / max(K_EXP - 1, 1)
            qc = q.clamp(min=1e-8)
            Henv = -(qc * qc.log()).sum(-1) / np.log(self.q_dim)
            nn_count = torch.zeros(n_graphs, device=x.device)
            nn_count.index_add_(0, batch, torch.ones_like(batch,
                                                          dtype=torch.float))
            ps = torch.sigmoid((nn_count - self.size_med) / 5.0)
            psc = torch.stack([1 - ps, ps], -1).clamp(min=1e-8)
            Hspur = -(psc * psc.log()).sum(-1) / np.log(2)
            ne_count = torch.zeros(n_graphs, device=x.device)
            ne_count.index_add_(0, batch[edge_index[1]],
                                torch.ones(edge_index.shape[1],
                                           device=x.device))
            feats.append(torch.stack([
                maxp, margin, Hp, energy / 10.0, -kl_weak, -kl_peer,
                Henv, Hspur, nn_count / 50.0, ne_count / 100.0], -1))
        return torch.stack(feats, 1)                    # (B, K, 10)

    def forward(self, b, weak=False):
        x, ei, batch, ng = b["x"], b["edge_index"], b["batch"], b["num_graphs"]
        masks, _ = self._masks(x, ei, batch, hard=not weak)
        zs, logits = [], []
        for k in range(K_EXP):
            m = masks[k]
            nw = torch.zeros(x.shape[0], device=x.device)
            cnt = torch.zeros(x.shape[0], device=x.device)
            nw.index_add_(0, ei[0], m)
            nw.index_add_(0, ei[1], m)
            cnt.index_add_(0, ei[0], torch.ones_like(m))
            cnt.index_add_(0, ei[1], torch.ones_like(m))
            nw = nw / cnt.clamp(min=1)
            hk = self.expert_gnns[k](x, ei, m)
            zk = masked_pool(hk, batch, ng, nw)
            zs.append(zk)
            logits.append(self.heads[k](zk).squeeze(-1))
        logits = torch.stack(logits, 1)                 # (B, K)
        return logits, masks

    def forward_all(self, b):
        x, ei, batch, ng = b["x"], b["edge_index"], b["batch"], b["num_graphs"]
        logits, masks = self.forward(b)
        with torch.no_grad():
            drop = self.training
            self.eval()
            logits_w, _ = self.forward(b, weak=True)
            if drop:
                self.train()
        gf = self._gate_feats(logits.detach(), logits_w, x, ei, batch, ng,
                              b["q"])
        pi = entmax(self.gate(gf).squeeze(-1))          # (B, K)
        return logits, masks, pi

    def loss(self, b, epoch):
        logits, masks, pi = self.forward_all(b)
        y = b["y"].float()
        per = F.binary_cross_entropy_with_logits(
            logits, y.unsqueeze(1).expand(-1, K_EXP), reduction="none")
        if epoch < WARMUP:
            cls = per.mean()
        else:
            cls = (per * pi).sum(-1).mean()
        # mask keep-rate reg (soft masks for a smooth signal)
        soft_regs = []
        M = torch.stack(masks, 0)                       # (K, E)
        for k in range(K_EXP):
            soft_regs.append((M[k].mean() - RHO) ** 2)
        reg = torch.stack(soft_regs).mean()
        # diversity hinge on standardised mask correlations
        Mc = M - M.mean(-1, keepdim=True)
        sd = Mc.std(-1, keepdim=True).clamp(min=1e-6)
        Mn = Mc / sd
        Cm = Mn @ Mn.t() / M.shape[1]
        off = Cm[~torch.eye(K_EXP, dtype=bool, device=M.device)]
        div = (off.abs() - TAU_CORR).clamp(min=0).mean()
        # gate loss
        if epoch < WARMUP:
            gate_l = logits.sum() * 0.0
        else:
            r = -per.detach()
            q = F.softmax(r / 1.0, dim=-1)
            pc = pi.clamp(min=1e-8)
            align = (q * (q.clamp(min=1e-8).log() - pc.log())).sum(-1).mean()
            pbar = pi.mean(0).clamp(min=1e-8)
            u = torch.full_like(pbar, 1.0 / K_EXP)
            balance = (u * (u.log() - pbar.log())).sum()
            sparse = -(pc * pc.log()).sum(-1).mean()
            gate_l = align + balance + sparse
        return cls + 1.0 * reg + 1.0 * div + 0.1 * gate_l


def disco_score(model, gs, bs=128):
    sc = []
    with torch.no_grad():
        for i in range(0, len(gs), bs):
            b = collate(gs[i:i + bs])
            logits, _, pi = model.forward_all(b)
            sc.append((logits * pi).sum(-1).numpy())
    return np.concatenate(sc)


def train_disco_official(tr, in_dim, epochs, seed, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(tr)
    ys = np.array([int(g["label"]) > 0 for g in tr])
    rng = np.random.RandomState(1000 + seed)
    idx = rng.permutation(n)
    n_val = max(50, n // 10)
    vidx, tidx = idx[:n_val], idx[n_val:]
    # stratify-ish: shuffle keeps class mix approx; keep simple
    trn = [tr[j] for j in tidx]
    val = [tr[j] for j in vidx]
    q_dim = tr[0]["q"].shape[-1] if np.ndim(tr[0]["q"]) > 0 else 1
    size_med = float(np.median([g["x"].shape[0] for g in tr]))
    model = DiSCOOfficial(in_dim, max(q_dim, 2), size_med)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=10, threshold=1e-3)
    best_va = 0.0
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(trn))
        for i in range(0, len(trn), BATCH):
            b = collate([trn[j] for j in perm[i:i + BATCH]])
            opt.zero_grad()
            loss = model.loss(b, ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            model.eval()
            va = auc_of(disco_score(model, val),
                        (np.array([int(g["label"]) for g in val]) > 0
                         ).astype(int))
            sched.step(va)
            best_va = max(best_va, va)
            print(f"      disco-off ep{ep} loss {float(loss):.4f} "
                  f"val {va:.4f} lr {opt.param_groups[0]['lr']:.2e}",
                  flush=True)
            model.train()
    model.eval()
    return model, best_va


# ---------------------------------------------------------------------------
# TSA-official (graph-level port)
# ---------------------------------------------------------------------------
def knn_edges(Z, k):
    n = len(Z)
    sq = (Z ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)   # O(n^2), not O(n^2 d)
    np.fill_diagonal(d2, np.inf)
    nn_idx = np.argsort(d2, 1)[:, :k]
    src = np.repeat(np.arange(n), k)          # neighbour -> center
    dst = nn_idx.reshape(-1)
    return src, dst                            # edge src -> dst


def edge_distr(labels, src, dst, C=2):
    """P(Y_nbr | Y_ctr) from hard labels, add-one smoothed, row-normalised."""
    M = np.ones((C, C))
    for s, t in zip(src, dst):
        M[labels[t], labels[s]] += 1.0
    return M / M.sum(1, keepdims=True)


def t3a_probs(Z, pl, conf_mask, C=2):
    """T3A: pseudo-prototypes with distance filter (filter_K supports)."""
    protos = np.zeros((C, Z.shape[1]))
    for c in range(C):
        cand = Z[pl == c]
        if len(cand) == 0:
            continue
        mu = cand.mean(0)
        d = ((cand - mu) ** 2).sum(1)
        keep = min(len(cand), FILTER_K)
        supp = cand[np.argsort(d)[:keep]]
        protos[c] = supp.mean(0)
    d2 = ((Z[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
    logits = -d2
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def tsa_official(zs, ys, zt, dir_vec, seed=0):
    """Full 3-component TSA on graph embeddings (psi space).

    zs/ys: source embeddings + true labels; zt: target embeddings;
    dir_vec: the frozen ERM readout direction in the same space."""
    mu, sd = zs.mean(0), zs.std(0) + 1e-6
    Zs, Zt = (zs - mu) / sd, (zt - mu) / sd
    # the frozen ERM boundary in the standardised space:
    # raw logit = z @ dir_vec  =>  Z @ (sd * dir_vec) + mu @ dir_vec
    dir_s = (dir_vec * sd).astype(np.float64)
    bias0 = float(mu @ dir_vec)
    C = 2
    src_e, dst_e = knn_edges(Zs, FILTER_K)
    P_src = edge_distr(ys, src_e, dst_e, C)
    tsrc, tdst = knn_edges(Zt, FILTER_K)
    lnC = np.log(C)
    # learnable SNR params (one "layer" at graph level)
    nbr_scale = torch.ones(1, requires_grad=True)
    delta = torch.nn.Linear(1, 1)
    torch.nn.init.zeros_(delta.weight)
    torch.nn.init.zeros_(delta.bias)
    opt = torch.optim.Adam([nbr_scale] + list(delta.parameters()),
                           lr=SCALE_LR)
    deg = np.bincount(tdst, minlength=len(Zt)).astype(np.float32)
    log_deg = np.log(deg + 1) / np.log(deg.max() + 1)
    probs = None
    for it in range(ITER_EPOCHS + 1):
        # boundary refinement (T3A): first round seeds pseudo-labels from the
        # frozen ERM direction, later rounds from the previous T3A output
        if it == 0:
            init_pl = ((Zt @ dir_s + bias0) > 0).astype(int)
            probs = t3a_probs(Zt, init_pl, None, C)
        # E step: gamma weights with uncertainty masking
        pl = probs.argmax(1)
        ent = -(probs * np.log(probs + 1e-9)).sum(1)
        uncertain = ent > PA_RATIO * lnC
        P_tgt = edge_distr(pl, tsrc, tdst, C)
        ratio = P_src / P_tgt
        w = ratio[pl[tdst], pl[tsrc]].astype(np.float32)
        unc = uncertain[tdst] | uncertain[tsrc]
        w[unc] = 1.0
        w[deg[tdst] == 1] = 1.0
        # degree normalisation (official weight_deg_edge_weight)
        wsum = np.zeros(len(Zt), np.float32)
        np.add.at(wsum, tdst, w)
        wdeg = w * deg[tdst] / np.maximum(wsum[tdst], 1e-6)
        # M step: train alpha params on confident pseudo-labels
        conf_m = ent < SCALE_THRE * lnC
        ZtT = torch.tensor(Zt, dtype=torch.float)
        wT = torch.tensor(wdeg)
        sT = torch.tensor(tsrc)
        dT = torch.tensor(tdst)
        ldT = torch.tensor(log_deg)
        yoh = torch.tensor(np.eye(C)[pl], dtype=torch.float)
        dirT = torch.tensor(dir_s, dtype=torch.float)
        for _ in range(SCALE_EPOCHS):
            opt.zero_grad()
            alpha = nbr_scale + torch.sigmoid(delta(ldT.unsqueeze(-1))
                                              ).squeeze(-1) - 0.5
            agg = torch.zeros_like(ZtT)
            agg.index_add_(0, dT, ZtT[sT] * wT.unsqueeze(-1))
            znew = ZtT + alpha.unsqueeze(-1) * agg
            logit = znew @ dirT + float(bias0)
            prob = torch.sigmoid(logit)
            p2 = torch.stack([1 - prob, prob], -1).clamp(min=1e-8)
            loss = -(yoh[conf_m] * p2[conf_m].log()).sum(-1).mean()
            loss.backward()
            opt.step()
        # final representation with updated alpha, then T3A again
        with torch.no_grad():
            alpha = (nbr_scale + torch.sigmoid(delta(ldT.unsqueeze(-1))
                                               ).squeeze(-1) - 0.5).numpy()
        agg = np.zeros_like(Zt)
        np.add.at(agg, tdst, Zt[tsrc] * wdeg[:, None])
        Zt = Zt + alpha[:, None] * agg
        probs = t3a_probs(Zt, probs.argmax(1), None, C)
    return probs[:, 1]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="results/p2_official_sota.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arms", default="erm,tsa,disco",
                    help="comma list; 'disco' alone skips ERM/TSA (for the "
                         "lr-selection re-run, joined later by (cell, seed))")
    ap.add_argument("--disco-lr", type=float, default=1e-3,
                    help="DiSCO learning rate; the official protocol tunes "
                         "lr in {1e-3, 5e-4, 1e-4} by validation")
    args = ap.parse_args()
    arms = set(args.arms.split(","))

    done = set()
    if args.resume and os.path.exists(args.out):
        for r in json.load(open(args.out)):
            done.add((r["cell"], r["seed"]))

    cell_max_sup = {f"{d}:{s}": m for d, s, m in
                    [("BBBP", "scaffold", 256), ("BACE", "scaffold", 128),
                     ("OGBCLINTOX", "scaffold", 64)]}
    records = []
    if args.resume and os.path.exists(args.out):
        records = json.load(open(args.out))

    for dspec in args.cells.split(","):
        ds, shift = dspec.split(":")
        cfg = DS[ds]
        max_sup = cell_max_sup[dspec]
        cap = min(cfg["train_cap"] or 6000, 6000)
        for seed in [int(x) for x in args.seeds.split(",")]:
            if (dspec, seed) in done:
                print(f"[skip] {dspec} s{seed}", flush=True)
                continue
            t0 = time.time()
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
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            ood = assign_strata(ood, centers)
            yt = (np.array([int(g["label"]) for g in ood]) > 0).astype(int)
            in_dim = src[0]["x"].shape[1]

            rec = dict(cell=dspec, seed=seed)

            if "erm" in arms or "tsa" in arms:
                # ERM reference (same protocol as Table 1)
                erm = train_erm(src, in_dim, args.epochs, seed)
                from run_sota_crt import pooled_psi
                zt_raw, _ = pooled_psi(erm, ood)
                zs_raw, _ = pooled_psi(erm, src[:2000])
                ys_sub = (np.array([int(g["label"]) for g in src[:2000]])
                          > 0).astype(int)

                def psi_np(z):
                    A = erm.A.detach().numpy()
                    za = z @ A
                    return np.concatenate(
                        [z, np.where(za > 0, za, np.exp(za) - 1)], axis=1)

                zs = psi_np(zs_raw)
                zt = psi_np(zt_raw)
                dir_vec = erm.theta1.detach().numpy().astype(np.float64)
                with torch.no_grad():
                    sc_erm = []
                    for i in range(0, len(ood), 128):
                        b = collate(ood[i:i + 128])
                        sc_erm.append(erm.score(b).numpy())
                rec["erm"] = float(auc_of(np.concatenate(sc_erm), yt))

                if "tsa" in arms:
                    print(f"  [{dspec} s{seed}] TSA-official ...", flush=True)
                    s_tsa = tsa_official(zs, ys_sub, zt, dir_vec, seed)
                    rec["tsa_official"] = float(auc_of(s_tsa, yt))

            if "disco" in arms:
                print(f"  [{dspec} s{seed}] DiSCO-official "
                      f"(lr={args.disco_lr:g}) ...", flush=True)
                disco, best_va = train_disco_official(
                    src, in_dim, args.epochs, seed, lr=args.disco_lr)
                rec["disco_official"] = float(
                    auc_of(disco_score(disco, ood), yt))
                rec["disco_val"] = float(best_va)
                rec["disco_lr"] = args.disco_lr

            rec["minutes"] = round((time.time() - t0) / 60, 2)
            records.append(rec)
            json.dump(records, open(args.out, "w"), indent=1)
            print(f"[done] {dspec} s{seed} "
                  + " ".join(f"{k} {rec[k]:.4f}" for k in
                             ("erm", "tsa_official", "disco_official",
                              "disco_val") if k in rec)
                  + f" ({rec['minutes']} min)", flush=True)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
