"""P1b: can the transfer gate itself be used as the mask selector?

Motivation
----------
v7 (per-attribute learned masks) reached subF1 .394 with the training-time
objective (BCE + L1).  Its errors are *omissions*: precision .99, recall .25.
The transfer decision, on the other hand, is made by a likelihood-ratio
statistic on the support set -- a criterion that is one level closer to the
thing we care about (does refitting this attribute help on the target?).

This script asks whether that statistic can double as a mask selector:

  gatefallback :  masks of *rejected* attributes fall back to uniform
                  (gamma_k = 0 -> m_k := 1), accepted ones keep the learned m
  gateselect   :  for each attribute independently, choose the pooling
                  fraction f_k that maximises  Delta_k(f) - penalty, where
                  Delta_k(f) is the very LR statistic the gate uses.

Both are test-time only: the encoder and the source readout are untouched, so
any change is attributable to the mask used for pooling.

Usage
-----
    python scripts/run_gate_mask.py --seeds 0 --supports 8,32,128,256
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from ctgnn.data.batch import readout                       # noqa: E402
from ctgnn.data.gsc import (NUM_ATTR, NUM_FEAT, SHIFTED_ATTRS,  # noqa: E402
                            collate_multi)
from ctgnn.sms import (SMSNet, _fit_theta, chi2_95, evaluate)  # noqa: E402

import run_gsc                                              # noqa: E402

CANDS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]


# ---------------------------------------------------------------------------
# batching: encode once, re-pool many times
# ---------------------------------------------------------------------------
def prep(model, graphs, bs: int = 64):
    model.eval()
    cache = []
    with torch.no_grad():
        for i in range(0, len(graphs), bs):
            b = collate_multi(graphs[i:i + bs])
            h = model.enc(b["x"], b["edge_index"], b["batch"])
            s = model.select(h, b)                       # (N, K) in (0, 1)
            if s.dim() == 1:
                s = s.unsqueeze(-1).expand(-1, NUM_ATTR)
            cache.append(dict(b=b, h=h, s=s,
                              y=b["y"], causal=b["causal"]))
    return cache


def masks_topf(cache, fracs, learned_soft=None):
    """Per-graph top-f node masks.  ``fracs`` is a scalar or a length-K list;
    ``fracs[k] is None`` means 'keep the learned soft mask for column k'."""
    out = []
    for c in cache:
        s, idx, G = c["s"], c["b"]["batch"], c["b"]["num_graphs"]
        m = torch.zeros_like(s)
        order = torch.argsort(idx, stable=True)
        for g in range(G):
            nodes = order[idx[order] == g]
            for k in range(NUM_ATTR):
                f = fracs[k] if isinstance(fracs, (list, tuple)) else fracs
                if f is None:
                    m[nodes, k] = (learned_soft if learned_soft is not None
                                   else s)[nodes, k]
                    continue
                if f >= 1.0:
                    m[nodes, k] = 1.0
                    continue
                kk = max(1, int(round(f * len(nodes))))
                top = nodes[torch.topk(s[nodes, k], kk).indices]
                m[top, k] = 1.0
        out.append(m)
    return out


@torch.no_grad()
def psi_of(model, cache, masks):
    ps = []
    for c, m in zip(cache, masks):
        b = c["b"]
        z = torch.stack([readout(c["h"], b["batch"], b["num_graphs"],
                                 weights=m[:, k], normalize=True)
                         for k in range(NUM_ATTR)], dim=1)
        ps.append(model._psi_of(z))
    return torch.cat(ps)


def cat_y(cache):
    return torch.cat([c["y"] for c in cache])


def cat_causal(cache):
    return torch.cat([c["causal"] for c in cache])


# ---------------------------------------------------------------------------
# gate statistic reused as a selection criterion
# ---------------------------------------------------------------------------
def penalty_of(model, n: int, n_bic: float) -> float:
    return max(chi2_95(model.rd),
               model.rd * float(np.log(max(n, 2))) * n_bic)


def gains_of(model, psi, y, n_bic: float = 0.0):
    src = model.theta.detach()
    n = psi.shape[0]
    pen = penalty_of(model, n, n_bic)
    gs, fits = [], []
    for k in range(NUM_ATTR):
        pk = psi[:, k, :]
        nll0 = float(F.binary_cross_entropy_with_logits(
            pk @ src[k], y[:, k], reduction="mean"))
        nll1, th = _fit_theta(pk, y[:, k], src[k])
        gs.append(2.0 * n * (nll0 - nll1))
        fits.append(th)
    return gs, fits, pen


@torch.no_grad()
def acc_of(model, psi, y, theta):
    logits = torch.einsum("bkr,kr->bk", psi, theta)
    acc = ((logits > 0).float() == y).float().mean(0)
    return acc


def subf1_of(masks, causal):
    m = torch.cat(masks)
    pred = (m >= 0.5).float().max(dim=-1).values
    tp = (pred * causal).sum()
    prec = tp / pred.sum().clamp(min=1)
    rec = tp / causal.sum().clamp(min=1)
    return dict(prec=float(prec), rec=float(rec),
                f1=float(2 * prec * rec / (prec + rec).clamp(min=1e-6)),
                cover=float(pred.mean()))


def assemble(model, gs, fits, pen, sup_gains):
    theta = model.theta.detach().clone()
    refit = [k for k in range(NUM_ATTR) if sup_gains[k] > pen]
    for k in refit:
        theta[k] = fits[k]
    return theta, refit


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--n-bic", type=float, default=0.0)
    ap.add_argument("--supports", default="8,32,128,256")
    ap.add_argument("--out", default="results/gate_mask_v9.json")
    ap.add_argument("--ckpt-dir", default="results/ckpt")
    args = ap.parse_args()

    supports = [int(x) for x in args.supports.split(",")]
    os.makedirs(args.ckpt_dir, exist_ok=True)
    records = []

    for seed in [int(s) for s in args.seeds.split(",")]:
        print(f"[seed {seed}] training", flush=True)
        cfg = run_gsc.Cfg(epochs=args.epochs, readout_dim=64,
                          per_attr_mask=True)
        data = run_gsc.load(cfg, args.n_train, args.n_test, seed)
        ck = os.path.join(args.ckpt_dir, f"gsc_v9_s{seed}.pt")
        model = SMSNet(cfg, NUM_FEAT)
        if os.path.exists(ck):
            model.load_state_dict(torch.load(ck, weights_only=True))
            print("  loaded ckpt", flush=True)
        else:
            model = run_gsc.train(cfg, data, seed)
            torch.save(model.state_dict(), ck)
        model.eval()

        base = {sp: evaluate(model, data[sp]) for sp in
                ["ID", "E1", "E2", "E3", "E4", "E5", "E6"]}
        print("  ID %.3f E1 %.3f E2 %.3f E3 %.3f E4 %.3f E5 %.3f E6 %.3f subF1 %.3f"
              % (base["ID"]["acc"], base["E1"]["acc"], base["E2"]["acc"],
                 base["E3"]["acc"], base["E4"]["acc"], base["E5"]["acc"],
                 base["E6"]["acc"], base["ID"]["sub_f1"]), flush=True)

        cache_t = prep(model, data["E6"])
        y_t = cat_y(cache_t)
        cau_t = cat_causal(cache_t)

        pool = data["E6_pool"]
        for n in supports:
            support = pool[:n]
            cache_s = prep(model, support)
            y_s = cat_y(cache_s)
            row = dict(seed=seed, n=n, rd=64)
            n_pen = penalty_of(model, n, args.n_bic)

            # ---- arm 1: learned soft mask (v7 reproduction) -------------
            m_learned_s = [c["s"] for c in cache_s]
            m_learned_t = [c["s"] for c in cache_t]
            psi_s = psi_of(model, cache_s, m_learned_s)
            gs, fits, pen = gains_of(model, psi_s, y_s, args.n_bic)
            theta, refit = assemble(model, gs, fits, pen, gs)
            psi_t = psi_of(model, cache_t, m_learned_t)
            acc = acc_of(model, psi_t, y_t, theta)
            row["learned"] = dict(
                acc=float(acc.mean()),
                acc_shifted=float(acc[list(SHIFTED_ATTRS)].mean()),
                acc_kept=float(acc[[k for k in range(NUM_ATTR)
                                    if k not in SHIFTED_ATTRS]].mean()),
                per_attr=acc.tolist(), refit=refit, gain=gs, pen=pen,
                **subf1_of(m_learned_t, cau_t))

            # ---- scan f per attribute: Delta_k(f) ------------------------
            grid = {}
            for f in CANDS:
                ps = psi_of(model, cache_s, masks_topf(cache_s, f))
                g_f, fit_f, _ = gains_of(model, ps, y_s, args.n_bic)
                grid[f] = (g_f, fit_f)
            row["grid_gain"] = {str(f): grid[f][0] for f in CANDS}

            # ---- arm 2: gateselect (per-attribute argmax of Delta - pen) --
            fracs = []
            for k in range(NUM_ATTR):
                best = max(CANDS, key=lambda f: grid[f][0][k] - n_pen)
                fracs.append(best)
            psi_s2 = psi_of(model, cache_s, masks_topf(cache_s, fracs))
            gs2, fits2, pen2 = gains_of(model, psi_s2, y_s, args.n_bic)
            theta2, refit2 = assemble(model, gs2, fits2, pen2, gs2)
            m_t2 = masks_topf(cache_t, fracs)
            psi_t2 = psi_of(model, cache_t, m_t2)
            acc2 = acc_of(model, psi_t2, y_t, theta2)
            row["gateselect"] = dict(
                acc=float(acc2.mean()),
                acc_shifted=float(acc2[list(SHIFTED_ATTRS)].mean()),
                acc_kept=float(acc2[[k for k in range(NUM_ATTR)
                                     if k not in SHIFTED_ATTRS]].mean()),
                per_attr=acc2.tolist(), refit=refit2, gain=gs2, pen=pen2,
                fracs=fracs, **subf1_of(m_t2, cau_t))

            # ---- arm 3: gatefallback (rejected -> uniform) ---------------
            fr = [None if k in refit else 1.0 for k in range(NUM_ATTR)]
            psi_s3 = psi_of(model, cache_s, masks_topf(cache_s, fr,
                                                       learned_soft=None))
            gs3, fits3, pen3 = gains_of(model, psi_s3, y_s, args.n_bic)
            theta3, refit3 = assemble(model, gs3, fits3, pen3, gs3)
            m_t3 = masks_topf(cache_t, fr)
            psi_t3 = psi_of(model, cache_t, m_t3)
            acc3 = acc_of(model, psi_t3, y_t, theta3)
            row["gatefallback"] = dict(
                acc=float(acc3.mean()),
                acc_shifted=float(acc3[list(SHIFTED_ATTRS)].mean()),
                acc_kept=float(acc3[[k for k in range(NUM_ATTR)
                                     if k not in SHIFTED_ATTRS]].mean()),
                per_attr=acc3.tolist(), refit=refit3, gain=gs3, pen=pen3,
                fracs=fr, **subf1_of(m_t3, cau_t))

            # ---- arm 4: gateselect + fallback on rejected ---------------
            fr4 = [fracs[k] if k in refit2 else 1.0 for k in range(NUM_ATTR)]
            psi_s4 = psi_of(model, cache_s, masks_topf(cache_s, fr4))
            gs4, fits4, pen4 = gains_of(model, psi_s4, y_s, args.n_bic)
            theta4, refit4 = assemble(model, gs4, fits4, pen4, gs4)
            m_t4 = masks_topf(cache_t, fr4)
            psi_t4 = psi_of(model, cache_t, m_t4)
            acc4 = acc_of(model, psi_t4, y_t, theta4)
            row["gateselect_fb"] = dict(
                acc=float(acc4.mean()),
                acc_shifted=float(acc4[list(SHIFTED_ATTRS)].mean()),
                acc_kept=float(acc4[[k for k in range(NUM_ATTR)
                                     if k not in SHIFTED_ATTRS]].mean()),
                per_attr=acc4.tolist(), refit=refit4, gain=gs4, pen=pen4,
                fracs=fr4, **subf1_of(m_t4, cau_t))

            # ---- arm 5: gateselect only where the gate accepted ----------
            # rejected attributes keep the learned mask: their theta_k is
            # frozen, so changing the pooling would shift z under a readout
            # that never saw the new z (representation contract).
            fr5 = [fracs[k] if k in refit2 else None for k in range(NUM_ATTR)]
            psi_s5 = psi_of(model, cache_s, masks_topf(cache_s, fr5))
            gs5, fits5, pen5 = gains_of(model, psi_s5, y_s, args.n_bic)
            theta5, refit5 = assemble(model, gs5, fits5, pen5, gs5)
            m_t5 = masks_topf(cache_t, fr5)
            psi_t5 = psi_of(model, cache_t, m_t5)
            acc5 = acc_of(model, psi_t5, y_t, theta5)
            row["gateselect_acc"] = dict(
                acc=float(acc5.mean()),
                acc_shifted=float(acc5[list(SHIFTED_ATTRS)].mean()),
                acc_kept=float(acc5[[k for k in range(NUM_ATTR)
                                     if k not in SHIFTED_ATTRS]].mean()),
                per_attr=acc5.tolist(), refit=refit5, gain=gs5, pen=pen5,
                fracs=fr5, **subf1_of(m_t5, cau_t))

            # ---- arm 6/7: de-biased version — select on A, gate on B ----
            # The literal arms reuse one support set twice (choose f by
            # Delta, then decide by Delta): the statistic is maximised over
            # the candidates, so it is no longer calibrated.  Splitting the
            # support restores the size control at the cost of n/2.
            if n >= 16:
                h = n // 2
                cache_A, cache_B = prep(model, support[:h]), prep(model, support[h:])
                y_A, y_B = cat_y(cache_A), cat_y(cache_B)

                psi_B0 = psi_of(model, cache_B, [c["s"] for c in cache_B])
                gsB0, fitsB0, penB0 = gains_of(model, psi_B0, y_B, args.n_bic)
                thB0, rfB0 = assemble(model, gsB0, fitsB0, penB0, gsB0)
                aB0 = acc_of(model, psi_t, y_t, thB0)
                row["split_learned"] = dict(
                    acc=float(aB0.mean()), refit=rfB0, gain=gsB0,
                    acc_shifted=float(aB0[list(SHIFTED_ATTRS)].mean()))

                grid_A = {}
                for f in CANDS:
                    gA, _, _ = gains_of(model, psi_of(
                        model, cache_A, masks_topf(cache_A, f)), y_A, args.n_bic)
                    grid_A[f] = gA
                penA = penalty_of(model, h, args.n_bic)
                fracsA = [max(CANDS, key=lambda f: grid_A[f][k] - penA)
                          for k in range(NUM_ATTR)]
                psi_B1 = psi_of(model, cache_B, masks_topf(cache_B, fracsA))
                gsB1, fitsB1, penB1 = gains_of(model, psi_B1, y_B, args.n_bic)
                thB1, rfB1 = assemble(model, gsB1, fitsB1, penB1, gsB1)
                m_tB1 = masks_topf(cache_t, fracsA)
                aB1 = acc_of(model, psi_of(model, cache_t, m_tB1), y_t, thB1)
                row["split_gateselect"] = dict(
                    acc=float(aB1.mean()), refit=rfB1, gain=gsB1, fracs=fracsA,
                    acc_shifted=float(aB1[list(SHIFTED_ATTRS)].mean()),
                    **subf1_of(m_tB1, cau_t))

            # ---- arm 8: select f by held-out *accuracy* on A ------------
            # The natural control for arm 7: same split, same candidates,
            # but the selection criterion is the proper scoring rule
            # (accuracy on unseen support labels) instead of the LR
            # statistic.  If the gate statistic carried no extra information
            # beyond "does this mask validate", the two should agree.
            if n >= 16:
                src = model.theta.detach()
                accA = {}
                for f in CANDS:
                    pA = psi_of(model, cache_A, masks_topf(cache_A, f))
                    pB = psi_of(model, cache_B, masks_topf(cache_B, f))
                    row_acc = []
                    for k in range(NUM_ATTR):
                        _, th = _fit_theta(pA[:, k, :], y_A[:, k], src[k])
                        pr = (pB[:, k, :] @ th > 0).float()
                        row_acc.append(float((pr == y_B[:, k]).float().mean()))
                    accA[f] = row_acc
                fracsC = [max(CANDS, key=lambda f: accA[f][k])
                          for k in range(NUM_ATTR)]
                psi_B2 = psi_of(model, cache_B, masks_topf(cache_B, fracsC))
                gsB2, fitsB2, penB2 = gains_of(model, psi_B2, y_B, args.n_bic)
                thB2, rfB2 = assemble(model, gsB2, fitsB2, penB2, gsB2)
                m_tB2 = masks_topf(cache_t, fracsC)
                aB2 = acc_of(model, psi_of(model, cache_t, m_tB2), y_t, thB2)
                row["accselect"] = dict(
                    acc=float(aB2.mean()), refit=rfB2, gain=gsB2, fracs=fracsC,
                    acc_shifted=float(aB2[list(SHIFTED_ATTRS)].mean()),
                    val_acc={str(f): accA[f] for f in CANDS},
                    **subf1_of(m_tB2, cau_t))

            # ---- reference: fixed f, all attributes ---------------------
            row["fixed"] = {}
            for f in CANDS:
                g_f, fit_f = grid[f]
                th_f, rf_f = assemble(model, g_f, fit_f, n_pen, g_f)
                a_f = acc_of(model, psi_of(model, cache_t,
                                           masks_topf(cache_t, f)), y_t, th_f)
                row["fixed"][str(f)] = dict(acc=float(a_f.mean()), refit=rf_f)

            print("  n=%3d  learned %.3f (subF1 %.3f)  gateselect %.3f (subF1 %.3f)"
                  "  fallback %.3f  sel+fb %.3f  fracs %s"
                  % (n, row["learned"]["acc"], row["learned"]["f1"],
                     row["gateselect"]["acc"], row["gateselect"]["f1"],
                     row["gatefallback"]["acc"], row["gateselect_fb"]["acc"],
                     [round(x, 2) for x in fracs]), flush=True)
            records.append(row)

        for name, m in base.items():
            records.append(dict(seed=seed, split=name, method="SMS-CT",
                                rd=64, per_attr_mask=True, **m))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(records, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
