"""Empirical family-wise error rate of the per-attribute transfer gate.

The gate decides, for each of the K=8 attributes independently, whether to
refit that attribute's readout on a labelled support set: accept iff
Delta_k > pen (level-alpha LR).  K independent level-alpha tests do *not*
control the family-wise error rate: the nominal bound is 1-(1-alpha)^K = .337
at alpha=.05, K=8.

This script measures the *actual* FWER on the four null environments
(E1-E4: covariate / degree shift, mechanisms unchanged) where a correct gate
must reject every attribute.  E6 (mechanism flip on {2,5}) is included as the
positive control.

Usage:
    python scripts/run_fwer.py --seeds 0,1,2,3 --supports 8,32,128
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from ctgnn.data.gsc import NUM_ATTR, NUM_FEAT  # noqa: E402
from ctgnn.sms import SMSNet, _fit_theta  # noqa: E402
from ctgnn.gate import SegmentedGate, param_pvalue  # noqa: E402

import run_gsc                                                  # noqa: E402
import run_gate_mask as gm                                      # noqa: E402

NULL_ENVS = ["E1", "E2", "E3", "E4"]
ALT_ENVS = ["E6"]
BH_Q = 0.10


def chi2_1_p(delta: float) -> float:
    """p-value of 2n(nll0-nll1) ~ chi2_1, i.e. erfc(sqrt(delta/2))."""
    if delta <= 0:
        return 1.0
    return math.erfc(math.sqrt(delta / 2.0))


def bh_accept(gs, pen, q: float = BH_Q):
    """Benjamini-Hochberg at level q on the K per-attribute LR statistics.

    The level-alpha gate accepts {k : Delta_k > pen}.  BH instead works on
    p-values p_k = erfc(sqrt(Delta_k / 2)) and rejects the largest prefix
    that satisfies p_(i) <= i*q/K.  The penalty term ``pen`` is a BIC-style
    margin and plays no role in the p-value; it is kept in the signature so
    the two rules stay comparable.
    """
    p = np.array([chi2_1_p(float(g)) for g in gs])
    order = np.argsort(p)
    k_max = 0
    for i, idx in enumerate(order, start=1):
        if p[idx] <= i * q / NUM_ATTR:
            k_max = i
    return sorted(int(order[i]) for i in range(k_max))


def gate_on(model, graphs, n_support, target_graphs=None):
    """Split ``graphs`` into support (first n) + target (rest); return accepts."""
    support = graphs[:n_support]
    target = target_graphs if target_graphs is not None else graphs[n_support:]
    cs = gm.prep(model, support)
    psi_s = gm.psi_of(model, cs, [c["s"] for c in cs])
    y_s = gm.cat_y(cs)
    gs, fits, pen = gm.gains_of(model, psi_s, y_s, 0.0)
    accept = [int(k) for k in range(NUM_ATTR) if gs[k] > pen]

    out = dict(n=n_support, accept=accept, gain=[float(g) for g in gs],
               pen=float(pen), accept_bh=bh_accept(gs, pen, q=BH_Q))
    if target is not None and len(target):
        ct = gm.prep(model, target)
        psi_t = gm.psi_of(model, ct, [c["s"] for c in ct])
        theta, _ = gm.assemble(model, gs, fits, pen, gs)
        acc = gm.acc_of(model, psi_t, gm.cat_y(ct), theta)
        out["acc"] = float(acc.mean())
        out["acc_shifted"] = float(acc[list(gm.SHIFTED_ATTRS)].mean())
        # counterfactual: reject everything (no refit at all)
        acc0 = gm.acc_of(model, psi_t, gm.cat_y(ct), model.theta.detach())
        out["acc_reject_all"] = float(acc0.mean())
    return out


def split_gate(model, graphs, n_support, q=BH_Q, seed=0):
    """Honest LR statistic via sample splitting: fit on A, test on B.

    ``gains_of`` computes the refit likelihood on the *same* support set it
    fitted on, so its statistic is an in-sample improvement, not a nested LR
    statistic under H0 (the fixed chi2_95(rd) penalty is what keeps it usable).
    Splitting the support set makes 2*n_B*(nll0-nll1) ~ chi2_1 valid, which is
    the precondition for any FDR procedure.
    """
    support = graphs[:n_support]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(support))
    half = len(support) // 2
    A = [support[i] for i in perm[:half]]
    B = [support[i] for i in perm[half:]]
    cA, cB = gm.prep(model, A), gm.prep(model, B)
    psiA = gm.psi_of(model, cA, [c["s"] for c in cA])
    psiB = gm.psi_of(model, cB, [c["s"] for c in cB])
    yA, yB = gm.cat_y(cA), gm.cat_y(cB)
    src = model.theta.detach()
    nB = psiB.shape[0]
    ps = []
    for k in range(NUM_ATTR):
        nll0 = float(F.binary_cross_entropy_with_logits(
            psiB[:, k] @ src[k], yB[:, k], reduction="mean"))
        _, th = _fit_theta(psiA[:, k], yA[:, k], src[k])
        nll1 = float(F.binary_cross_entropy_with_logits(
            psiB[:, k] @ th, yB[:, k], reduction="mean"))
        ps.append(chi2_1_p(2.0 * nB * (nll0 - nll1)))
    p = np.array(ps)
    order = np.argsort(p)
    k_max = 0
    for i, idx in enumerate(order, start=1):
        if p[idx] <= i * q / NUM_ATTR:
            k_max = i
    return dict(accept_bh_split=sorted(int(order[i]) for i in range(k_max)),
                p_split=[float(x) for x in p])


def split_boot_gate(model, graphs, n_support, q=BH_Q, seed=0, n_sim=199):
    """Rule 2': same split as split_gate, but the p-value is calibrated by a
    parametric bootstrap under H0 instead of chi2_1 (whose null is centred at
    -m, which costs a factor 5-10 in samples -- see results/theory_verify.json).
    """
    support = graphs[:n_support]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(support))
    half = len(support) // 2
    A = [support[i] for i in perm[:half]]
    B = [support[i] for i in perm[half:]]
    cA, cB = gm.prep(model, A), gm.prep(model, B)
    psiA = gm.psi_of(model, cA, [c["s"] for c in cA])
    psiB = gm.psi_of(model, cB, [c["s"] for c in cB])
    yA, yB = gm.cat_y(cA), gm.cat_y(cB)
    src = model.theta.detach()
    ps = []
    for k in range(NUM_ATTR):
        _, th = _fit_theta(psiA[:, k], yA[:, k], src[k])
        p, _ = param_pvalue(psiB[:, k], yB[:, k], src[k], th,
                            n_sim=n_sim, seed=seed * 31 + k)
        ps.append(p)
    p = np.array(ps)
    order = np.argsort(p)
    k_max = 0
    for i, idx in enumerate(order, start=1):
        if p[idx] <= i * q / NUM_ATTR:
            k_max = i
    return dict(accept_bh_boot=sorted(int(order[i]) for i in range(k_max)),
                p_boot=[float(x) for x in p])


def segmented_eval(model, graphs, n_support, target_graphs, n_switch=0,
                   n_sim=0):
    """SegmentedGate on the same support/target protocol as gate_on()."""
    support = graphs[:n_support]
    cs = gm.prep(model, support)
    psi_s = gm.psi_of(model, cs, [c["s"] for c in cs])
    y_s = gm.cat_y(cs)
    gate = SegmentedGate(model, q=0.10, n_switch=n_switch, n_sim=n_sim)
    accept, thetas, meta = gate.deploy(psi_s, y_s)
    ct = gm.prep(model, target_graphs)
    psi_t = gm.psi_of(model, ct, [c["s"] for c in ct])
    acc = gm.acc_of(model, psi_t, gm.cat_y(ct),
                    torch.stack([t.detach() for t in thetas]))
    tag = "seg_boot" if n_sim else "seg"
    return {f"accept_{tag}": accept, f"acc_{tag}": float(acc.mean()),
            f"acc_{tag}_shifted": float(acc[list(gm.SHIFTED_ATTRS)].mean()),
            f"{tag}_mode": meta["mode"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--supports", default="8,32,128")
    ap.add_argument("--ckpt-dir", default="results/ckpt")
    ap.add_argument("--out", default="results/fwer_v11.json")
    args = ap.parse_args()

    supports = [int(x) for x in args.supports.split(",")]
    recs = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        cfg = run_gsc.Cfg(epochs=args.epochs, readout_dim=64,
                          per_attr_mask=True)
        data = run_gsc.load(cfg, args.n_train, args.n_test, seed)
        ck = os.path.join(args.ckpt_dir, f"gsc_v9_s{seed}.pt")
        model = SMSNet(cfg, NUM_FEAT)
        model.load_state_dict(torch.load(ck, weights_only=True))
        model.eval()
        print(f"[seed {seed}] loaded", flush=True)

        for n in supports:
            for env in NULL_ENVS + ALT_ENVS:
                r = gate_on(model, data[env], n)
                r.update(split_gate(model, data[env], n, seed=seed))
                tg = data[env][n:] if len(data[env]) > n else data[env]
                r.update(segmented_eval(model, data[env], n, tg))
                r.update(segmented_eval(model, data[env], n, tg, n_sim=199))
                r.update(split_boot_gate(model, data[env], n, seed=seed))
                r.update(seed=seed, split=env, null=env in NULL_ENVS)
                recs.append(r)
                print(f"  n={n:3d} {env} accept={r['accept']} "
                      f"acc={r.get('acc', float('nan')):.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(recs, open(args.out, "w"), indent=1)
    summarize(recs, supports)


def summarize(recs, supports):
    print("\n=== empirical gate behaviour (4 seeds) ===")
    print("  n | level-alpha: FWER |A| | BH(in-sample): FWER |A| "
          "| BH(split): FWER |A| | seg: FWER |A| "
          "|| E6 attr2 detect (alpha/split/seg)" % {"q": BH_Q})
    for n in supports:
        null = [r for r in recs if r["n"] == n and r["null"]]
        alt = [r for r in recs if r["n"] == n and not r["null"]]
        row = []
        for key in ("accept", "accept_bh", "accept_bh_split", "accept_seg",
                    "accept_bh_boot", "accept_seg_boot"):
            fwer = np.mean([len(r[key]) > 0 for r in null])
            sz = np.mean([len(r[key]) for r in null])
            row.append((fwer, sz))
        det = np.mean([[2 in r["accept"] for r in alt]])
        det_sp = np.mean([[2 in r["accept_bh_split"] for r in alt]])
        det_sg = np.mean([[2 in r["accept_seg"] for r in alt]])
        det_bt = np.mean([[2 in r["accept_bh_boot"] for r in alt]])
        det_sb = np.mean([[2 in r["accept_seg_boot"] for r in alt]])
        med = np.mean([len(r["accept"]) for r in alt])
        med_sp = np.mean([len(r["accept_bh_split"]) for r in alt])
        med_sg = np.mean([len(r["accept_seg"]) for r in alt])
        print(f" {n:3d} |    {row[0][0]:.2f}      {row[0][1]:.2f} |"
              f"      {row[1][0]:.2f}          {row[1][1]:.2f}   |"
              f"        {row[2][0]:.2f}      {row[2][1]:.2f}"
              f"    | seg {row[3][0]:.2f}      {row[3][1]:.2f}"
              f"  ||  E6 attr2 {det:.2f}/{det_sp:.2f}/{det_sg:.2f}/"
              f"{det_bt:.2f}/{det_sb:.2f}"
              f"  |A| {med:.2f}/{med_sp:.2f}/{med_sg:.2f}")
    print("  nominal FWER bound at alpha=.05, K=8: %.3f" % (1 - 0.95 ** 8))


if __name__ == "__main__":
    main()
