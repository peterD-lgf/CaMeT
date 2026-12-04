# -*- coding: utf-8 -*-
"""P2: label-free proxy for B*_r (the one criterion component that needs
target labels).

Idea: replace the target true labels in the conditional estimate
P_t(y=1 | S_j=1) by the MARGINAL readout's predicted probabilities
p_M(x) (fit on source presence features only -- no target labels), in a
soft variant E_t[p_M | S_j=1] and a hard variant P_t(p_M >= 0.5 | S_j=1).
The same split-half floor correction as Section 4.4 is applied with the
pseudo-scores on the source, and the result is clipped at zero.

Evaluation on the thirteen audit cells (w1_theory_link part_a values as
ground truth):
  * Spearman / Pearson correlation between proxy and true B*_r;
  * sign-rule replay: (B*_m - proxy > 0) and (I_rel > 0) vs measured
    sign of Delta_rel, compared with the true-B*_r rule's hits;
  * per-cell table saved to results/p2_bstar_proxy.{json,md}.
"""
import json
import sys

sys.path.insert(0, "scripts")
import numpy as np
import run_w1_theory_link as w1
from analyze_brics import fit_logistic

MIN_CLS = 30
CELLS_SKIP = {}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def cond_means(X, score):
    """Per-column conditional means of `score` given column active."""
    out = []
    for j in range(X.shape[1]):
        m = X[:, j] > 0
        if m.sum() >= MIN_CLS:
            out.append((j, float(score[m].mean())))
    return out


def br_proxy(Xs, Xt, ys, p_t):
    """Mean over jointly valid columns of |P_s(y=1|S_j) - E_t[p|S_j]|."""
    cs = {j: v for j, v in cond_means(Xs, ys)}
    ct = {j: v for j, v in cond_means(Xs, np.zeros(len(ys)))}  # placeholder
    ct = {j: v for j, v in cond_means(Xt, p_t)}
    diffs = [abs(cs[j] - ct[j]) for j in cs if j in ct]
    return float(np.mean(diffs)) if diffs else float("nan")


def proxy_floor(Xs, p_s, nb=20, seed=3):
    """Split-half floor of the proxy functional on source pseudo-scores."""
    rng = np.random.RandomState(seed)
    n = len(p_s)
    vals = []
    for _ in range(nb):
        idx = rng.permutation(n)
        h1, h2 = idx[:n // 2], idx[n // 2:]
        c1 = {j: v for j, v in cond_means(Xs[h1], p_s[h1])}
        c2 = {j: v for j, v in cond_means(Xs[h2], p_s[h2])}
        diffs = [abs(c1[j] - c2[j]) for j in c1 if j in c2]
        if diffs:
            vals.append(float(np.mean(diffs)))
    return float(np.mean(vals)) if vals else 0.0


def spearman(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def strata_proxy(Xs, ys, strata, min_per=30):
    """Source-side vulnerability proxy: mean over columns of the spread of
    P(y=1|S_j=1) across source pseudo-environments (strata).  A conditional
    that is already non-stationary inside the source is the one expected to
    drift on the target.  Uses source labels only, no target anything."""
    K = int(strata.max()) + 1
    vals = []
    for j in range(Xs.shape[1]):
        m = Xs[:, j] > 0
        rates = [ys[m & (strata == k)].mean() for k in range(K)
                 if (m & (strata == k)).sum() >= min_per]
        if len(rates) >= 2:
            vals.append(float(np.max(rates) - np.min(rates)))
    return float(np.mean(vals)) if vals else float("nan")


def strata_floor(Xs, ys, strata, nb=20, seed=3, min_per=30):
    """Floor: same spread under permuted stratum labels."""
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(nb):
        perm = strata[rng.permutation(len(strata))]
        v = strata_proxy(Xs, ys, perm, min_per)
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


def main():
    truth = {c["cell"]: c
             for c in json.load(open("results/w1_theory_link.json"))
             ["part_a"]["cells"]}
    rows = []
    for cell in w1.CELLS:
        name = cell[0]
        if name not in truth:
            continue
        Ps, Pt, Rs, Rt, ys, yt, names, pairs = w1.load(cell)
        Xs_all = np.hstack([Ps, Rs])
        Xt_all = np.hstack([Pt, Rt])
        # marginal readout (M arm): logistic on z-scored presence features
        Ms_z, Mt_z = w1.zblock(Ps, Pt)
        b = fit_logistic(Ms_z, ys, l2=1.0)
        p_t = sigmoid(w1.pred_z(b, Mt_z))
        p_s = sigmoid(w1.pred_z(b, Ms_z))
        hard_t = (p_t >= 0.5).astype(float)
        hard_s = (p_s >= 0.5).astype(float)

        raw_soft = br_proxy(Xs_all, Xt_all, ys, p_t)
        raw_hard = br_proxy(Xs_all, Xt_all, ys, hard_t)
        fl_soft = proxy_floor(Xs_all, p_s)
        fl_hard = proxy_floor(Xs_all, hard_s)
        # source-side strata-instability proxy (needs source labels only)
        from run_sota_crt import kmeans_centers, assign_strata
        import run_good_gate as rg
        root, tr_f, te_f, vocab = cell[1], cell[2], cell[3], cell[4]
        src = rg.load_split(root, tr_f, w1.SRC_CAP, 0, "cls")
        stats = np.stack([g["stats"] for g in src])
        centers = kmeans_centers(stats, seed=0)
        src = assign_strata(src, centers)
        strata = np.array([int(np.argmax(g["q"])) for g in src])
        raw_st = strata_proxy(Xs_all, ys, strata)
        fl_st = strata_floor(Xs_all, ys, strata)
        t = truth[name]
        rows.append(dict(
            cell=name,
            Br_true=t["Br_net"], Bm_net=t["Bm_net"], info=t["info"],
            gain=t["gain"],
            raw_soft=raw_soft, floor_soft=fl_soft,
            Br_soft=max(0.0, raw_soft - fl_soft),
            raw_hard=raw_hard, floor_hard=fl_hard,
            Br_hard=max(0.0, raw_hard - fl_hard),
            raw_strata=raw_st, floor_strata=fl_st,
            Br_strata=max(0.0, raw_st - fl_st),
            rule_true=bool((t["Br_net"] < t["Bm_net"]) and t["info"] > 0),
            rule_soft=bool((max(0.0, raw_soft - fl_soft) < t["Bm_net"])
                           and t["info"] > 0),
            rule_hard=bool((max(0.0, raw_hard - fl_hard) < t["Bm_net"])
                           and t["info"] > 0),
            rule_strata=bool((max(0.0, raw_st - fl_st) < t["Bm_net"])
                             and t["info"] > 0),
            measured=bool(t["gain"] > 0),
        ))
        print(f"{name:22s} B*r {t['Br_net']:.3f}  soft {rows[-1]['Br_soft']:.3f} "
              f" hard {rows[-1]['Br_hard']:.3f} "
              f" strata {rows[-1]['Br_strata']:.3f} "
              f"(raw {raw_soft:.3f}/{raw_hard:.3f}/{raw_st:.3f})",
              flush=True)

    bt = np.array([r["Br_true"] for r in rows])
    bs = np.array([r["Br_soft"] for r in rows])
    bh = np.array([r["Br_hard"] for r in rows])
    bst = np.array([r["Br_strata"] for r in rows])
    ok = np.isfinite(bt) & np.isfinite(bs)
    oks = ok & np.isfinite(bst)
    summ = dict(
        n=len(rows),
        spearman_soft=spearman(bt[ok], bs[ok]),
        pearson_soft=float(np.corrcoef(bt[ok], bs[ok])[0, 1]),
        spearman_hard=spearman(bt[ok], bh[ok]),
        pearson_hard=float(np.corrcoef(bt[ok], bh[ok])[0, 1]),
        spearman_strata=spearman(bt[oks], bst[oks]),
        pearson_strata=float(np.corrcoef(bt[oks], bst[oks])[0, 1]),
        hits_true=sum(r["rule_true"] == r["measured"] for r in rows),
        hits_soft=sum(r["rule_soft"] == r["measured"] for r in rows),
        hits_hard=sum(r["rule_hard"] == r["measured"] for r in rows),
        hits_strata=sum(r["rule_strata"] == r["measured"] for r in rows),
    )
    print("\nsummary:", json.dumps(summ, indent=1))

    lines = ["# P2: label-free proxy for B*_r (13 audit cells)", "",
             "Proxy: target conditional P_t(y=1|S_j=1) replaced by the source-fit",
             "marginal readout's predicted probability E_t[p_M|S_j=1] (soft) or",
             "P_t(p_M>=0.5|S_j=1) (hard), with the same split-half floor on",
             "source pseudo-scores, clipped at zero. No target labels used.", "",
             "| cell | B*_r (true) | proxy soft | proxy hard | proxy strata | B*_m | rule true | rule soft | rule hard | rule strata | measured |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rt = "transfer" if r["rule_true"] else "reject"
        rs = "transfer" if r["rule_soft"] else "reject"
        rh = "transfer" if r["rule_hard"] else "reject"
        rst = "transfer" if r["rule_strata"] else "reject"
        me = "+" if r["measured"] else "−"
        lines.append(
            f"| {r['cell']} | {r['Br_true']:.3f} | {r['Br_soft']:.3f} | "
            f"{r['Br_hard']:.3f} | {r['Br_strata']:.3f} | {r['Bm_net']:.3f} | "
            f"{rt} | {rs} | {rh} | {rst} | {me} |")
    lines += ["", f"Spearman(soft, true) = {summ['spearman_soft']:.3f}, "
              f"Pearson = {summ['pearson_soft']:.3f}",
              f"Spearman(hard, true) = {summ['spearman_hard']:.3f}, "
              f"Pearson = {summ['pearson_hard']:.3f}",
              f"Spearman(strata, true) = {summ['spearman_strata']:.3f}, "
              f"Pearson = {summ['pearson_strata']:.3f}",
              f"Sign-rule hits: true-B*_r {summ['hits_true']}/{summ['n']}, "
              f"soft proxy {summ['hits_soft']}/{summ['n']}, "
              f"hard proxy {summ['hits_hard']}/{summ['n']}, "
              f"strata proxy {summ['hits_strata']}/{summ['n']}"]
    open("results/p2_bstar_proxy.md", "w").write("\n".join(lines))
    json.dump(dict(summary=summ, rows=rows),
              open("results/p2_bstar_proxy.json", "w"), indent=1)
    print("\n".join(lines[-4:]))


if __name__ == "__main__":
    main()
