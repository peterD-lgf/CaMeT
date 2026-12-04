"""W1 (v13-19): link the theory to the measurements.

Corollary 2 (THEORY_CRT.md) predicts: transferring the source co-occurrence
mechanism beats relearning on target iff  B_r < B_m  (mechanism shift smaller
than marginal shift) AND the relation block carries information (info > 0).

This script
  A) estimates B_m (marginal TV shift) and B_r (class-conditional co-occurrence
     TV shift) on every cell, measures the zero-label deployment gain
     (frozen-source AUC_MR - AUC_M) and checks the Corollary-2 sign rule;
  B) injects a CONTROLLED mechanism shift into the target (mix each relation
     column toward its globally permuted version: marginal preserved exactly,
     conditional co-occurrence destroyed by alpha) and verifies the gain
     degrades monotonically in B_r(alpha), crossing zero near B_r ~ B_m.

Outputs results/w1_theory_link.json and .md.
"""

import sys
import json

sys.path.insert(0, "scripts")
import numpy as np
import run_good_gate as rg
import analyze_subgraph_rel as ar
from analyze_brics import fit_logistic

RNG = np.random.RandomState(7)
SRC_CAP = 6000
TGT_CAP = 4000
MIN_CLS = 30

CELLS = [
    ("BBBP:scaffold", "results/good/BBBP/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("BACE:scaffold", "results/good/BACE/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("HIV:concept", "results/good/GOODHIV/scaffold/processed",
     "no_shift_train", "concept_test", "fg"),
    ("HIV:covariate", "results/good/GOODHIV/scaffold/processed",
     "no_shift_train", "covariate_test", "fg"),
    ("CHEMBL:scaffold", "results/good/CHEMBL_IC50/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("CHEMBLM:scaffold", "results/good/CHEMBL_MULTI/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("DRUGOOD:scaffold", "results/good/DRUGOOD_IC50/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("OGBHIV:scaffold", "results/good/OGBHIV/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("OGBBACE:scaffold", "results/good/OGBBACE/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("OGBBBBP:scaffold", "results/good/OGBBBBP/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("OGBCLINTOX:scaffold", "results/good/OGBCLINTOX/scaffold/processed",
     "no_shift_train", "scaffold_test", "fg"),
    ("MOTIFB:covariate", "results/good/GOODMotif/basis/processed",
     "no_shift_train", "covariate_test", "ego"),
    ("MOTIFS:covariate", "results/good/GOODMotif/size/processed",
     "no_shift_train", "covariate_test", "ego"),
]


def zblock(Xs, Xt):
    mu, sd = Xs.mean(0), Xs.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xs - mu) / sd, (Xt - mu) / sd


def auc(z, y):
    return ar.auc_of(z, y)


def frozen_auc(Xs, ys, Xt, yt):
    b = fit_logistic(Xs, ys, l2=1.0)
    if b is None:
        return float("nan")
    return auc(pred_z(b, Xt), yt)


def pred_z(b, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ b


def tv(u, v):
    return 0.5 * float(np.abs(np.asarray(u) - np.asarray(v)).sum())


def bm_estimate(Ps, Pt):
    """Marginal shift: TV distance between presence histograms."""
    return tv(Ps.mean(0), Pt.mean(0))


def br_estimate(Rs, Rt, ys, yt):
    """Mechanism shift: mean-over-classes TV distance between the
    class-conditional co-occurrence rates P(pair=1 | Y=c)."""
    tvs = []
    for c in np.unique(ys):
        st, tt = ys == c, yt == c
        if st.sum() < MIN_CLS or tt.sum() < MIN_CLS:
            continue
        tvs.append(tv(Rs[st].mean(0), Rt[tt].mean(0)))
    return float(np.mean(tvs)) if tvs else float("nan")


def br_label_estimate(Xs, Xt, ys, yt):
    """Label-side mechanism shift (the theory's B_r): per-feature shift in
    P(y=1 | feature=1) between domains, averaged over features.  The
    generative co-occurrence grammar P(pair|Y) is DISTRIBUTION-level (see
    v13-13 SCM split), so the mechanism shift must be read on the label
    side."""
    tvs = []
    for j in range(Xs.shape[1]):
        a = ys[Xs[:, j] > 0]
        b = yt[Xt[:, j] > 0]
        if len(a) >= MIN_CLS and len(b) >= MIN_CLS:
            tvs.append(abs(a.mean() - b.mean()))
    return float(np.mean(tvs)) if tvs else float("nan")


def br_label_floor(Xs, ys, nb=20, seed=3):
    rng = np.random.RandomState(seed)
    n = len(ys)
    vals = []
    for _ in range(nb):
        idx = rng.permutation(n)
        h1, h2 = idx[:n // 2], idx[n // 2:]
        tvs = []
        for j in range(Xs.shape[1]):
            a = ys[h1][Xs[h1][:, j] > 0]
            b = ys[h2][Xs[h2][:, j] > 0]
            if len(a) >= MIN_CLS and len(b) >= MIN_CLS:
                tvs.append(abs(a.mean() - b.mean()))
        if tvs:
            vals.append(float(np.mean(tvs)))
    return float(np.mean(vals)) if vals else 0.0


def noise_floors(Ps, Rs, ys, nb=20, seed=3):
    """Split-half sampling-noise floors for both estimators (v13-9 lesson:
    a raw TV between domains conflates shift with estimation noise).  Both
    floors use the SAME functional (marginal TV / class-conditional pair TV)
    on two random halves of the SOURCE, then averaged."""
    rng = np.random.RandomState(seed)
    fm, fr = [], []
    n = len(ys)
    for _ in range(nb):
        idx = rng.permutation(n)
        h1, h2 = idx[:n // 2], idx[n // 2:]
        fm.append(tv(Ps[h1].mean(0), Ps[h2].mean(0)))
        tvs = []
        for c in np.unique(ys):
            a1 = h1[ys[h1] == c]
            a2 = h2[ys[h2] == c]
            if len(a1) < MIN_CLS or len(a2) < MIN_CLS:
                continue
            tvs.append(tv(Rs[a1].mean(0), Rs[a2].mean(0)))
        if tvs:
            fr.append(float(np.mean(tvs)))
    return float(np.mean(fm)), float(np.mean(fr)) if fr else 0.0


def load(cell):
    root, tr_f, te_f, vocab = cell[1], cell[2], cell[3], cell[4]
    src = rg.load_split(root, tr_f, SRC_CAP, 0, "cls")
    tgt = rg.load_split(root, te_f, TGT_CAP, 0, "cls")
    Ps, Pt, names = ar.build_presence(vocab, src, tgt)
    ys = np.array([int(g["label"]) > 0 for g in src]).astype(int)
    yt = np.array([int(g["label"]) > 0 for g in tgt]).astype(int)
    pairs = ar.select_pairs(Ps, Pt)
    Rs, Rt = ar.rel_feats(Ps, pairs), ar.rel_feats(Pt, pairs)
    return Ps, Pt, Rs, Rt, ys, yt, names, pairs


def part_a():
    out = []
    print("=== Part A: B_r / B_m estimators + Corollary 2 sign rule ===")
    print(f"{'cell':22s} {'B_m':>6s} {'B_r':>6s} {'info':>6s} "
          f"{'aucM':>6s} {'aucMR':>6s} {'gain':>7s}  pred_ok")
    for cell in CELLS:
        name = cell[0]
        Ps, Pt, Rs, Rt, ys, yt, names, pairs = load(cell)
        if len(pairs) < ar.KPAIR // 2:
            print(f"{name:22s} SKIP (pairs={len(pairs)})")
            continue
        Ms, Mr = np.hstack([Ps]), np.hstack([Rs])
        Xs = np.hstack([Ms, Rs])
        Xt = np.hstack([Pt, Rt])
        Ms_z, Mt_z = zblock(Ms, Pt)
        Xs_z, Xt_z = zblock(Xs, Xt)
        auc_m = frozen_auc(Ms_z, ys, Mt_z, yt)
        auc_mr = frozen_auc(Xs_z, ys, Xt_z, yt)
        gain = auc_mr - auc_m
        info = ar.cv_auc(Xs, ys, np.random.RandomState(1)) - \
            ar.cv_auc(Ms, ys, np.random.RandomState(1))
        B_m = bm_estimate(Ps, Pt)
        B_r_gen = br_estimate(Rs, Rt, ys, yt)
        Xs_all = np.hstack([Ps, Rs])
        Xt_all = np.hstack([Pt, Rt])
        B_r = br_label_estimate(Xs_all, Xt_all, ys, yt)
        floor_m, floor_r = noise_floors(Ps, Rs, ys)
        floor_r_lab = br_label_floor(Xs_all, ys)
        Bm_n = max(0.0, B_m - floor_m)
        Br_n = max(0.0, B_r - floor_r_lab)
        pred_ok = ((Br_n < Bm_n) and (info > 0)) == (gain > 0)
        out.append(dict(cell=name, B_m=B_m, B_r_lab=B_r, B_r_gen=B_r_gen,
                        floor_m=floor_m, floor_r_lab=floor_r_lab,
                        Bm_net=Bm_n, Br_net=Br_n,
                        info=info, auc_m=auc_m, auc_mr=auc_mr, gain=gain,
                        pred_rule_ok=bool(pred_ok)))
        print(f"{name:22s} B_m={B_m:.3f} B_r_lab={B_r:.3f} "
              f"(net {Bm_n:.3f}/{Br_n:.3f})  info={info:+.3f} "
              f"{auc_m:.4f} {auc_mr:.4f} gain={gain:+.4f}  {pred_ok}")
    # correlation between gain and (B_m - B_r), noise-corrected
    g = np.array([o["gain"] for o in out])
    d = np.array([o["Bm_net"] - o["Br_net"] for o in out])
    ok = np.isfinite(g) & np.isfinite(d)
    rho = float(np.corrcoef(g[ok], d[ok])[0, 1])
    sign_ok = sum(o["pred_rule_ok"] for o in out)
    print(f"\nSpearman-ish Pearson corr(gain, B_m-B_r) = {rho:.3f} "
          f"(n={ok.sum()}); sign rule hits {sign_ok}/{len(out)}")
    return out, rho, sign_ok


def part_b():
    out = []
    print("\n=== Part B: mechanism-shift injection sweep ===")
    sweep_cells = [c for c in CELLS if c[0] in
                   ("BBBP:scaffold", "BACE:scaffold", "HIV:concept")]
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    for cell in sweep_cells:
        name = cell[0]
        Ps, Pt, Rs, Rt, ys, yt, names, pairs = load(cell)
        if not len(pairs):
            print(f"{name}: no pairs, skip")
            continue
        Ms_z, Mt_z = zblock(Ps, Pt)
        auc_m = frozen_auc(Ms_z, ys, Mt_z, yt)
        Xs = np.hstack([Ps, Rs])
        mu, sd = Xs.mean(0), np.where(Xs.std(0) < 1e-8, 1.0, Xs.std(0))
        b_src = fit_logistic((Xs - mu) / sd, ys, l2=1.0)
        B_m = bm_estimate(Ps, Pt)
        rows = []
        print(f"\n-- {name} (B_m={B_m:.3f}) --")
        print(f"{'alpha':>5s} {'B_r':>6s} {'Br_net':>7s} {'aucMR':>7s} {'gain':>7s}")
        floor_r0 = noise_floors(Ps, Rs, ys)[1]
        rng = np.random.RandomState(11)
        for a in alphas:
            Rt_inj = Rt.copy()
            if a > 0:
                for k in range(Rt.shape[1]):
                    sh = Rt[rng.permutation(len(Rt)), k]
                    Rt_inj[:, k] = (1 - a) * Rt[:, k] + a * sh
            B_r = br_estimate(Rs, Rt_inj, ys, yt)
            Br_n = max(0.0, B_r - floor_r0)
            Xt_in = np.hstack([Pt, Rt_inj])
            auc_mr = auc(pred_z(b_src, (Xt_in - mu) / sd), yt)
            gain = auc_mr - auc_m
            rows.append(dict(alpha=a, B_r=B_r, Br_net=Br_n, auc_mr=auc_mr,
                             gain=gain))
            print(f"{a:5.1f} {B_r:6.3f} {Br_n:7.3f} {auc_mr:7.4f} {gain:+7.4f}")
        out.append(dict(cell=name, B_m=B_m, auc_m=auc_m, sweep=rows))
    return out


def main():
    a_out, rho, sign_ok = part_a()
    b_out = part_b()
    json.dump(dict(part_a=dict(cells=a_out, corr_gain_BmBr=rho,
                               sign_rule=f"{sign_ok}/{len(a_out)}"),
                   part_b=dict(injection=b_out)),
              open("results/w1_theory_link.json", "w"), indent=1)
    md = ["# W1: B_r/B_m 估计量与推论 2 定量验证（v13-19）", "",
          "B_r 采用**标签侧机制偏移** P(y=1|feature=1) 的域间差（SCM 分层：",
          "共现语法属分布层，机制=标签映射）；估计含 split-half 噪声底校正。",
          "推论 2 符号规则：B*_r < B*_m 且 info > 0 预测 gain > 0。", "",
          "## Part A：真实格估计", "",
          "| cell | B_m | B_r(标签侧) | B_r(语法侧) | B*_m | B*_r | info | gain | 符号规则 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for o in a_out:
        md.append(f"| {o['cell']} | {o['B_m']:.3f} | {o['B_r_lab']:.3f} | "
                  f"{o['B_r_gen']:.3f} | {o['Bm_net']:.3f} | "
                  f"{o['Br_net']:.3f} | {o['info']:+.3f} | "
                  f"{o['gain']:+.4f} | "
                  f"{'✓' if o['pred_rule_ok'] else '✗'} |")
    md += ["", f"corr(gain, B*_m−B*_r) = {rho:.3f}；符号规则命中 {sign_ok}/{len(a_out)}。",
           "", "## Part B：机制偏移注入扫描（关系列向全局置换版混合 α）", ""]
    for o in b_out:
        md.append(f"### {o['cell']}（B_m={o['B_m']:.3f}）")
        md.append("| alpha | B_r | B*_r | gain |")
        md.append("|---|---|---|---|")
        for r in o["sweep"]:
            md.append(f"| {r['alpha']:.1f} | {r['B_r']:.3f} | "
                      f"{r['Br_net']:.3f} | {r['gain']:+.4f} |")
        md.append("")
    open("results/w1_theory_link.md", "w").write("\n".join(md))
    print("\nsaved results/w1_theory_link.json/.md")


if __name__ == "__main__":
    main()
