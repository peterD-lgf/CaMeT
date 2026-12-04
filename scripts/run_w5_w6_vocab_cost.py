"""W5 + W6 (v13-19): vocabulary robustness and cost table.

W5: frozen zero-label gain (AUC_MR - AUC_M, source-fit) across THREE
vocabulary families on every cell -- fg (predefined SMARTS), brics
(data-driven: frequent BRICS fragments mined from data, no predefined
patterns), ego (domain-general structural).  The claim "relation
information is there" must not depend on a hand-picked vocabulary.

W6: measured time/space cost of each CaMeT component vs dataset size
(build_presence, select_pairs, feature build, source fit, readout).

Outputs results/w5_w6_vocab_cost.json and .md.
"""

import sys
import time
import json

sys.path.insert(0, "scripts")
import numpy as np
import run_good_gate as rg
import analyze_subgraph_rel as ar
from analyze_brics import fit_logistic

SRC_CAP = 4000
TGT_CAP = 3000

CELLS = [
    ("BBBP:scaffold", "results/good/BBBP/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("BACE:scaffold", "results/good/BACE/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("HIV:concept", "results/good/GOODHIV/scaffold/processed",
     "no_shift_train", "concept_test"),
    ("HIV:covariate", "results/good/GOODHIV/scaffold/processed",
     "no_shift_train", "covariate_test"),
    ("CHEMBL:scaffold", "results/good/CHEMBL_IC50/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("CHEMBLM:scaffold", "results/good/CHEMBL_MULTI/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("DRUGOOD:scaffold", "results/good/DRUGOOD_IC50/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("OGBHIV:scaffold", "results/good/OGBHIV/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("OGBBACE:scaffold", "results/good/OGBBACE/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("OGBBBBP:scaffold", "results/good/OGBBBBP/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("OGBCLINTOX:scaffold", "results/good/OGBCLINTOX/scaffold/processed",
     "no_shift_train", "scaffold_test"),
    ("MOTIFB:covariate", "results/good/GOODMotif/basis/processed",
     "no_shift_train", "covariate_test"),
    ("MOTIFS:covariate", "results/good/GOODMotif/size/processed",
     "no_shift_train", "covariate_test"),
]
VOCS = ["fg", "brics", "ego"]


def zblock(Xs, Xt):
    mu, sd = Xs.mean(0), Xs.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xs - mu) / sd, (Xt - mu) / sd


def frozen_auc(Xs, ys, Xt, yt):
    b = fit_logistic(Xs, ys, l2=1.0)
    if b is None:
        return float("nan")
    z = np.hstack([np.ones((len(Xt), 1)), Xt]) @ b
    return ar.auc_of(z, yt)


def run_cell(cell, vocab):
    root, tr_f, te_f = cell[1], cell[2], cell[3]
    src = rg.load_split(root, tr_f, SRC_CAP, 0, "cls")
    tgt = rg.load_split(root, te_f, TGT_CAP, 0, "cls")
    t0 = time.time()
    Ps, Pt, names = ar.build_presence(vocab, src, tgt)
    t_bp = time.time() - t0
    t0 = time.time()
    pairs = ar.select_pairs(Ps, Pt)
    t_sp = time.time() - t0
    t0 = time.time()
    Rs, Rt = ar.rel_feats(Ps, pairs), ar.rel_feats(Pt, pairs)
    t_rf = time.time() - t0
    ys = np.array([int(g["label"]) > 0 for g in src]).astype(int)
    yt = np.array([int(g["label"]) > 0 for g in tgt]).astype(int)
    Xs = np.hstack([Ps, Rs])
    Xt = np.hstack([Pt, Rt])
    Ms_z, Mt_z = zblock(Ps, Pt)
    Xs_z, Xt_z = zblock(Xs, Xt)
    t0 = time.time()
    auc_m = frozen_auc(Ms_z, ys, Mt_z, yt)
    auc_mr = frozen_auc(Xs_z, ys, Xt_z, yt)
    t_fit = time.time() - t0
    return dict(auc_m=auc_m, auc_mr=auc_mr, gain=auc_mr - auc_m,
                V=int(Ps.shape[1]), pairs=len(pairs), n_src=len(src),
                n_tgt=len(tgt), sec_build=round(t_bp, 2),
                sec_pairs=round(t_sp, 2), sec_rel=round(t_rf, 3),
                sec_fit=round(t_fit, 2))


def main():
    rows = []
    cost = []
    print("=== W5: frozen gain across vocabularies ===")
    print(f"{'cell':22s} {'fg':>8s} {'brics':>8s} {'ego':>8s}")
    for cell in CELLS:
        name = cell[0]
        gains, info = {}, {}
        for vocab in VOCS:
            try:
                r = run_cell(cell, vocab)
            except Exception as e:
                print(f"{name} {vocab}: ERR {e}")
                r = dict(gain=float("nan"))
            gains[vocab] = r["gain"]
            r["vocab"] = vocab
            r["cell"] = name
            rows.append(r)
            if vocab == VOCS[0]:
                cost.append({k: r[k] for k in
                             ("cell", "V", "pairs", "n_src", "n_tgt",
                              "sec_build", "sec_pairs", "sec_rel",
                              "sec_fit")})
        f = gains.get("fg", np.nan)
        b = gains.get("brics", np.nan)
        e = gains.get("ego", np.nan)
        print(f"{name:22s} {f:+.4f}  {b:+.4f}  {e:+.4f}")
    json.dump(dict(w5=rows, w6=cost), open("results/w5_w6_vocab_cost.json",
                                           "w"), indent=1)

    md = ["# W5/W6: 词表稳健性 + 复杂度表（v13-19）", "",
          "## W5：冻结零标签增益（AUC_MR − AUC_M，源拟合目标评估）跨词表", "",
          "| cell | fg(预定义 SMARTS) | brics(数据驱动) | ego(结构) |",
          "|---|---|---|---|"]
    for cell in CELLS:
        name = cell[0]
        g = {r["vocab"]: r["gain"] for r in rows if r["cell"] == name}
        md.append(f"| {name} | {g.get('fg', float('nan')):+.4f} | "
                  f"{g.get('brics', float('nan')):+.4f} | "
                  f"{g.get('ego', float('nan')):+.4f} |")
    md += ["", "## W6：CaMeT 组件实测成本（fg 词表，CPU 单线程）", "",
           "| cell | V | pairs | n_src | n_tgt | build(s) | pairs(s) | "
           "rel(s) | fit(s) |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cost:
        md.append(f"| {c['cell']} | {c['V']} | {c['pairs']} | {c['n_src']} | "
                  f"{c['n_tgt']} | {c['sec_build']} | {c['sec_pairs']} | "
                  f"{c['sec_rel']} | {c['sec_fit']} |")
    open("results/w5_w6_vocab_cost.md", "w").write("\n".join(md))
    print("\nsaved results/w5_w6_vocab_cost.json/.md")


if __name__ == "__main__":
    main()
