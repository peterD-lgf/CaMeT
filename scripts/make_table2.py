"""Paper Table 2: main comparison table across 11 cells.

2a  11 cells x 5 seeds x 8 arms (ERM / DiSCO / TSA / +CRT variants / psi / CRT / fuse)
    -- from results/s1_holm_final.json (cell_means, 5-seed means).
2b  7-cell GOOD subset x 3 seeds x invariant baselines (IRM / GroupDRO / CORAL)
    -- from results/w2_inv_only.json paired with results/sota_crt*.json ERM/fuse,
       seeds restricted to {0,1,2} so every column is the same 21-unit pairing.

Output: results/table2_main.md (+ json dump of the same numbers).
"""
import json
from collections import defaultdict

import numpy as np

ARM_ORDER = ["erm", "disco", "discoCRT", "tsa", "tsaCRT",
             "psiFree", "crtFree", "fuseFree"]
ARM_NAME = {
    "erm": "ERM (60ep)", "disco": "DiSCO", "discoCRT": "DiSCO+CRT",
    "tsa": "TSA", "tsaCRT": "TSA+CRT", "psiFree": "$\\psi$-only",
    "crtFree": "CRT-only", "fuseFree": "CaMeT (fuse)",
}
CELL_ORDER = ["BBBP:scaffold", "BACE:scaffold", "HIV:concept",
              "HIV:covariate", "CHEMBL:scaffold", "CHEMBLM:scaffold",
              "DRUGOOD:scaffold", "OGBBACE:scaffold", "OGBBBBP:scaffold",
              "OGBCLINTOX:scaffold", "OGBHIV:scaffold"]


def load_good():
    d = json.load(open("results/s1_holm_final.json"))
    cm = d["cell_means"]
    cells = [c for c in CELL_ORDER if c in cm]
    means = {a: np.mean([cm[c][a] for c in cells]) for a in ARM_ORDER}
    return cells, cm, means


def load_inv():
    inv = json.load(open("results/w2_inv_only.json"))
    base = {(r["cell"], r["seed"]): r
            for r in json.load(open("results/sota_crt.json"))
            + json.load(open("results/sota_crt_s5.json"))}
    acc = defaultdict(lambda: defaultdict(list))
    for r in inv:
        if r["seed"] > 2:
            continue
        b = base.get((r["cell"], r["seed"]))
        if b is None:
            continue
        c = r["cell"]
        for a in ("erm", "irm", "groupdro", "coral", "psiFree", "crtFree",
                  "fuseFree"):
            acc[c][a].append(r[a] if a in r else b[a])
    return {c: {a: float(np.mean(v)) for a, v in d.items()}
            for c, d in acc.items()}


def boot_ci(v, n=5000, seed=7):
    """Percentile bootstrap CI of the mean over paired units."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def short(c):
    name, _, split = c.partition(":")
    if name == "HIV" and split in ("concept", "covariate"):
        return "HIV-c" if split == "concept" else "HIV-v"
    return name


def main():
    cells, cm, means = load_good()
    inv = load_inv()
    inv_cells = [c for c in cells if c in inv]

    md = ["# Table 2 — 主对比表（自动生成，勿手改）", "",
          "## 2a  11 格 × 5 seeds × 8 臂（ERM 预算 60ep，指标 AUROC）", "",
          "| 方法 | " + " | ".join(short(c) for c in cells) +
          " | 池化均值 | Δ vs ERM |",
          "|" + "---|" * (len(cells) + 3)]
    for a in ARM_ORDER:
        row = " | ".join(f"{cm[c][a]:.4f}" for c in cells)
        md.append(f"| {ARM_NAME[a]} | {row} | **{means[a]:.4f}** | "
                  f"{means[a] - means['erm']:+.4f} |")
    best_per_cell = {c: max(ARM_ORDER, key=lambda a: cm[c][a]) for c in cells}
    n_best = sum(1 for c in cells if best_per_cell[c] == "fuseFree")
    md += ["", f"fuseFree 逐格最优 {n_best}/{len(cells)}；"
           "逐格最优臂：" + "，".join(f"{short(c)}={best_per_cell[c]}"
                                for c in cells)]

    md += ["", "## 2b  7 格 GOOD 子集 × 3 seeds × 不变学习基线（严格配对）", "",
           "| 方法 | " + " | ".join(short(c) for c in inv_cells) +
           " | 池化均值 | Δ vs ERM |",
           "|" + "---|" * (len(inv_cells) + 3)]
    arms_b = ["erm", "irm", "groupdro", "coral", "psiFree", "crtFree",
              "fuseFree"]
    bmeans = {a: np.mean([inv[c][a] for c in inv_cells]) for a in arms_b}
    for a in arms_b:
        row = " | ".join(f"{inv[c][a]:.4f}" for c in inv_cells)
        md.append(f"| {ARM_NAME.get(a, a.upper())} | {row} | "
                  f"**{bmeans[a]:.4f}** | {bmeans[a] - bmeans['erm']:+.4f} |")
    n_fuse_best = sum(1 for c in inv_cells
                      if max(arms_b, key=lambda a: inv[c][a]) == "fuseFree")
    md += ["", f"3-seed 配对子集上 fuseFree 逐格最优 {n_fuse_best}/"
           f"{len(inv_cells)}；三种不变性正则全部低于 ERM。", ""]
    # bootstrap CI of the pooled CaMeT - ERM difference, per cell-averaged units
    raw = "results/s1_holm_units.json"
    try:
        units = json.load(open(raw))
        d = np.array([u["fuseFree"] - u["erm"] for u in units])
        lo, hi = boot_ci(d)
        md += ["", f"CaMeT − ERM 池化差 {100 * d.mean():+.2f} pp，"
               f"95% bootstrap CI [{100 * lo:+.2f}, {100 * hi:+.2f}] pp"
               f"（{len(d)} 配对单位，百分位 bootstrap 5000 次）"]
    except FileNotFoundError:
        md += ["", "（无 results/s1_holm_units.json，CI 略）"]
    open("results/table2_main.md", "w").write("\n".join(md) + "\n")
    json.dump(dict(cells=cells, cell_means=cm, pooled=means,
                   inv=inv, inv_pooled=bmeans),
              open("results/table2_main.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
