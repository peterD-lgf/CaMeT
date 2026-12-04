"""Paper figures for the CaMeT manuscript (matplotlib, English labels).

fig_camet_heatmap   cell x arm heatmap of AUROC relative to ERM (Table 2a)
fig_camet_inject    mechanism-injection sweep: gain vs alpha (W1 part B)
fig_camet_regime    gain vs (B*_m - B*_r) scatter with the sign rule (W1 part A)

Outputs: figures/fig_camet_*.pdf and .png (300 dpi), unified vector style.
"""
import json

from fig_style import BLUE, RED, GREEN, apply_style, save

import numpy as np
import matplotlib.pyplot as plt

apply_style()

ARM_LABEL = ["ERM", "DiSCO", "DiSCO+CRT", "TSA", "TSA+CRT",
             r"$\psi$-only", "CRT-only", "CIGA", "GSAT", "CaMeT"]
ARM_KEY = ["erm", "disco", "discoCRT", "tsa", "tsaCRT", "psiFree",
           "crtFree", "ciga", "gsat", "fuseFree"]
SHORT = {"BACE:scaffold": "BACE", "BBBP:scaffold": "BBBP",
         "HIV:concept": "HIV-c", "HIV:covariate": "HIV-v",
         "CHEMBL:scaffold": "CHEMBL", "CHEMBLM:scaffold": "CHEMBLM",
         "DRUGOOD:scaffold": "DRUGOOD", "OGBBACE:scaffold": "OGB-BACE",
         "OGBBBBP:scaffold": "OGB-BBBP", "OGBCLINTOX:scaffold": "OGB-CLINTOX",
         "OGBHIV:scaffold": "OGB-HIV"}


def heatmap(path="results/table2_main.json",
            out="figures/fig_camet_heatmap"):
    d = json.load(open(path))
    cm = d["cell_means"]
    cells = [c for c in d["cells"] if c in cm]
    m = np.array([[cm[c][a] for a in ARM_KEY] for c in cells])
    delta = m - m[:, [0]]
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    vmax = 0.12
    im = ax.imshow(delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   aspect="auto")
    ax.set_xticks(range(len(ARM_KEY)))
    ax.set_xticklabels(ARM_LABEL, rotation=45, ha="right")
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([SHORT.get(c, c) for c in cells])
    for i in range(len(cells)):
        for j in range(len(ARM_KEY)):
            v = delta[i, j]
            ax.text(j, i, f"{v * 100:+.1f}", ha="center", va="center",
                    fontsize=6,
                    color="white" if abs(v) > 0.055 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("pp")
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, out)


def inject(path="results/w1_theory_link.json",
           out="figures/fig_camet_inject"):
    d = json.load(open(path))["part_b"]["injection"]
    fig, ax = plt.subplots(figsize=(3.35, 2.05))
    colors = {"BBBP:scaffold": RED, "BACE:scaffold": BLUE,
              "HIV:concept": GREEN}
    for rec in d:
        sw = rec["sweep"]
        a = [s["alpha"] for s in sw]
        g = [100 * s["gain"] for s in sw]
        ax.plot(a, g, marker="o", ms=2.8, lw=1.1,
                color=colors.get(rec["cell"], "gray"),
                label=SHORT.get(rec["cell"], rec["cell"]))
    ax.axhline(0, color="0.4", lw=0.6, ls="--")
    ax.set_xlabel(r"mechanism-injection $\alpha$ (marginals fixed)")
    ax.set_ylabel("gain of CaMeT over ERM (pp)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out)


def regime(path="results/p2_seeded_audit_summary.json",
           out="figures/fig_camet_regime"):
    cells = json.load(open(path))["cells"]
    x = np.array([c["Bm_net"] - c["Br_net"] for c in cells])
    y = np.array([100 * c["gain"] for c in cells])
    ok = np.array([bool(c["match"]) for c in cells])
    n, nh = len(cells), int(ok.sum())
    fig, ax = plt.subplots(figsize=(3.35, 2.0))
    ax.scatter(x[ok], y[ok], s=18, facecolor="none", edgecolor=BLUE,
               lw=1.0, label=f"rule predicts sign ({nh}/{n})")
    ax.scatter(x[~ok], y[~ok], s=18, color=RED, marker="x",
               label=f"rule misses ({n - nh}/{n})")
    ax.axhline(0, color="0.4", lw=0.6, ls="--")
    ax.set_xlabel(r"$B_m^{*} - B_r^{*}$  (marginal vs label-side movement)")
    ax.set_ylabel("relation increment $\\Delta_{\\mathrm{rel}}$ (pp)")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save(fig, out)


if __name__ == "__main__":
    heatmap()
    inject()
    regime()
    print("wrote figures/fig_camet_heatmap, _inject, _regime (.pdf/.png)")
