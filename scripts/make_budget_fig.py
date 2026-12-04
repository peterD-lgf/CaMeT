"""Budget-law figure for Section 6.1.

Panel (a): pooled AUROC of the four arms at 60, 120 and 240 epochs; the CRT
arm reads no encoder, so its line is flat by construction.
Panel (b): per-cell gain of the fused arm over the ERM of the same schedule,
grouped by which side of the shift moved; thin lines are cells, thick lines
are group means.

Data: results/a5_budget_decomp.json (pooled) and results/a3_regime_map.json
(per cell).
"""
import json

from fig_style import BLUE, GREEN, RED, GRAY, apply_style, save

import numpy as np
import matplotlib.pyplot as plt

apply_style()

BUDGETS = [60, 120, 240]
LABEL_SIDE = ["DRUGOOD:scaffold", "HIV:concept", "HIV:covariate"]
MARGINAL_SIDE = ["BACE:scaffold", "BBBP:scaffold", "CHEMBL:scaffold",
                 "CHEMBLM:scaffold"]
SHORT = {"BACE:scaffold": "BACE", "BBBP:scaffold": "BBBP",
         "HIV:concept": "HIV-c", "HIV:covariate": "HIV-v",
         "CHEMBL:scaffold": "CHEMBL", "CHEMBLM:scaffold": "CHEMBLM",
         "DRUGOOD:scaffold": "DRUGOOD"}


def main(path_pool="results/a5_budget_decomp.json",
         path_cells="results/a3_regime_map.json",
         out="figures/fig_camet_budget"):
    pool = json.load(open(path_pool))
    cells = {r["cell"]: r for r in json.load(open(path_cells))["table"]}

    erm = [pool[str(b)]["erm"] for b in BUDGETS]
    psi = [pool[str(b)]["psi_abs"] for b in BUDGETS]
    crt = [pool[str(b)]["crt_abs"] for b in BUDGETS]
    fuse = [pool[str(b)]["erm"] + pool[str(b)]["g_fuse"]
            for b in BUDGETS]

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3),
                             gridspec_kw={"width_ratios": [1.0, 1.15, 1.0]})
    ax = axes[0]
    ax.plot(BUDGETS, erm, marker="o", color=GRAY, label="ERM")
    ax.plot(BUDGETS, psi, marker="s", color=BLUE, label=r"$\psi$Free")
    ax.plot(BUDGETS, crt, marker="^", color=RED, label="CRT")
    ax.plot(BUDGETS, fuse, marker="D", color=GREEN, label="CaMeT")
    ax.set_xticks(BUDGETS)
    ax.set_xlabel("source training budget (epochs)")
    ax.set_ylabel("pooled AUROC")
    ax.set_ylim(69.0, 78.5)
    ax.legend(frameon=False, loc="lower right", ncol=2,
              handlelength=1.4, columnspacing=0.9)
    ax.set_title("(a) absolute level", fontsize=8)

    ax = axes[1]
    tags = []
    for group, colour in ((MARGINAL_SIDE, BLUE), (LABEL_SIDE, RED)):
        for c in group:
            r = cells[c]
            ys = [r["gain_ep%d" % b] for b in BUDGETS]
            ax.plot(BUDGETS, ys, color=colour, lw=0.6, alpha=0.45,
                    marker="o", ms=2)
            tags.append([ys[-1], SHORT[c], colour])

    # tag only the two extremes: the highest and the lowest cell at 240 epochs
    tags.sort(key=lambda t: t[0])
    for y0, name, colour in (tags[-1], tags[0]):
        ax.annotate(name, (240, y0), xytext=(5, 0), textcoords="offset points",
                    fontsize=5.9, color=colour, va="center",
                    annotation_clip=False)

    for group, colour, name in ((MARGINAL_SIDE, BLUE, "marginal side"),
                                (LABEL_SIDE, RED, "label side")):
        m = [np.mean([cells[c]["gain_ep%d" % b] for c in group])
             for b in BUDGETS]
        ax.plot(BUDGETS, m, color=colour, lw=1.8, marker="o", ms=4,
                label=name + " (mean)")
    ax.axhline(0, color="0.4", lw=0.6, ls="--")
    ax.set_xticks(BUDGETS)
    ax.set_xlim(50, 250)
    ax.set_xlabel("source training budget (epochs)")
    ax.set_ylabel("gain over schedule-matched ERM (pp)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.4,
              handlelength=1.4, borderaxespad=0.3)
    ax.set_title("(b) gain over the ERM of the same schedule", fontsize=8)

    # ---- panel (c): wall-clock cost vs pooled AUROC (log axis) ----
    # cost model of Section 5.4: the encoder costs about 30 min per 60
    # epochs; the readout adds 5.4 CPU-seconds; CRT needs no encoder.
    ENC_MIN_PER_60 = 30.0
    READOUT_S = 5.4
    x_erm = [ENC_MIN_PER_60 * b / 60.0 * 60.0 for b in BUDGETS]
    x_fuse = [x + READOUT_S for x in x_erm]
    ax = axes[2]
    ax.loglog(x_erm, erm, marker="o", color=GRAY, label="ERM", ms=4, lw=1.2)
    ax.loglog(x_fuse, fuse, marker="D", color=GREEN, label="CaMeT",
              ms=4, lw=1.2)
    ax.loglog(x_fuse, psi, marker="s", color=BLUE, label=r"$\psi$Free",
              ms=4, lw=1.0, alpha=0.85)
    ax.scatter([READOUT_S], [crt[0]], marker="^", color=RED, zorder=5,
               label="CRT (no encoder)", s=22)
    ax.annotate("CRT\n5.4 s", (READOUT_S, crt[0]), xytext=(6, -2),
                textcoords="offset points", fontsize=5.9, color=RED,
                va="center")
    ax.set_xticks([5.4, 1800, 7200],
                  ["5.4 s", "30 m", "2 h"])
    ax.set_xlim(4.0, 4.0e4)
    ax.minorticks_off()
    ax.set_xlabel("source-stage wall-clock (log)")
    ax.set_ylabel("pooled AUROC")
    ax.set_ylim(69.0, 78.5)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0,
              handlelength=1.3, borderaxespad=0.3)
    ax.set_title("(c) cost vs pooled AUROC", fontsize=8)

    fig.tight_layout(w_pad=1.8)
    save(fig, out)


if __name__ == "__main__":
    main()
