"""Teaser / motivation figure for the CaMeT paper (Figure 1, single column).

Compact single-column layout so that the figure sits on page 1.
(a) Marginal substructure frequencies move across a scaffold split.
(b) A mechanism shift leaves every unlabeled observable unchanged (Prop. 1).
(c) CaMeT transfers the relation block and decides by the sign rule.

Output: figures/fig_camet_motivation.pdf and .png.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_style import BLUE, RED, GREEN, GRAY, LIGHT, INK, apply_style, save

import matplotlib.pyplot as plt
import numpy as np

apply_style()

FRAGMENTS = ["ring", "halogen", "piperazine", "carbonyl",
             "sulfonamide", "nitro", "t-butyl", "morpholine"]
# source vs target occurrence rates (schematic, scaffold split moves them)
P_S = np.array([0.62, 0.48, 0.35, 0.55, 0.18, 0.30, 0.42, 0.26])
P_T = np.array([0.30, 0.72, 0.44, 0.22, 0.05, 0.52, 0.12, 0.40])


def panel_a(ax):
    x = np.arange(len(FRAGMENTS))
    w = 0.38
    ax.bar(x - w / 2, P_S, w, color=BLUE, label="source")
    ax.bar(x + w / 2, P_T, w, color=RED, label="target")
    ax.set_xticks(x)
    ax.set_xticklabels(FRAGMENTS, rotation=42, ha="right",
                       rotation_mode="anchor", fontsize=6.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("occurrence rate", fontsize=7)
    ax.set_title("(a) marginals move", loc="left", fontsize=7)
    ax.legend(frameon=False, loc="upper right", fontsize=6.2,
              handlelength=0.9, borderaxespad=0.2)


def panel_b(ax):
    """Two worlds with identical unlabeled observables (Prop. 1)."""
    x = np.arange(4)
    rates = np.array([0.32, 0.55, 0.18, 0.60])
    w = 0.40
    ax.bar(x - w / 2, rates, w, color=GRAY, label="world 1")
    ax.bar(x + w / 2, rates, w, color=GRAY, hatch="///",
           edgecolor=INK, linewidth=0.4, label="world 2")
    ax.set_xticks(x)
    ax.set_xticklabels(["$q_1$", "$q_2$", "$q_3$", "$q_4$"], fontsize=6.5)
    ax.set_xlabel("observed input pattern", fontsize=6.8)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("pattern frequency", fontsize=7)
    ax.text(0.98, 0.97, "same $P(q)$,\nonly $P(Y\\,|\\,q)$ differs",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.0, color=RED, linespacing=1.3)
    ax.set_title("(b) same bars, zero power", loc="left", fontsize=7)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2,
              handlelength=1.2, borderaxespad=0.2)


def panel_c(ax):
    """Blocks, head and the sign rule."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_title("(c) transfer the relation block", loc="left", fontsize=7)

    def box(x, y, w, h, text, fc, ec=INK, fs=6.2):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc,
                                   edgecolor=ec, linewidth=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7,
                                    shrinkA=0, shrinkB=0))

    box(0, 62, 40, 30, "marginal block $X_m$\n(presence; moves,\nlarge $B^{*}_m$)",
        "white")
    box(0, 24, 40, 30, "relation block $X_r$\n(co-occurrence;\nstable, small $B^{*}_r$)",
        "#eaf1ec")
    box(50, 32, 27, 52, "linear head\n$h_w$ fitted\non source\nlabels only",
        LIGHT)
    arrow(40, 77, 50, 70)
    arrow(40, 39, 50, 46)
    ax.annotate("", xy=(83, 58), xytext=(77, 58),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7))
    ax.text(84, 58, "+2.98\nAUROC", ha="left", va="center",
            fontsize=6.4, color=GREEN, fontweight="bold", linespacing=1.25)
    ax.add_patch(plt.Rectangle((0, 2), 100, 16, facecolor="#f7ecea",
                               edgecolor=RED, linewidth=0.6))
    ax.text(50, 10, "attach $X_r$ iff $B^{*}_r < B^{*}_m$ and $I_{\\mathrm{rel}} > 0$",
            ha="center", va="center", fontsize=6.4, color=INK)


if __name__ == "__main__":
    fig = plt.figure(figsize=(3.45, 2.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15],
                          width_ratios=[1.05, 1.0],
                          hspace=0.62, wspace=0.42,
                          left=0.10, right=0.99, top=0.94, bottom=0.02)
    panel_a(fig.add_subplot(gs[0, 0]))
    panel_b(fig.add_subplot(gs[0, 1]))
    panel_c(fig.add_subplot(gs[1, :]))
    save(fig, "figures/fig_camet_motivation")
