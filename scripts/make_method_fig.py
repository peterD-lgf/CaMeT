"""Method framework figure for the CaMeT paper (Figure 2, full width).

Four panels, left to right:
(a) source/target graphs and the GIN encoder (3 x MLP, sum-pool) -> psi,
    plus SMARTS matching -> presence vector S.
(b) the two feature blocks concretised: X_m = S as presence cells, and the
    co-occurrence graph over the vocabulary whose pairs become the columns
    R_jk = S_j S_k of X_r (one highlighted pair carries label-side signal).
(c) the zero-label readout: three arms as chip compositions of psi / X_m / X_r.
(d) the criterion of Corollary 2 as a decision plane with axes
    B*_m - B*_r and I_rel; the gate feeds back to (c).

Every quantity matches Section 4 (V = 25 SMARTS groups, top-40 qualifying
pairs, 60-epoch ERM, class-balanced L2 head, Cor. 2 sign rule).

Output: figures/fig_camet_method.pdf and .png.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_style import BLUE, RED, GREEN, GRAY, LIGHT, INK, apply_style, save

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

apply_style()

XMBLUE = "#cfe0ef"    # marginal-block fill (presence cells)
XRGREEN = "#d9e8d4"   # relation-block fill (pair cells)
PSIGRAY = LIGHT
PSIFEED = "0.42"      # psi lane (darker shade of the psi chips)
XMFEED = BLUE         # X_m lane (matches the marginal-block hue)
XRFEED = GREEN        # X_r lane (matches the relation-block hue)


def box(ax, x, y, w, h, fc="white", ec=INK, lw=0.6):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc,
                               edgecolor=ec, linewidth=lw))


def txt(ax, x, y, s, fs=5.8, color=INK, ha="center", va="center",
        weight="normal", style="normal", rot=0, lsp=1.3):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va,
            fontweight=weight, fontstyle=style, rotation=rot,
            linespacing=lsp)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=0.7, style="-|>",
          connection=None, ls="-"):
    props = dict(arrowstyle=style, color=color, lw=lw,
                 shrinkA=0, shrinkB=0, linestyle=ls)
    if connection:
        props["connectionstyle"] = connection
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=props)


def line(ax, x0, y0, x1, y1, color=INK, lw=0.7, ls="-"):
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls,
            solid_capstyle="butt")


def node(ax, x, y, r=1.05, fc="white", ec=INK, lw=0.6):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec,
                        linewidth=lw))


def mini_graph(ax, ox, oy, scale=1.0, ec=BLUE):
    """Schematic graph glyph inside a box of 9 x 7.5 at (ox, oy)."""
    pts = [(1.8, 5.6), (4.2, 4.6), (6.8, 5.9), (3.0, 1.9), (6.0, 2.0)]
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (2, 4)]
    pts = [(ox + px * scale, oy + py * scale) for px, py in pts]
    for i, j in edges:
        line(ax, *pts[i], *pts[j], color=GRAY, lw=0.5)
    for k, (px, py) in enumerate(pts):
        node(ax, px, py, r=0.72, fc=("0.75" if k in (0, 2) else "white"),
             ec=ec, lw=0.7)


def cells(ax, x0, y0, n, w, h, fills, fc=XMBLUE, hatch=None, ec=INK):
    for k in range(n):
        f = fc if fills[k] else "white"
        ax.add_patch(plt.Rectangle((x0 + k * w, y0), w, h, facecolor=f,
                                   edgecolor=ec, linewidth=0.5,
                                   hatch=(hatch if fills[k] else None)))


if __name__ == "__main__":
    fig = plt.figure(figsize=(7.1, 2.80))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 47.5)
    ax.axis("off")

    # panel dividers
    for dx in (22.2, 52.9, 75.3):
        line(ax, dx, 3.5, dx, 45.6, color="0.78", lw=0.5, ls=(0, (2, 2)))

    # ================= (a) graphs and encoder =================
    txt(ax, 1, 46.0, "(a) graphs and encoder", fs=6.8, weight="bold",
        ha="left", va="top")

    # domain boxes; the domain labels sit inside the box tops
    box(ax, 1, 36.8, 9, 7.5, ec=BLUE, lw=0.8)
    mini_graph(ax, 2.1, 37.4, scale=0.8, ec=BLUE)
    txt(ax, 5.5, 43.55, "source (labelled)", fs=5.0, color=BLUE)
    box(ax, 12, 36.8, 9, 7.5, ec=RED, lw=0.8)
    mini_graph(ax, 13.1, 37.4, scale=0.8, ec=RED)
    txt(ax, 16.5, 43.55, "target (unlabelled)", fs=5.0, color=RED)

    # fork: both domains feed the SMARTS branch and the GIN branch
    line(ax, 5.5, 36.8, 5.5, 34.7)       # stub from the source box
    line(ax, 16.5, 36.8, 16.5, 34.7)     # stub from the target box
    line(ax, 3.5, 34.7, 16.5, 34.7)      # fork bar
    # SMARTS branch: every graph in both domains -> presence vector S
    arrow(ax, 3.5, 34.7, 3.5, 17.7)
    txt(ax, 1.7, 26.2, "SMARTS matching\n(both domains)", fs=5.2, rot=90,
        color=GRAY)
    # GIN branch: graphs -> encoder -> psi
    arrow(ax, 6.6, 34.7, 6.6, 32.5)
    for gy in (31.5, 28.5, 25.5):
        node(ax, 6.6, gy, r=0.85, fc="0.85")
    arrow(ax, 7.55, 31.5, 8.9, 30.9)
    arrow(ax, 7.55, 28.5, 8.9, 28.5)
    arrow(ax, 7.55, 25.5, 8.9, 26.1)
    box(ax, 9.0, 25, 4.0, 8.5, fc=LIGHT)
    txt(ax, 11.0, 29.2, "GIN\nMLP $\\times$3", fs=5.4)
    arrow(ax, 13.1, 29.2, 14.2, 29.2)
    node(ax, 15.1, 29.2, r=0.85)
    txt(ax, 15.1, 29.2, "$\\Sigma$", fs=6.0)
    arrow(ax, 16.05, 29.2, 17.4, 29.2)
    box(ax, 17.5, 27.5, 2.3, 3.4, fc=PSIGRAY)
    txt(ax, 18.65, 29.2, "$\\psi$", fs=6.2)
    txt(ax, 10.5, 21.9, "60-epoch ERM on source,\nthen frozen (64-d)",
        fs=5.4, color=GRAY)

    # psi travels to the readout: out of the chip, down the margin strip,
    # then along the open lane at y = 20.5 into the feature bus in (c)
    line(ax, 19.9, 29.2, 21.2, 29.2, color=PSIFEED)
    line(ax, 21.2, 29.2, 21.2, 20.5, color=PSIFEED)
    line(ax, 21.2, 20.5, 54.3, 20.5, color=PSIFEED)
    txt(ax, 20.6, 30.4, "$\\psi$", fs=5.2, color=PSIFEED)

    # presence row (same pattern as X_m in panel b: X_m = S, literally)
    fills = [1, 0, 1, 1, 0, 1, 0, 1, 1]
    cells(ax, 2, 14.5, 9, 2.0, 3.0, fills)
    txt(ax, 2, 12.0, "$S \\in \\{0,1\\}^{V}$, $V = 25$ SMARTS groups",
        fs=5.4, ha="left")

    # ================= (b) two feature blocks =================
    txt(ax, 23, 46.0, "(b) two feature blocks", fs=6.8, weight="bold",
        ha="left", va="top")
    txt(ax, 24, 43.3, "co-occurrence graph over the vocabulary", fs=5.3,
        style="italic", color=GRAY, ha="left")

    # co-occurrence mini-graph; the green edge is a pair column
    coords = {"ring": (28, 40.3), "halogen": (36, 40.3),
              "carbonyl": (26.5, 35.2), "t-butyl": (39, 35.2),
              "nitro": (32.5, 31.4)}
    edges = [("ring", "halogen"), ("ring", "carbonyl"),
             ("halogen", "t-butyl"), ("carbonyl", "nitro"),
             ("t-butyl", "nitro")]
    lab_off = {"ring": (28, 38.2), "halogen": (36, 38.2),
               "carbonyl": (26.5, 33.0), "t-butyl": (39, 33.0),
               "nitro": (30.8, 30.9)}
    for a, b in edges:
        green = (a, b) == ("ring", "halogen")
        line(ax, *coords[a], *coords[b],
             color=(GREEN if green else GRAY), lw=(1.8 if green else 0.55))
    for name, (nx, ny) in coords.items():
        node(ax, nx, ny, r=1.25)
    for name, (lx, ly) in lab_off.items():
        ha = "right" if name == "nitro" else "center"
        txt(ax, lx, ly, name, fs=5.4, ha=ha)
    line(ax, 37.4, 40.3, 43.1, 40.3, color=GREEN, lw=0.5, ls=(0, (1.4, 1.4)))
    txt(ax, 43.4, 40.3, "carries label-side\nsignal", fs=5.2, color=GREEN,
        ha="left")

    # X_r row: one hatched cell per pair; the green cell is the green edge
    rfill = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    cells(ax, 24, 24.5, 9, 2.0, 3.0, rfill, fc=XRGREEN, hatch="///")
    ax.add_patch(plt.Rectangle((26, 24.5), 2.0, 3.0, facecolor=GREEN,
                               edgecolor=INK, linewidth=0.5))
    txt(ax, 24, 28.7, "$X_r$: $R_{jk} = S_j S_k$, top-40 pairs",
        fs=6.0, ha="left")
    txt(ax, 24, 22.7, "which pairs co-occur — the relation side\n"
        "(pairs selected on pooled inputs, label-free)",
        fs=5.2, color=GRAY, ha="left")
    # X_r leaves the block row and joins the feature bus in (c)
    line(ax, 42.1, 26.0, 54.3, 26.0, color=XRFEED)
    txt(ax, 44.5, 27.4, "$X_r$", fs=5.2, color=XRFEED, ha="left")

    # X_m row: literally the same cells as S in panel (a)
    arrow(ax, 20.4, 16.0, 23.6, 16.0)
    cells(ax, 24, 14.5, 9, 2.0, 3.0, fills)
    txt(ax, 24, 18.7, "$X_m = S$  (marginal block)", fs=6.0, ha="left")
    txt(ax, 24, 12.0, "which substructures appear — the marginal side",
        fs=5.2, color=GRAY, ha="left")
    # X_m leaves the block row and joins the feature bus in (c)
    line(ax, 42.1, 16.0, 54.3, 16.0, color=XMFEED)
    txt(ax, 44.5, 17.4, "$X_m$", fs=5.2, color=XMFEED, ha="left")

    # ================= (c) zero-label readout =================
    txt(ax, 54, 46.0, "(c) zero-label readout", fs=6.8, weight="bold",
        ha="left", va="top")

    # feature bus: psi (from a), X_m and X_r (from b) run past the three
    # arms; each arm's chips mark which of them it concatenates
    line(ax, 54.3, 16.0, 54.3, 40.6, color=GRAY, lw=0.8)
    arrow(ax, 54.3, 40.6, 60.9, 40.6)    # -> psi_Free arm
    arrow(ax, 54.3, 35.4, 60.9, 35.4)    # -> CRT arm
    arrow(ax, 54.3, 30.2, 60.9, 30.2)    # -> fuse arm

    # psi_Free row
    box(ax, 61, 39.2, 12.5, 2.8, fc=PSIGRAY)
    txt(ax, 61, 43.2, "$\\psi_{\\mathrm{Free}}$", fs=5.4, ha="left")
    txt(ax, 67.25, 40.6, "$\\psi$", fs=5.8)
    # CRT row
    txt(ax, 61, 37.55, "CRT", fs=5.6, ha="left")
    box(ax, 61, 34.0, 6.2, 2.8, fc=XMBLUE)
    txt(ax, 64.1, 35.4, "$X_m$", fs=5.8)
    box(ax, 67.2, 34.0, 6.3, 2.8, fc=XRGREEN)
    txt(ax, 70.35, 35.4, "$X_r$", fs=5.8)
    # fuse row
    txt(ax, 61, 32.35, "fuse", fs=5.6, ha="left")
    box(ax, 61, 28.8, 4.1, 2.8, fc=PSIGRAY)
    txt(ax, 63.05, 30.2, "$\\psi$", fs=5.8)
    box(ax, 65.1, 28.8, 4.2, 2.8, fc=XMBLUE)
    txt(ax, 67.2, 30.2, "$X_m$", fs=5.8)
    box(ax, 69.3, 28.8, 4.2, 2.8, fc=XRGREEN)
    txt(ax, 71.4, 30.2, "$X_r$", fs=5.8)

    # arms -> head -> target scores
    arrow(ax, 67.25, 28.6, 67.25, 24.7)
    txt(ax, 63.5, 22.9, "class-balanced L2 logistic head,\n"
        "fitted once on source labels", fs=5.6)
    arrow(ax, 63.5, 21.3, 63.5, 19.3)
    box(ax, 56.5, 12.3, 15, 6.6, ec=INK)
    txt(ax, 64, 15.6, "applied to the target:\nscores only — no target label",
        fs=5.6)

    # ================= (d) criterion and gate =================
    txt(ax, 76, 46.0, "(d) criterion and gate", fs=6.8, weight="bold",
        ha="left", va="top")

    ox, oy = 81, 25
    ax.add_patch(plt.Rectangle((ox, oy), 16.5, 9, facecolor=GREEN,
                               alpha=0.12, edgecolor="none"))
    txt(ax, 89.2, 29.9, "attach $X_r$", fs=6.4, color=GREEN, weight="bold")
    txt(ax, 89.2, 27.6, "iff both $> 0$", fs=5.4, color=GREEN)
    txt(ax, 90, 18.3, "detach", fs=5.8, color=GRAY, style="italic")
    arrow(ax, 78.6, oy, 98.5, oy)
    arrow(ax, ox, 13.5, ox, 34.5)
    txt(ax, 97.9, 23.3, "$B^{*}_m - B^{*}_r$", fs=5.6, ha="right")
    txt(ax, 79.5, 18.6, "$I_{\\mathrm{rel}}$", fs=5.8, rot=90)
    txt(ax, 79.9, 23.3, "0", fs=5.2)

    txt(ax, 76, 11.3, "$B^{*}_m$, $I_{\\mathrm{rel}}$: label-free —",
        fs=5.4, ha="left")
    txt(ax, 76, 9.5, "computable before any target label", fs=5.2,
        ha="left")
    txt(ax, 76, 7.3, "$B^{*}_r$: needs target labels", fs=5.4, ha="left")
    txt(ax, 76, 5.5, "(post-hoc audit of the verdict)", fs=5.4, ha="left")

    # gate feeds back to the arms of panel (c)
    arrow(ax, 81.2, 31.0, 75.9, 33.0, color=GREEN, ls=(0, (2.5, 1.6)))

    save(fig, "figures/fig_camet_method")
