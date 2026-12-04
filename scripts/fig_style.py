"""Shared matplotlib style for all CaMeT paper figures.

Unified for the IEEEtran (TPAMI) two-column layout: serif (Times-like)
fonts, 8 pt base, 7 pt ticks/legend, vector PDF with embeddable (Type 42)
fonts. Every figure script should call apply_style() before plotting.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

INK = "0.10"          # text / axes
BLUE = "#1f4e79"      # source / neutral accent
RED = "#a33025"       # target / shift accent
GREEN = "#256b45"     # positive result accent
GRAY = "0.55"
LIGHT = "0.88"


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral",
                       "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })


def save(fig, out):
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print("wrote", out, "(.pdf/.png)")
