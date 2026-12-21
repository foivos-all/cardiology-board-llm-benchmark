"""Shared figure style.

Arial throughout, black text, bold left-aligned titles and bold axis labels,
light grey horizontal gridlines only, no boxes around plots or legends, and
provider colours from that figure (OpenAI blue, Anthropic red, Google orange).
The heatmap scale (cream -> orange -> pink -> purple, 50-100% in 10 steps) is
sampled from the same figure.

Colours keep their meaning across figures:
  RED     hurt / negative change        GREEN   helped / positive change
  BLUE    first run / baseline          PURPLE  second run / comparison
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

FONT_STACK = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]

INK = "#000000"
MUTED = "#4D4D4D"
FAINT = "#939393"
GRID = "#DDDDDD"
LIGHT = "#E6E6E6"
PAPER = "#FFFFFF"

BLUE = "#1F5FE0"
RED = "#E0312F"
ORANGE = "#EE8A12"
GREEN = "#14967A"
PURPLE = "#5200B5"
GRAY = "#8A8A8A"

# Heatmap colour scale (50% -> 100%).
HEAT_STOPS = ["#FFF4E6", "#FED7A4", "#FDBA62", "#FA9650", "#F56E5D", "#F0466A",
              "#D53478", "#BB2386", "#9A1695", "#7D0DA1", "#5C03B0", "#5200B5"]
HEAT_MIN, HEAT_MAX, HEAT_STEP = 50, 100, 5


def heat_cmap():
    """Discrete 10-step colormap and norm for accuracy (%) from 50 to 100."""
    smooth = LinearSegmentedColormap.from_list("letter", HEAT_STOPS)
    n = (HEAT_MAX - HEAT_MIN) // HEAT_STEP
    cmap = ListedColormap([smooth(i / (n - 1)) for i in range(n)])
    cmap.set_under(HEAT_STOPS[0])
    bounds = list(range(HEAT_MIN, HEAT_MAX + 1, HEAT_STEP))
    return cmap, BoundaryNorm(bounds, cmap.N)


def apply():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "font.size": 8,
            "text.color": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.labelsize": 8,
            "axes.labelweight": "bold",
            "axes.labelcolor": INK,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 5,
            "ytick.major.pad": 5,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "legend.handletextpad": 0.3,
            "legend.columnspacing": 1.0,
            "legend.labelspacing": 0.5,
            "errorbar.capsize": 2.5,
            "lines.linewidth": 1.2,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": PAPER,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def title_block(ax, title, subtitle=None):
    """Bold left-aligned title, with an optional plain subtitle under it."""
    sub_offset = 5
    lines = subtitle.count("\n") + 1 if subtitle else 0
    title_offset = sub_offset + lines * 10.5 + (4 if subtitle else -1)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, title_offset),
                textcoords="offset points", ha="left", va="bottom", fontsize=10, fontweight="bold",
                color=INK, annotation_clip=False)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, sub_offset),
                    textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=INK,
                    linespacing=1.4, annotation_clip=False)


def panel_letter(ax, letter, x=-0.08, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, weight="bold", va="bottom", ha="left", color=INK)


def save(fig, outdir, name):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=300)
    plt.close(fig)
