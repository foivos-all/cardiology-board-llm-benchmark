"""Shared figure style.

One theme for every figure in the paper: a humanist sans, a neutral palette
with a single accent, no chart junk, and a left-aligned title block. The font
list degrades gracefully, so the same script renders on a machine without
Inter installed.

Colours keep their meaning across figures:
  GRAY    single models, neutral comparison
  ORANGE  majority vote / decision model (secondary strategies)
  PURPLE  judge without reviews
  GREEN   council (the intervention)
  RED     retrieval / negative result
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FONT_STACK = [
    "Inter",
    "Source Sans 3",
    "Segoe UI",
    "Helvetica Neue",
    "Arial",
    "DejaVu Sans",
]

INK = "#1F2933"
MUTED = "#6B7280"
FAINT = "#C3CAD1"
GRID = "#E7EAED"
PAPER = "#FFFFFF"

BLUE = "#3B6EA5"
RED = "#B5443C"
GREEN = "#2F6F6B"
ORANGE = "#B07A3C"
PURPLE = "#77608C"
GRAY = "#8A929B"
LIGHT = "#D8DDE3"


def apply():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "font.size": 9,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": LIGHT,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "grid.color": GRID,
            "grid.linewidth": 0.9,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.6,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 7,
            "ytick.major.pad": 7,
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "legend.handletextpad": 0.7,
            "legend.labelspacing": 0.6,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": PAPER,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def title_block(ax, title, subtitle=None):
    """Left-aligned title and optional subtitle above the axes.

    Offsets are in points, not axes fractions, so the block keeps its spacing
    on short figures as well as tall ones.
    """
    sub_offset = 6
    lines = subtitle.count("\n") + 1 if subtitle else 0
    title_offset = sub_offset + lines * 12 + 6
    ax.annotate(
        title,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, title_offset),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color=INK,
        annotation_clip=False,
    )
    if subtitle:
        ax.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, sub_offset),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=8.3,
            color=MUTED,
            linespacing=1.45,
            annotation_clip=False,
        )


def panel_letter(ax, letter, x=-0.08, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, weight="bold", va="bottom", ha="left", color=INK)


def save(fig, outdir, name):
    outdir = Path(outdir)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=300)
    plt.close(fig)
