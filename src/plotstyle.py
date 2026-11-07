from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE = "#3B7EA1"
RED = "#B5443C"
GREEN = "#4E8F5C"
ORANGE = "#C98A3E"
PURPLE = "#7E6BA8"
GRAY = "#8C8C8C"
LIGHT = "#C9C9C9"
INK = "#222222"
FAINT = "#B0B0B0"


def apply():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "normal",
            "axes.titlepad": 8,
            "axes.labelsize": 9,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E2E2",
            "grid.linewidth": 0.6,
            "grid.linestyle": (0, (3, 3)),
            "xtick.color": "#444444",
            "ytick.color": "#444444",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def panel_letter(ax, letter, x=-0.08, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, weight="bold", va="bottom", ha="left", color=INK)


def save(fig, outdir, name):
    outdir = Path(outdir)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=300)
    plt.close(fig)
