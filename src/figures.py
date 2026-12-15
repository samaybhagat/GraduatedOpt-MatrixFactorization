"""Draw the paper's two figures from newly computed rows."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt

from .recovery import M1, MU, RHO

BLUE, RED, SLATE = "#006780", "#ae4918", "#455265"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.labelcolor": "#192d40",
    "text.color": "#192d40",
}


def frame(height):
    fig, ax = plt.subplots(figsize=(6.7, height))
    fig.subplots_adjust(left=.127, right=.976, bottom=.41 / height, top=1 - .15 / height)
    ax.tick_params(length=0, pad=5, labelsize=9, colors=SLATE)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.65, color="#d8dfe4")
    return fig, ax


@mpl.rc_context(STYLE)
def recovery_plot(paths, folder):
    fig, ax = frame(2.08)
    threshold = RHO**2 * (M1[1, 1] - MU)
    for key, color in [("direct", BLUE), ("after_100", RED)]:
        y = np.array([row[key] for row in paths])
        t = np.flatnonzero(y >= threshold)[0]
        ax.plot(y, color=color, lw=2.2)
        ax.plot(t, y[t], "o", color=color, ms=5.2, mec="white", mew=.7, zorder=6)
        ax.text(t - 3, .304, f"{t} steps", color=color, ha="right", va="center",
                fontweight="bold", fontsize=9.5)
    ax.axhline(threshold, color="#79818d", zorder=1, lw=.85, ls=":")
    ax.axhline(paths[0]["exact"], color=SLATE, ls=(0, (4, 2.8)), lw=1.6)
    ax.text(42, .247, "Direct training", color=BLUE, fontweight="bold")
    ax.text(131, .16, "100 earlier\nsteps", color=RED, fontweight="bold", size=9.2)
    ax.text(72, .033, "Exact first solution", color=SLATE, ha="center", size=9.2)
    ax.set(xlim=(0, 165), ylim=(-.015, .43), xticks=range(0, 161, 20),
           yticks=[0, .2, threshold, .4], yticklabels=["0", "0.20", "0.324", "0.40"],
           ylabel=r"Product $(AB)_{22}$", xlabel="Gradient steps on the second loss")
    fig.savefig(folder / "recovery_paths.pdf", metadata={"CreationDate": None})
    fig.savefig(folder / "recovery_paths.png", dpi=200)
    plt.close(fig)


@mpl.rc_context(STYLE)
def total_plot(steps, folder):
    fig, ax = frame(2.24)
    first = {r["N"]: r["total"] for r in steps if r["target"] == "M1"}
    second = {r["N"]: r["total"] for r in steps if r["target"] == "M2" and r["N"] % 10 == 0}
    ax.plot(list(first), list(first.values()), color=BLUE, lw=2.1, label=r"$M_1$ passes")
    ax.plot(list(second), list(second.values()), "o", markerfacecolor="white",
            mew=1.45, ms=5.2, color=RED, label=r"$M_2$ fails")
    for n, offset in [(0, (0, 10)), (100, (-5, 10)), (200, (-4, 9))]:
        ax.annotate(str(first[n]), (n, first[n]), xytext=offset, textcoords="offset points",
                    ha="center" if n == 0 else "right", va="center",
                    fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=10, borderpad=.1, labelspacing=.35)
    ax.set(xlim=(-3, 204), ylim=(-7, 453), xticks=np.arange(0, 201, 25),
           yticks=[0, 100, 200, 300, 400], ylabel="Total gradient steps",
           xlabel=r"Gradient steps on the first loss, $N$")
    fig.savefig(folder / "total_steps.pdf", metadata={"CreationDate": None})
    plt.close(fig)
