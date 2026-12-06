"""Figure 1: test morpheme accuracy, one change per step (numbers from Table 5); dashed: dictionary.
Three panels of equal width with the same four step positions. Ainu stops at +Capacity: the later steps need
word-aligned sentences, which Ainu mostly lacks (32% of test sentences); the empty positions say so.
    python paper/figures/make_fig_overview.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID, BLUE, ORANGE, NA = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#f1f0ec"
# title, tick labels, values, dictionary, value-label offsets (points), dictionary label (x, y, ha)
PANELS = [
    ("Tsez", ["Standard", "+Capacity", "+Hints", "+Word-by-word"], [12.1, 39.9, 60.5, 66.1], 41.6,
     [(-9, 0), (12, -8), (-2, 5), (0, 5)], (3.35, 23.0, "right")),
    ("Jejueo", ["Standard", "+Capacity", "+Hints", "+Similar"], [8.8, 13.0, 15.2, 18.9], 8.4,
     [(0, 5), (-5, 5), (-2, 6), (0, 5)], (3.35, 1.5, "right")),
    ("Ainu", ["Standard", "+Capacity", "", ""], [45.3, 63.9], 48.8,
     [(0, -11), (0, 5)], (3.35, 50.5, "right")),
]


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(3.2, 2.5), sharey=True)
    for ax, (title, labels, ys, dic, offs, (dx, dy, ha)) in zip(axes, PANELS):
        x = list(range(len(ys)))
        if len(ys) < 4:  # steps not run: shaded, with the reason
            ax.axvspan(len(ys) - 0.5, 3.5, color=NA, zorder=0, lw=0)
            ax.text((len(ys) - 0.5 + 3.5) / 2, 22, "needs\nword-\naligned\ndata", ha="center", va="center",
                    fontsize=6, color=MUTED, style="italic", linespacing=1.05)
        ax.axhline(dic, color=ORANGE, ls="--", lw=1.5, zorder=2)
        label = f"dictionary {dic}" if title == "Jejueo" else f"dictionary\n{dic}"
        ax.text(dx, dy, label, ha=ha, va="bottom", fontsize=6, color=ORANGE, linespacing=1.0)
        ax.plot(x, ys, color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=0.8, zorder=3)
        for xi, y, (ox, oy) in zip(x, ys, offs):
            ax.annotate(f"{y:.1f}", (xi, y), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=6.5)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xticks(range(4), labels, rotation=40, ha="right", fontsize=6)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test morpheme accuracy (%)", color=INK)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(HERE / "fig_overview.pdf")


if __name__ == "__main__":
    main()
