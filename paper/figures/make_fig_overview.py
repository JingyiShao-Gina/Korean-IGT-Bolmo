"""Figure 1: test morpheme accuracy, one change per step (numbers from Table 5); dashed: dictionary.
Ainu has only Standard and +Capacity (word hints need word-aligned sentences, which Ainu mostly lacks).
    python paper/figures/make_fig_overview.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
PANELS = [("Tsez", ["Standard", "+Capacity", "+Hints", "+Word-by-word"], [12.1, 39.9, 60.5, 66.1], 41.6,
           [(-9, 0), (13, -6), (-2, 5), (0, 5)]),
          ("Jejueo", ["Standard", "+Capacity", "+Hints", "+Similar"], [8.8, 13.0, 15.2, 18.9], 8.4, [(0, 5)] * 4),
          ("Ainu", ["Standard", "+Capacity"], [45.3, 63.9], 48.8, [(-13, -2), (0, 5)])]


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(3.2, 2.5), sharey=True, gridspec_kw={"width_ratios": [4, 4, 2.2]})
    for ax, (title, labels, ys, dic, offs) in zip(axes, PANELS):
        x = range(len(ys))
        ax.plot(x, ys, color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=0.8, zorder=3)
        ax.axhline(dic, color=ORANGE, ls="--", lw=1.5, zorder=2)
        for xi, y, (dx, dy) in zip(x, ys, offs):
            ax.annotate(f"{y:.1f}", (xi, y), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=6.5)
        if title == "Jejueo":
            ax.text(len(ys) - 1, dic - 6, f"dictionary {dic}", ha="right", fontsize=6.5)
        else:  # two lines, below the dashed line at the right, clear of the curve
            ax.text(len(ys) - 1 + 0.3, dic - (21 if title == "Tsez" else 17), f"dictionary\n{dic}", ha="right", fontsize=6.5, linespacing=1.0)
        if title == "Ainu":
            ax.set_xlim(-0.6, 1.45)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xticks(list(x), labels, rotation=35, ha="right", fontsize=6.3)
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test morpheme accuracy (%)", color=INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig_overview.pdf")


if __name__ == "__main__":
    main()
