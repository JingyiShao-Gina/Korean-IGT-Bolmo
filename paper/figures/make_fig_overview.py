"""Figure 1: test morpheme accuracy of each step, as points above a dictionary built from the same training data
(0, dashed). Each point: accuracy, and in brackets the gain over the previous step. All values are the unrounded
test scores (seed 42; rounded they are Table 5), so positions and gains match Table 10 (e.g. Tsez's last gain is
+5.7 although 66.1 - 60.5 = 5.6).
One hue in three lightness steps and three marker shapes, so the languages stay apart in black and white.
Ainu stops at +Capacity (the later steps need word-aligned sentences).
    python paper/figures/make_fig_overview.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID, DIC = "#1a1a1a", "#52514e", "#e4e3df", "#8a8984"
# language, colour, marker, unrounded test morpheme accuracy per step, unrounded dictionary accuracy,
# centre of each label (offset in points)
ROWS = [("Tsez", "#173f8a", "o", [12.143, 39.905, 60.464, 66.129], 41.649,
         [(11, -1), (11, -6), (11, -8), (0, -10)]),
        ("Jejueo", "#4f79c2", "s", [8.835, 12.998, 15.227, 18.882], 8.392,
         [(0, 7), (-12, -8), (7, -6), (0, -10)]),
        ("Ainu", "#7b9fdb", "^", [45.310, 63.923], 48.756, [(0, -8), (8, -6)])]
TICKS = [-30, -20, -10, 0, 10, 20, 30]


def minus(s: str) -> str:
    return s.replace("-", "−")


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.2, 2.45))
    ax.axhline(0, color=DIC, ls="--", lw=1.2, zorder=1)
    for lang, col, mk, ys, dic, offs in ROWS:
        d = [v - dic for v in ys]
        gains = [None] + [b - a for a, b in zip(ys, ys[1:])]
        x = list(range(len(d)))
        ax.plot(x, d, color=col, lw=1.8, marker=mk, ms=4.5, mec="white", mew=0.7, zorder=3,
                label=f"{lang} (dictionary {dic:.1f})")
        for xi, di, v, g, (ox, oy) in zip(x, d, ys, gains, offs):
            ax.annotate(f"{v:.1f}", (xi, di), xytext=(ox, oy + (2.6 if g else 0)), textcoords="offset points",
                        ha="center", va="center", fontsize=6, color=INK)
            if g:  # the starting point has no previous step
                ax.annotate(minus(f"({g:+.1f})"), (xi, di), xytext=(ox, oy - 3.4), textcoords="offset points",
                            ha="center", va="center", fontsize=4.8, color=MUTED)
    ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.8, borderaxespad=0.2, labelspacing=0.35,
              labelcolor=INK)
    ax.set_yticks(TICKS, [minus(f"{t:+d}") if t else "0" for t in TICKS], fontsize=6.5)
    ax.annotate("dictionary", (0, 0), xycoords=("axes fraction", "data"), xytext=(-3, -3.8),
                textcoords="offset points", ha="right", va="top", fontsize=5, color=MUTED, style="italic")
    ax.set_xticks(range(4), ["Standard", "+Capacity", "+Hints", "+Word-by-word (Tsez)\n+Similar (Jejueo)"],
                  fontsize=6, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.55, 3.4)
    ax.set_ylim(-34, 36)
    ax.set_ylabel("Points above the dictionary", color=INK, fontsize=7.5, labelpad=11)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig_overview.pdf")


if __name__ == "__main__":
    main()
