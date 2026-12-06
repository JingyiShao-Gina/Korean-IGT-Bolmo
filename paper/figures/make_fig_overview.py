"""Figure 1: test morpheme accuracy of each step, as points above a dictionary built from the same training data
(0, dashed). Each point: accuracy, and in brackets the difference from the dictionary. Numbers from Table 5.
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
# language, colour, marker, accuracy per step, dictionary, centre of each two-line label (offset in points)
ROWS = [("Tsez", "#173f8a", "o", [12.1, 39.9, 60.5, 66.1], 41.6, [(14, -1), (13, -8), (15, -8), (0, 10)]),
        ("Jejueo", "#4f79c2", "s", [8.8, 13.0, 15.2, 18.9], 8.4, [(-13, 6), (0, 10), (0, -8), (0, -10)]),
        ("Ainu", "#7b9fdb", "^", [45.3, 63.9], 48.8, [(-13, -7), (0, 10)])]
TICKS = [-30, -20, -10, 0, 10, 20, 30]


def minus(s: str) -> str:
    return s.replace("-", "−")


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.2, 2.85))
    ax.axhline(0, color=DIC, ls="--", lw=1.2, zorder=1)
    for lang, col, mk, ys, dic, offs in ROWS:
        d = [v - dic for v in ys]
        x = list(range(len(d)))
        ax.plot(x, d, color=col, lw=1.8, marker=mk, ms=4.5, mec="white", mew=0.7, zorder=3)
        for xi, di, v, (ox, oy) in zip(x, d, ys, offs):
            ax.annotate(f"{v:.1f}", (xi, di), xytext=(ox, oy + 2.6), textcoords="offset points", ha="center",
                        va="center", fontsize=6, color=INK)
            ax.annotate(minus(f"({di:+.1f})"), (xi, di), xytext=(ox, oy - 3.4), textcoords="offset points",
                        ha="center", va="center", fontsize=4.8, color=MUTED)
        name = f"{lang}\n(dictionary {dic})"
        if lang == "Ainu":  # stops at +Capacity: name above its last label
            ax.annotate(name, (x[-1], d[-1]), xytext=(0, 18), textcoords="offset points", ha="center",
                        va="bottom", fontsize=6, color=INK, linespacing=1.0)
        else:
            ax.annotate(name, (x[-1], d[-1]), xytext=(7, -3), textcoords="offset points", ha="left", va="center",
                        fontsize=6, color=INK, linespacing=1.0)
    ax.set_yticks(TICKS, [minus(f"{t:+d}") if t else "0" for t in TICKS], fontsize=6.5)
    ax.annotate("dictionary", (0, 0), xycoords=("axes fraction", "data"), xytext=(-3.5, -4.5),
                textcoords="offset points", ha="right", va="top", fontsize=5.5, color=MUTED, style="italic")
    ax.set_xticks(range(4), ["Standard", "+Capacity", "+Hints", "+Word-by-word (Tsez)\n+Similar (Jejueo)"],
                  fontsize=6, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.75, 5.0)
    ax.set_ylim(-34, 36)
    ax.set_ylabel("Points above the dictionary", color=INK, labelpad=21)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig_overview.pdf")


if __name__ == "__main__":
    main()
