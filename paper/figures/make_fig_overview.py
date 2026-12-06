"""Figure 1: test morpheme accuracy of each step (labels), as points above a dictionary built from the same
training data (0, dashed). Numbers from Table 5. One hue in three lightness steps and three marker shapes, so the
languages stay apart in black and white. Ainu stops at +Capacity (the later steps need word-aligned sentences).
    python paper/figures/make_fig_overview.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID, DIC = "#1a1a1a", "#52514e", "#e4e3df", "#8a8984"
# language, colour, marker, accuracy per step, dictionary, label offset per point (points). The first and the
# last point of each language also show, in small type, the difference from the dictionary.
ROWS = [("Tsez", "#173f8a", "o", [12.1, 39.9, 60.5, 66.1], 41.6, [(15, -3), (12, -7), (-7, 8), (0, -14)]),
        ("Jejueo", "#4f79c2", "s", [8.8, 13.0, 15.2, 18.9], 8.4, [(-17, 7), (0, 7), (0, -8), (0, -13)]),
        ("Ainu", "#7b9fdb", "^", [45.3, 63.9], 48.8, [(-18, -7), (0, 13)])]
TICKS = [-30, -20, -10, 0, 10, 20, 30]


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    ax.axhline(0, color=DIC, ls="--", lw=1.2, zorder=1)
    for lang, col, mk, ys, dic, offs in ROWS:
        d = [v - dic for v in ys]
        x = list(range(len(d)))
        ax.plot(x, d, color=col, lw=1.8, marker=mk, ms=4.5, mec="white", mew=0.7, zorder=3)
        for i, (xi, di, v, (ox, oy)) in enumerate(zip(x, d, ys, offs)):
            ends = i in (0, len(d) - 1)
            ax.annotate(f"{v:.1f}", (xi, di), xytext=(ox, oy + (3.2 if ends else 0)), textcoords="offset points",
                        ha="center", va="center", fontsize=6, color=INK)
            if ends:
                ax.annotate(f"({di:+.1f})".replace("-", "−"), (xi, di), xytext=(ox, oy - 3.6),
                            textcoords="offset points", ha="center", va="center", fontsize=4.8, color=MUTED)
        name = f"{lang}\n(dictionary {dic})"
        if lang == "Ainu":  # stops at +Capacity: name above-left of its last point
            ax.annotate(name, (x[-1], d[-1]), xytext=(-16, 15), textcoords="offset points", ha="right",
                        va="bottom", fontsize=6, color=INK, linespacing=1.0)
        else:
            ax.annotate(name, (x[-1], d[-1]), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=6, color=INK, linespacing=1.0)
    ax.set_yticks(TICKS, [("dictionary  0" if t == 0 else f"{t:+d}".replace("-", "−")) for t in TICKS],
                  fontsize=6.5)
    ax.get_yticklabels()[TICKS.index(0)].set_style("italic")
    ax.set_xticks(range(4), ["Standard", "+Capacity", "+Hints", "+Word-by-word (Tsez)\n+Similar (Jejueo)"],
                  fontsize=6, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.8, 5.0)
    ax.set_ylim(-34, 31)
    ax.set_ylabel("Points above the dictionary", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig_overview.pdf")


if __name__ == "__main__":
    main()
