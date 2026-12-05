"""Figure 1: test morpheme accuracy step by step (Standard -> +Capacity -> +Hints -> +Word-by-word for Tsez, +Similar for Jejueo) against a dictionary
built from the same training data. Data: figures/data/overview.csv (Table 'tab:fix' of the paper; seed 42).
    python paper/figures/make_fig_overview.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODEL, DICT = "#2a78d6", "#eb6834"  # same slots as fig_frequency (model blue, dictionary orange)
XLAB = {"Tsez": ["Standard", "+Capacity", "+Hints", "+Word-by-word"],
        "Jejueo": ["Standard", "+Capacity", "+Hints", "+Similar"]}
# where the dictionary label goes (x, y offset, ha, va): clear of the model line in each panel
DLAB = {"Tsez": (3.35, 2, "right", "bottom"), "Jejueo": (3.35, -1.5, "right", "top")}


def main():
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    d = pd.read_csv(HERE / "data" / "overview.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 2.15), sharey=True)
    for ax, lang in zip(axes, ("Tsez", "Jejueo")):
        x = d[(d.language == lang) & (d.step != "dictionary")]
        dic = float(d[(d.language == lang) & (d.step == "dictionary")].morpheme_accuracy.iloc[0])
        steps = x.step.astype(int).tolist()
        ax.axhline(dic, color=DICT, lw=1.5, ls="--", zorder=1)
        lx, dy, ha, va = DLAB[lang]
        ax.text(lx, dic + dy, f"dictionary {dic:.1f}", color=INK, fontsize=6.3, ha=ha, va=va)
        ax.plot(steps, x.morpheme_accuracy, color=MODEL, lw=2, zorder=2)
        ax.plot(steps, x.morpheme_accuracy, "o", ms=5, color=MODEL, mec="white", mew=0.8, zorder=3)
        for s, v in zip(steps, x.morpheme_accuracy):
            if lang == "Tsez" and s == 1:  # below right, clear of the dictionary line
                ax.text(s + 0.12, v - 2.5, f"{v:.1f}", color=INK, fontsize=6.3, ha="left", va="top")
            elif lang == "Tsez" and s == 0:  # left of the first point, clear of the rising line
                ax.text(s - 0.15, v, f"{v:.1f}", color=INK, fontsize=6.3, ha="right", va="center")
            else:
                ax.text(s, v + 3.5, f"{v:.1f}", color=INK, fontsize=6.3, ha="center", va="bottom")
        ax.set_xticks(steps, XLAB[lang], fontsize=6.2, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.75, 3.4)
        ax.set_title(lang, fontsize=8, color=INK, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 80)
    axes[0].set_ylabel("Morpheme accuracy, test (%)", color=INK)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_overview.{ext}", dpi=300)
    print("Wrote", HERE / "fig_overview.pdf")


if __name__ == "__main__":
    main()
