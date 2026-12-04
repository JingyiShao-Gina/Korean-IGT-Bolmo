"""Figure: word accuracy on seen words by training frequency, dictionary vs model (multi 3-shot, test).

Reads results/evaluation/lexical_by_frequency.csv (evaluation/lexical_analysis.py); writes
results/evaluation/figures/lexical_by_frequency.pdf and .png. Points are the ratios, whiskers 95% bootstrap
intervals over sentences.
    python evaluation/plot_lexical.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results/evaluation/lexical_by_frequency.csv"
OUT = ROOT / "results/evaluation/figures/lexical_by_frequency"
BUCKETS = ["1", "2-4", "5-19", "20+"]
LANGS = [("tsez", "Tsez"), ("ainu", "Ainu"), ("jejueo", "Jejueo")]
SERIES = [("dictionary", "Dictionary", "#eb6834"), ("model", "Model (multi 3-shot)", "#2a78d6")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main() -> Path:
    d = pd.read_csv(SRC, dtype={"training_occurrences": str})
    d = d[(d.system == "multi 3-shot") & (d.split == "test") & d.training_occurrences.isin(BUCKETS)]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
    for ax, (lang, title) in zip(axes, LANGS):
        sub = d[d.language == lang]
        for name, label, color in SERIES:
            s = sub[sub.predictor == name].set_index("training_occurrences").reindex(BUCKETS).dropna(subset=["value"])
            x = [BUCKETS.index(b) for b in s.index]
            y, lo, hi = s.value * 100, s.ci_low * 100, s.ci_high * 100
            ax.plot(x, y, color=color, lw=2, label=label, zorder=2)
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=4.5, color=color, ecolor=color, elinewidth=1,
                        capsize=0, mec="white", mew=1, zorder=3)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(len(BUCKETS)), BUCKETS)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Word accuracy, seen words (%)")
    fig.supxlabel("Occurrences of the word in training", fontsize=8, color=INK, y=0.02)
    axes[0].legend(frameon=False, loc="center left", fontsize=7, labelcolor=INK, bbox_to_anchor=(0, 0.45))
    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=300)
    print("Wrote", f"{OUT}.pdf", "and .png")
    return OUT


if __name__ == "__main__":
    main()
