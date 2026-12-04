"""Figure 1: Tsez seen-word accuracy by training frequency, A (q/v) -> E1 (all-linear) -> E2 (+ word hints) vs the
dictionary. Data: figures/data/tsez_{A,E1,E2}_by_frequency.csv (evaluation/lexical_analysis.py on the test
predictions; points = ratios, whiskers = 95% bootstrap intervals over sentences).
    python paper/figures/make_fig_frequency.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
BUCKETS = ["0 (unseen)", "1", "2-4", "5-19", "20+"]
LABELS = ["unseen", "1", "2–4", "5–19", "20+"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# categorical slots in fixed order (validated palette): blue, orange, aqua, yellow
SERIES = [("E2", "model", "E2: all-linear + word hints", "#2a78d6"),
          ("E1", "model", "E1: all-linear LoRA", "#1baf7a"),
          ("A", "model", "A: q/v LoRA (standard)", "#eda100"),
          ("A", "dictionary", "Dictionary", "#eb6834")]


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    for run, pred, label, color in SERIES:
        d = pd.read_csv(HERE / "data" / f"tsez_{run}_by_frequency.csv", dtype={"training_occurrences": str})
        d = d[d.predictor == pred].set_index("training_occurrences").reindex(BUCKETS)
        if pred == "dictionary":
            d = d.drop(index="0 (unseen)")  # a dictionary cannot gloss unseen words
        x = [BUCKETS.index(b) for b in d.index]
        y, lo, hi = d.value * 100, d.ci_low * 100, d.ci_high * 100
        ax.plot(x, y, color=color, lw=2, label=label, zorder=2, ls="--" if pred == "dictionary" else "-")
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=4, color=color, ecolor=color, elinewidth=1,
                    capsize=0, mec="white", mew=0.8, zorder=3)
    ax.set_xticks(range(len(BUCKETS)), LABELS)
    ax.set_xlabel("Occurrences of the word in training", color=INK)
    ax.set_ylabel("Word accuracy, Tsez test (%)", color=INK)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=INK,
              handlelength=2.0, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_frequency.{ext}", dpi=300)
    print("Wrote", HERE / "fig_frequency.pdf")


if __name__ == "__main__":
    main()
