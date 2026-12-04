"""Figure 2: capacity test (Tsez, 256 training sentences, 20 epochs, constant learning rate). Teacher-forced loss
per byte on the training sentences, gloss vs transliteration region, LoRA q/v vs all-linear; epoch 0 = base model.
Data: figures/data/capacity_losses.csv (results/capacity/losses.csv on soyeong/capacity-test).
    python paper/figures/make_fig_capacity.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SCOPES = [("all-linear", "all-linear", "#1baf7a"), ("qv", "q/v", "#eda100")]  # E1 / A colours
REGIONS = [("gloss", "gloss", "-"), ("transliteration", "translit.", ":")]


def main():
    d = pd.read_csv(HERE / "data" / "capacity_losses.csv")
    d = d[d.split == "train"]
    base = d[d.scope == "base"].set_index("region").loss_per_byte
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    for scope, slabel, color in SCOPES:
        for region, rlabel, ls in REGIONS:
            s = d[(d.scope == scope) & (d.region == region)].sort_values("epoch")
            x = [0] + list(s.epoch)
            y = [base[region]] + list(s.loss_per_byte)
            ax.plot(x, y, color=color, ls=ls, lw=2, marker="o", ms=3.5, mec="white", mew=0.6,
                    label=f"{slabel}: {rlabel}")
    ax.set_yscale("log")
    ax.set_xticks([0, 3, 5, 10, 15, 20])
    ax.set_xlabel("Epoch (0 = base model)", color=INK)
    ax.set_ylabel("Training loss per byte (log)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=INK,
              handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_capacity.{ext}", dpi=300)
    print("Wrote", HERE / "fig_capacity.pdf")


if __name__ == "__main__":
    main()
