"""Figure: how one lost word costs the rest of a sentence under positional scoring. Tsez test sentence 'What a
surprise, he said surprisedly'; gold gloss, E2 (one word left out) and E3 (word-by-word answer), copied from the
test predictions (seed 42). Each prediction word is compared with the gold word at the same position; arrows show
the gold word that an E2 word actually matches.
    python paper/figures/make_fig_shift.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
TIMES = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
TIMES_B = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
INK, MUTED, LINE = "#0b0b0b", "#52514e", "#9a9893"
OK_BG, BAD_BG, BAD_INK = "#e3f1e8", "#fbe3d6", "#a8430f"

GOLD = ["DEM2.IISG", "what", "wonder-QUOT", "surprise", "become-PFV.CVB", "remain-PST.UNW", "DEM2.ISG"]
E2 = ["DEM2.IISG", "what", "surprise", "become-PFV.CVB", "remain-PFV.CVB", "DEM2.ISG", None]
E3 = ["DEM2.IISG", "what", "surprise-QUOT", "surprise", "become-PFV.CVB", "remain-PST.UNW", "DEM2.ISG"]


def main():
    fp = font_manager.FontProperties(fname=TIMES, size=6.8)
    fb = font_manager.FontProperties(fname=TIMES_B, size=7.2)
    fs = font_manager.FontProperties(fname=TIMES, size=6.3)
    plt.rcParams.update({"pdf.fonttype": 42})
    W, ROW, HEAD = 3.4, 0.19, 0.36
    H = HEAD + ROW * len(GOLD) + 0.05
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    X = {"pos": 0.0, "gold": 0.17, "e2": 1.25, "e3": 2.33}
    CW, CH = 1.02, ROW - 0.035
    heads = [("gold", "Gold"), ("e2", "E2: word left out"), ("e3", "E3: word by word")]
    for k, t in heads:
        ax.text(X[k] + CW / 2, 0.11, t, fontproperties=fb, color=INK, ha="center", va="center")
    ax.text(X["e2"] + CW / 2, 0.25, "2 of 7 right", fontproperties=fs, color=BAD_INK, ha="center", va="center")
    ax.text(X["e3"] + CW / 2, 0.25, "6 of 7 right", fontproperties=fs, color=INK, ha="center", va="center")

    def cell(col, i, text, ok):
        y = HEAD + i * ROW
        if ok is None:
            bg, ink, mark = "white", INK, ""
        elif ok:
            bg, ink, mark = OK_BG, INK, "✓"
        else:
            bg, ink, mark = BAD_BG, BAD_INK, "✗"
        ax.add_patch(FancyBboxPatch((X[col], y), CW, CH, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=bg, ec=LINE if ok is None else "none", lw=0.5))
        ax.text(X[col] + 0.05, y + CH / 2, text if text else "(missing)", fontproperties=fp,
                color=ink if text else MUTED, va="center", style="normal" if text else "italic")
        if mark:
            ax.text(X[col] + CW - 0.05, y + CH / 2, mark, fontproperties=font_manager.FontProperties(
                fname="/Library/Fonts/Arial Unicode.ttf", size=6.5), color=ink, ha="right", va="center")

    for i, g in enumerate(GOLD):
        ax.text(X["pos"] + 0.06, HEAD + i * ROW + CH / 2, str(i + 1), fontproperties=fs, color=MUTED, va="center")
        cell("gold", i, g, None)
        cell("e2", i, E2[i], E2[i] == g)
        cell("e3", i, E3[i], E3[i] == g)
    # arrows: an E2 word that is right one position further down in the gold
    for i in range(len(GOLD) - 1):
        if E2[i] and E2[i] != GOLD[i] and E2[i] == GOLD[i + 1]:
            y0, y1 = HEAD + i * ROW + CH / 2, HEAD + (i + 1) * ROW + CH / 2
            ax.add_patch(FancyArrowPatch((X["e2"] + 0.01, y0), (X["gold"] + CW - 0.01, y1), arrowstyle="-|>",
                                         mutation_scale=5, color=MUTED, lw=0.6))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_shift.{ext}", dpi=300)
    print("Wrote", HERE / "fig_shift.pdf", f"({W} x {H:.2f} in)")


if __name__ == "__main__":
    main()
