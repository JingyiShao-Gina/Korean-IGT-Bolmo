"""Figure 2: one test sentence per language in its original script, with its transliteration, gold gloss and
translation (from the test data), and the glosses of the standard model (A) and of our best run (E3 for Tsez, E4
for Jejueo; Ainu has A only), labelled by run name. Words that differ from the gold gloss are orange and italic; a model
row is aligned with the gold columns when it has as many words.
Model outputs are copied from the test predictions (seed 42); affixes that the Ainu and Jejueo data write as
separate tokens are re-attached, as in the scoring. The corpus writes the small ro of Ainu Katakana as a
half-width ﾛ; the figure shows it as ㇿ.
    python paper/figures/make_fig_examples.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, WRONG, GRID = "#0b0b0b", "#52514e", "#c4541c", "#c9c8c3"
import glob  # noqa: E402

# serif fonts, to match the paper's Times: Latin, Cyrillic and IPA in Times New Roman, Katakana (with the small ro of
# Ainu orthography) in Hiragino Mincho, Hangul in Nanum Myeongjo (macOS font paths)
TIMES = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
KANA = "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc"
HANGUL = (glob.glob("/System/Library/AssetsV2/*/*/AssetData/NanumMyeongjo.ttc")
          or ["/System/Library/Fonts/AppleSDGothicNeo.ttc"])[0]

BLOCKS = [
    ("(a) Tsez", {
        "script": ["Нелъарно", "махшел", "бетихоси."], "script_font": "times",
        "translit": ["nełarno", "maxšel", "betixosi"],
        "gloss": ["DEM1.IISG.OBL-LAT-TOP", "skill", "III-want-PRS.PRT"],
        "trans": "‘And that requires skill.’",
        "models": [("Standard", [("DEM2.IIPL.OBL-POSS.ESS", 0), ("skill", 1), ("be-PST.UNW", 0)]),
                   ("+Word-by-word", [("DEM1.IISG.OBL-LAT-TOP", 1), ("skill", 1), ("III-want-PRS.PRT", 1)])]}),
    ("(b) Ainu", {
        "script": ["セコㇿ", "エチ=", "オナ", "ハウェアン."], "script_font": "kana",
        "translit": ["sekor", "eci=", "ona", "hawean"],
        "gloss": ["QUOT", "2PL.(A)=", "father.POSS", "voice-POSS-exist.SG"],
        "trans": "‘[listening to what] your father said,’",
        "models": [("Standard", [("QUOT", 1), ("4.(A)=", 0), ("father.POSS", 1), ("voice-POSS-exist.SG", 1)])]}),
    ("(c) Jejueo", {
        "script": ["병완더레", "들어가젠", "", "허난,"], "joined": (1, 2), "script_font": "hangul",
        "translit": ["pʲəŋwantəle", "tɨlə", "katɕen", "hənan"],
        "gloss": ["hospital-DIR", "enter", "go-VOL-QUOT.REAL", "do-CVB.RS"],
        "trans": "‘So when I wanted to step into the hospital,’",
        "models": [("Standard", [("illness-COMP", 0), ("step", 0), ("into-CVB.SEQ.REAL", 0), ("1SG-ADD …", 0)]),
                   ("+Similar", [("hospital-DIR", 1), ("step-CVB.SEQ.REAL", 0), ("go-VOL-QUOT.REAL", 1),
                           ("do-CVB.RS", 1)])]}),
]


def main():
    from matplotlib.patches import FancyBboxPatch
    size = 6.75
    fp = font_manager.FontProperties(fname=TIMES, size=size)
    fpi = font_manager.FontProperties(fname=TIMES, size=size, style="italic")
    fpb = font_manager.FontProperties(fname="/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                                      size=size + 0.6)
    fl = font_manager.FontProperties(fname=TIMES, size=size - 1.0)  # row labels
    fm_ = font_manager.FontProperties(fname="/Library/Fonts/Arial Unicode.ttf", size=size - 1.2)  # check marks
    fonts = {"times": fp, "kana": font_manager.FontProperties(fname=KANA, size=size - 0.6),
             "hangul": font_manager.FontProperties(fname=HANGUL, size=size - 0.3)}
    plt.rcParams.update({"pdf.fonttype": 42})
    W, LINE, GAP, GUT, PAD = 6.3, 0.118, 0.08, 0.05, 0.025
    CARD, OK_BG, BAD_BG, BAD_INK = "#f4f3ef", "#e3f1e8", "#fbe3d6", "#a8430f"
    heights = [LINE * (1 + 4 + len(blk["models"])) + 0.07 for _, blk in BLOCKS]
    half = (W - GAP) / 2
    row1 = max(heights[0], heights[1])
    wc = 4.02  # (c) needs this width for its aligned columns; (d) takes the rest of the row
    wa = 3.3  # (a) is wider than (b)
    place = [(0, 0.01, wa, row1), (wa + GAP, 0.01, W - wa - GAP, row1), (0, 0.01 + row1 + GAP, wc, heights[2])]
    dbox = (wc + GAP, 0.01 + row1 + GAP, W - wc - GAP, heights[2])
    H = row1 + GAP + heights[2] + 0.02
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    r = fig.canvas.get_renderer()

    def width(t, prop):
        tx = ax.text(0, 0, t, fontproperties=prop); bb = tx.get_window_extent(renderer=r); tx.remove()
        return bb.width / fig.dpi

    def label(y, t):
        ax.text(LX + 0.07, y, t, fontproperties=fl, color=MUTED, va="center")

    def pill(x, y, t, ok):
        w = width(t, fp if ok else fpi) + 2 * PAD + (0 if ok else 0.075)
        ax.add_patch(FancyBboxPatch((x - PAD, y - LINE * 0.42), w, LINE * 0.84,
                                    boxstyle="round,pad=0,rounding_size=0.025", fc=OK_BG if ok else BAD_BG,
                                    ec="none"))
        ax.text(x, y, t, fontproperties=fp if ok else fpi, color=INK if ok else BAD_INK, va="center")
        if not ok:  # wrong words: orange, italic and a cross (not colour alone)
            ax.text(x + w - 2 * PAD + 0.01, y, "✗", fontproperties=fm_, color=BAD_INK, ha="right", va="center")
        return w

    for (title, b), (cx, y0, cwid, hgt) in zip(BLOCKS, place):
        LX = cx
        ax.add_patch(FancyBboxPatch((cx, y0), cwid, hgt, boxstyle="round,pad=0,rounding_size=0.05", fc=CARD,
                                    ec="none"))
        y = y0 + 0.035 + LINE / 2
        ax.text(cx + 0.07, y, title, fontproperties=fpb, color=INK, va="center"); y += LINE
        X0 = 0.07 + max(width(t, fl) for t in ["Translit."] + [n for n, _ in b["models"]]) + 0.09
        sf = fonts[b["script_font"]]
        ncol = len(b["gloss"])
        aligned = [len(words) >= ncol for _, words in b["models"]]  # extra words run on after the last column
        cells = [[(b["translit"][i], fpi, 0), (b["gloss"][i], fp, 0)] for i in range(ncol)]
        for i in range(ncol):  # a written word spanning two columns does not set the first column's width
            if not ("joined" in b and i == b["joined"][0]):
                cells[i].append((b["script"][i], sf, 0))
        for (_, words), al in zip(b["models"], aligned):
            if al:
                for i in range(ncol):
                    cells[i].append((words[i][0], fp if words[i][1] else fpi, 2 * PAD + (0 if words[i][1] else 0.075)))
        cw = [max(width(t, f) + extra for t, f, extra in c) for c in cells]
        xs = [cx + X0 + sum(cw[:i]) + GUT * i for i in range(ncol)]
        label(y, "Script")
        for x, t in zip(xs, b["script"]):
            ax.text(x, y, t, fontproperties=sf, color=INK, va="center")
        if "joined" in b:  # one written word glossed as two words: a bracket over both gloss columns
            i, j = b["joined"]
            x1, x2, yb = xs[i], xs[j] + max(width(b["gloss"][j], fp), width(b["translit"][j], fpi)), y + 0.05
            ax.plot([x1, x1, x2, x2], [yb + 0.022, yb, yb, yb + 0.022], color=MUTED, lw=0.45)
            ax.text(xs[i] + width(b["script"][i], sf) + 0.08, y, "one written word, two glossed words",
                    fontproperties=fl, color=MUTED, va="center")
        y += LINE
        label(y, "Translit.")
        for x, t in zip(xs, b["translit"]):
            ax.text(x, y, t, fontproperties=fpi, color=INK, va="center")
        y += LINE
        label(y, "Gloss")
        for x, t in zip(xs, b["gloss"]):
            ax.text(x, y, t, fontproperties=fp, color=INK, va="center")
        y += LINE
        ax.text(cx + X0, y, b["trans"], fontproperties=fp, color=MUTED, va="center"); y += LINE
        for (name, words), al in zip(b["models"], aligned):
            label(y, name)
            x = cx + X0
            for i, (t, ok) in enumerate(words):
                xx = xs[i] if (al and i < ncol) else x
                x = xx + pill(xx, y, t, ok) + 0.03
            y += LINE
    # (d) Jejueo spelling: the same word written two ways (test vs training); E2 sees "not in the training data",
    # E4 sees the training spelling as a similar word. Hints and outputs from the test prompt and predictions.
    cx, y0, cwid, hgt = dbox
    LX = cx
    ax.add_patch(FancyBboxPatch((cx, y0), cwid, hgt, boxstyle="round,pad=0,rounding_size=0.05", fc=CARD, ec="none"))
    y = y0 + 0.035 + LINE / 2
    ax.text(cx + 0.07, y, "(d) Jejueo: one word, two spellings", fontproperties=fpb, color=INK, va="center")
    y += LINE
    hf = fonts["hangul"]
    xd = cx + 0.07 + width("Training", fl) + 0.09
    for lab, hangul in (("Test", "이시난"), ("Training", "잇이난")):
        label(y, lab)
        ax.text(xd, y, hangul, fontproperties=hf, color=INK, va="center")
        ax.text(xd + 0.42, y, "isʰinan", fontproperties=fpi, color=INK, va="center")
        y += LINE
    label(y, "Gloss"); ax.text(xd, y, "EXIST-EPN-CVB.RS", fontproperties=fp, color=INK, va="center"); y += LINE
    ax.text(xd, y, "hint for the test word  →  gloss", fontproperties=fp, color=MUTED, va="center")
    y += LINE
    label(y, "+Hints"); ax.text(xd, y, "unseen", fontproperties=fpi, color=INK, va="center")
    ax.text(xd + 0.68, y, "→", fontproperties=fp, color=MUTED, va="center")
    pill(xd + 0.86, y, "now-TOP-right", False); y += LINE
    label(y, "+Similar"); ax.text(xd, y, "similar:", fontproperties=fpi, color=INK, va="center")
    ax.text(xd + 0.36, y, "잇이난", fontproperties=hf, color=INK, va="center")
    ax.text(xd + 0.68, y, "→", fontproperties=fp, color=MUTED, va="center")
    pill(xd + 0.86, y, "EXIST-EPN-CVB.RS", True)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_examples.{ext}", dpi=300)
    print("Wrote", HERE / "fig_examples.pdf", f"({W} x {H:.2f} in)")


if __name__ == "__main__":
    main()
