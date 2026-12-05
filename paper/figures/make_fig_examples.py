"""Figure 2: one test sentence per language in its original script, with its transliteration, gold gloss and
translation (from the test data), and the glosses of the standard model (A) and of our best run (E3 for Tsez, E4
for Jejueo; Ainu has A only), labelled Std. and Ours. Words that differ from the gold gloss are orange and italic; a model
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
                   ("Ours", [("DEM1.IISG.OBL-LAT-TOP", 1), ("skill", 1), ("III-want-PRS.PRT", 1)])]}),
    ("(b) Ainu", {
        "script": ["セコㇿ", "エチ=", "オナ", "ハウェアン."], "script_font": "kana",
        "translit": ["sekor", "eci=", "ona", "hawean"],
        "gloss": ["QUOT", "2PL.(A)=", "father.POSS", "voice-POSS-exist.SG"],
        "trans": "‘[listening to what] your father said,’",
        "models": [("Standard", [("QUOT", 1), ("4.(A)=", 0), ("father.POSS", 1), ("voice-POSS-exist.SG", 1)])]}),
    ("(c) Jejueo", {
        "script": ["병완더레", "들어", "가젠", "허난,"], "joined": (1, 2), "script_font": "hangul",
        "translit": ["pʲəŋwantəle", "tɨlə", "katɕen", "hənan"],
        "gloss": ["hospital-DIR", "enter", "go-VOL-QUOT.REAL", "do-CVB.RS"],
        "trans": "‘So when I wanted to step into the hospital,’",
        "models": [("Standard", [("illness-COMP", 0), ("step", 0), ("into-CVB.SEQ.REAL", 0), ("1SG-ADD", 0),
                          ("…", 0)]),
                   ("Ours", [("hospital-DIR", 1), ("step-CVB.SEQ.REAL", 0), ("go-VOL-QUOT.REAL", 1),
                           ("do-CVB.RS", 1)])]}),
]


def main():
    size = 6.9
    fp = font_manager.FontProperties(fname=TIMES, size=size)
    fpi = font_manager.FontProperties(fname=TIMES, size=size, style="italic")
    fpb = font_manager.FontProperties(fname=TIMES, size=size + 0.4, weight="bold")
    fonts = {"times": fp, "kana": font_manager.FontProperties(fname=KANA, size=size - 0.6),
             "hangul": font_manager.FontProperties(fname=HANGUL, size=size - 0.4)}
    plt.rcParams.update({"pdf.fonttype": 42})
    fl = font_manager.FontProperties(fname=TIMES, size=size - 0.9)  # row labels

    def label(y, t):
        ax.text(0, y, t, fontproperties=fl, color=MUTED, va="center")
    W, LINE, GAP, X0, GUT = 3.75, 0.112, 0.07, 0.52, 0.07
    n_lines = sum(1 + 3 + 1 + len(b["models"]) for _, b in BLOCKS)
    H = n_lines * LINE + (len(BLOCKS) - 1) * GAP + 0.04
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    r = fig.canvas.get_renderer()

    def width(s, prop):
        t = ax.text(0, 0, s, fontproperties=prop); bb = t.get_window_extent(renderer=r); t.remove()
        return bb.width / fig.dpi

    y = 0.07
    for title, b in BLOCKS:
        ax.text(0, y, title, fontproperties=fpb, color=INK, va="center"); y += LINE
        sf = fonts[b["script_font"]]
        ncol = len(b["gloss"])
        # a model row is aligned with the gold columns when it has as many words; otherwise it runs on
        aligned = [len(words) == ncol for _, words in b["models"]]
        cells = [[(b["translit"][i], fpi), (b["gloss"][i], fp)] for i in range(ncol)]
        for i in range(ncol):
            if "script" in b:
                cells[i].append((b["script"][i], sf))
            for (_, words), al in zip(b["models"], aligned):
                if al:
                    cells[i].append((words[i][0], fp if words[i][1] else fpi))
        cw = [max(width(t, f) for t, f in c) for c in cells]
        xs = [X0 + sum(cw[:i]) + GUT * i for i in range(ncol)]
        label(y, "Script")
        if "script_line" in b:
            ax.text(X0, y, b["script_line"], fontproperties=sf, color=INK, va="center"); y += LINE
        else:
            for x, t in zip(xs, b["script"]):
                ax.text(x, y, t, fontproperties=sf, color=INK, va="center")
            if "joined" in b:  # one written word glossed as two words: link the two halves
                i, j = b["joined"]
                ax.plot([xs[i], xs[j] + width(b["script"][j], sf)], [y + 0.042] * 2, color=MUTED, lw=0.4)
            y += LINE
        label(y, "Translit.")
        for x, t in zip(xs, b["translit"]):
            ax.text(x, y, t, fontproperties=fpi, color=INK, va="center")
        y += LINE
        label(y, "Gold gloss")
        for x, t in zip(xs, b["gloss"]):
            ax.text(x, y, t, fontproperties=fp, color=INK, va="center")
        y += LINE
        label(y, "Translation")
        ax.text(X0, y, b["trans"], fontproperties=fp, color=INK, va="center"); y += LINE
        ax.plot([0, W - 0.02], [y - LINE / 2] * 2, color=GRID, lw=0.5)  # gold above, model outputs below
        for (name, words), al in zip(b["models"], aligned):
            label(y, name)
            x = X0
            for i, (t, ok) in enumerate(words):
                xx = xs[i] if al else x
                ax.text(xx, y, t, fontproperties=fp if ok else fpi, color=INK if ok else WRONG, va="center")
                x = xx + width(t, fp if ok else fpi) + 0.07
            y += LINE
        y += GAP
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_examples.{ext}", dpi=300)
    print("Wrote", HERE / "fig_examples.pdf", f"({W} x {H:.2f} in)")


if __name__ == "__main__":
    main()
