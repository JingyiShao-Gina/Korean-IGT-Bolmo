"""Figure 2: one test sentence per language in its original script, with its transliteration, gold gloss and
translation (from the test data), and the glosses of the standard model (A) and of our best run (E3 for Tsez, E4
for Jejueo; Ainu has A only). Words that differ from the gold gloss are orange and italic.
Model outputs are copied from the test predictions (seed 42); affixes that the Ainu and Jejueo data write as
separate tokens are re-attached, as in the scoring.
    python paper/figures/make_fig_examples.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, WRONG = "#0b0b0b", "#52514e", "#c4541c"
FONT = "/Library/Fonts/Arial Unicode.ttf"  # covers Cyrillic, Katakana (incl. half-width), Hangul and IPA

BLOCKS = [
    ("(a) Tsez", {
        "script": ["Нелъарно", "махшел", "бетихоси."],
        "translit": ["nełarno", "maxšel", "betixosi"],
        "gloss": ["DEM1.IISG.OBL-LAT-TOP", "skill", "III-want-PRS.PRT"],
        "trans": "‘And that requires skill.’",
        "models": [("A", [("DEM2.IIPL.OBL-POSS.ESS", 0), ("skill", 1), ("be-PST.UNW", 0)]),
                   ("E3", [("DEM1.IISG.OBL-LAT-TOP", 1), ("skill", 1), ("III-want-PRS.PRT", 1)])]}),
    ("(b) Ainu", {
        "script": ["セコﾛ", "エチ=", "オナ", "ハウェアン."],
        "translit": ["sekor", "eci=", "ona", "hawean"],
        "gloss": ["QUOT", "2PL.(A)=", "father.POSS", "voice-POSS-exist.SG"],
        "trans": "‘[listening to what] your father said,’",
        "models": [("A", [("QUOT", 1), ("4.(A)=", 0), ("father.POSS", 1), ("voice-POSS-exist.SG", 1)])]}),
    ("(c) Jejueo", {
        "script_line": "병완더레 들어가젠 허난,",
        "translit": ["pʲəŋwantəle", "tɨlə", "katɕen", "hənan"],
        "gloss": ["hospital-DIR", "enter", "go-VOL-QUOT.REAL", "do-CVB.RS"],
        "trans": "‘So when I wanted to step into the hospital,’",
        "models": [("A", [("illness-COMP", 0), ("step", 0), ("into-CVB.SEQ.REAL", 0), ("1SG-ADD", 0),
                          ("…", 0)]),
                   ("E4", [("hospital-DIR", 1), ("step-CVB.SEQ.REAL", 0), ("go-VOL-QUOT.REAL", 1),
                           ("do-CVB.RS", 1)])]}),
]


def main():
    fp = font_manager.FontProperties(fname=FONT, size=6.2)
    fpb = font_manager.FontProperties(fname=FONT, size=6.8, weight="bold")
    plt.rcParams.update({"pdf.fonttype": 42})
    W, LINE, GAP, X0, GUT = 3.35, 0.112, 0.06, 0.24, 0.08
    n_lines = sum(1 + 3 + 1 + len(b["models"]) for _, b in BLOCKS)
    H = n_lines * LINE + (len(BLOCKS) - 1) * GAP + 0.05
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    r = fig.canvas.get_renderer()

    def width(s, prop):
        t = ax.text(0, 0, s, fontproperties=prop); bb = t.get_window_extent(renderer=r); t.remove()
        return bb.width / fig.dpi

    y = 0.08
    for title, b in BLOCKS:
        ax.text(0, y, title, fontproperties=fpb, color=INK, va="center"); y += LINE
        rows = (["script"] if "script" in b else []) + ["translit", "gloss"]
        ncol = len(b["gloss"])
        cw = [max(width(b[k][i], fp) for k in rows) for i in range(ncol)]
        xs = [X0 + sum(cw[:i]) + GUT * i for i in range(ncol)]
        if "script_line" in b:
            ax.text(X0, y, b["script_line"], fontproperties=fp, color=INK, va="center"); y += LINE
        for k in rows:
            for x, s in zip(xs, b[k]):
                ax.text(x, y, s, fontproperties=fp, color=INK, va="center",
                        style="italic" if k == "translit" else "normal")
            y += LINE
        ax.text(X0, y, b["trans"], fontproperties=fp, color=MUTED, va="center"); y += LINE
        for name, words in b["models"]:
            ax.text(0, y, name, fontproperties=fp, color=MUTED, va="center")
            x = X0
            for s, ok in words:
                ax.text(x, y, s, fontproperties=fp, color=INK if ok else WRONG, va="center",
                        style="normal" if ok else "italic")
                x += width(s, fp) + 0.05
            y += LINE
        y += GAP
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_examples.{ext}", dpi=300)
    print("Wrote", HERE / "fig_examples.pdf", f"({W} x {H:.2f} in)")


if __name__ == "__main__":
    main()
