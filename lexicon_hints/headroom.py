"""Where does E2 still lose accuracy, and what could recover it? CPU analysis of E2's test predictions (5 Dec).

python lexicon_hints/headroom.py  ->  results/lexicon_hints/headroom.txt

1. Word count. Morpheme accuracy compares the gloss morphemes of a sentence by position, so one missing or extra
   gloss word shifts every later morpheme. We count the sentences whose predicted gloss has a different number of
   words than the gold, and score the same predictions word by word (morphemes compared within each word pair),
   which removes the shift: an estimate of what a word-by-word answer (--answer words, E4) can recover.
2. Seen words (input word occurs in an aligned training row): E2, the dictionary (most frequent training gloss),
   and how often the gold gloss is among the word's training analyses.
3. Unseen words: a composition rule. The training word with the longest common prefix gives the stem (first
   morpheme of its most frequent gloss), the one with the longest common suffix gives the rest of the gloss.
   Prefixes and suffixes are compared on Hangul decomposed into jamo (a stem-suffix boundary can fall inside a
   syllable), on characters otherwise. Minimum prefix: 2 characters (Tsez), 3 jamo (Jejueo).
4. Post-processing E2 with the dictionary (seen words) and the rule (unseen words), and oracles that replace seen or
   unseen words by the gold gloss (upper bounds of each part). 'Constrained' keeps the model's gloss of a seen word
   when it is one of that word's training analyses and replaces it by the dictionary's only otherwise. Paired
   bootstrap (10,000, seed 42) of the post-edited systems against E2 and against E2 + dictionary.
Word-level numbers use the sentences whose input and gold gloss have the same number of words. Diagnostic only.
"""
from __future__ import annotations

import sys
import unicodedata

import numpy as np
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
import lexicon_baseline as lx  # noqa: E402
from metrics import MORPHEME_BOUNDARY, morphemes, positional_correct  # noqa: E402

E2 = {lang: ROOT / f"results/lexicon_hints/{lang}/bolmo-1b_{lang}_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_s42"
      for lang in ("tsez", "jejueo")}
MIN_PREFIX = {"tsez": 2, "jejueo": 3}


def jamo(w: str) -> str:
    return "".join(unicodedata.normalize("NFD", c) if "가" <= c <= "힣" else c for c in w)


def split(g: str) -> tuple[str, str]:
    """(stem, rest): the gloss word up to its first morpheme boundary, and the rest with its boundaries."""
    m = MORPHEME_BOUNDARY.search(g)
    return (g, "") if not m else (g[:m.start()], g[m.start():])


def common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def word_morphemes(w: str) -> list[str]:
    return [m for m in MORPHEME_BOUNDARY.split(w) if m]


class Lexicon:
    def __init__(self, lang: str):
        self.counts: dict[str, Counter] = defaultdict(Counter)
        for r in lx.load(lang, "train"):
            ws, gs = lx.input_words(r.get("text") or ""), lx.gloss_words(lang, r.get("glosses") or "")
            if ws and len(ws) == len(gs):
                for w, g in zip(ws, gs):
                    self.counts[w][g] += 1
        self.top = {w: c.most_common(1)[0][0] for w, c in self.counts.items()}
        form = jamo if lang == "jejueo" else (lambda w: w)
        self.form, self.min_prefix = form, MIN_PREFIX[lang]
        self.fwd = {w: form(w) for w in self.counts}
        self.rev = {w: f[::-1] for w, f in self.fwd.items()}

    def compose(self, w: str) -> str | None:
        f = self.form(w)
        pre = max(self.fwd, key=lambda t: (common_prefix(f, self.fwd[t]), t))
        if common_prefix(f, self.fwd[pre]) < self.min_prefix:
            return None
        suf = max(self.rev, key=lambda t: (common_prefix(f[::-1], self.rev[t]), t))
        rest = split(self.top[suf])[1] if common_prefix(f[::-1], self.rev[suf]) >= 1 else ""
        return split(self.top[pre])[0] + rest


def analyse(lang: str) -> list[str]:
    f = next((E2[lang] / "predictions").glob("*_test.csv"))
    d = lx.stopped(lang, "all_in_one", f)
    lex = Lexicon(lang)
    systems = ["E2", "E2 + dictionary (seen)", "E2 + rule (unseen)", "E2 + dictionary + rule",
               "E2 + constrained (seen)", "E2 + constrained + rule",
               "oracle: gold on seen words", "oracle: gold on unseen words"]
    out = {k: [] for k in systems}
    n = Counter()
    acc = defaultdict(Counter)
    for _, r in d.iterrows():
        ws, gg, pg = (lx.input_words(r.text), lx.gloss_words(lang, r.gold_gloss), lx.gloss_words(lang, r.pred_gloss))
        gm, pm = morphemes(" ".join(gg)), morphemes(" ".join(pg))
        n["sentences"] += 1
        n["input = gold words"] += len(ws) == len(gg)
        n["pred = gold words"] += len(pg) == len(gg)
        n["gold morphemes"] += len(gm)
        n["positional correct"] += positional_correct(pm, gm)
        n["word-by-word correct"] += sum(positional_correct(word_morphemes(p), word_morphemes(g)) for p, g in zip(pg, gg))
        aligned = len(ws) == len(gg)
        sent = {k: list(pg) + [lx.UNKNOWN] * max(0, len(ws) - len(pg)) for k in systems}
        for i, w in enumerate(ws):
            g = gg[i] if aligned else None
            p = pg[i] if i < len(pg) else lx.UNKNOWN
            if w in lex.counts:
                sent["E2 + dictionary (seen)"][i] = sent["E2 + dictionary + rule"][i] = lex.top[w]
                if p not in lex.counts[w]:
                    sent["E2 + constrained (seen)"][i] = sent["E2 + constrained + rule"][i] = lex.top[w]
                if g:
                    sent["oracle: gold on seen words"][i] = g
                    a = acc["seen"]
                    a["n"] += 1
                    a["E2"] += p == g
                    a["dictionary"] += lex.top[w] == g
                    a["gold among training analyses"] += g in lex.counts[w]
                    a["E2 output is a training analysis"] += p in lex.counts[w]
            else:
                c = lex.compose(w)
                if c:
                    sent["E2 + rule (unseen)"][i] = sent["E2 + dictionary + rule"][i] = c
                    sent["E2 + constrained + rule"][i] = c
                if g:
                    sent["oracle: gold on unseen words"][i] = g
                    a = acc["unseen, rule applies" if c else "unseen, no prefix match"]
                    a["n"] += 1
                    a["E2"] += p == g
                    a["E2 stem"] += split(p)[0] == split(g)[0]
                    if c:
                        a["rule"] += c == g
                        a["rule stem"] += split(c)[0] == split(g)[0]
                        a["rule rest"] += split(c)[1] == split(g)[1]
        for k in systems:
            out[k].append(" ".join(sent[k][:max(len(ws), len(pg))]))
    lines = [f"== {lang} (E2 test predictions: {f.name})",
             f"sentences {n['sentences']}; input and gold have the same number of words: {n['input = gold words']}; "
             f"E2 gloss has the gold number of words: {n['pred = gold words']}",
             f"morphemes correct by position {n['positional correct'] / n['gold morphemes'] * 100:.1f}; "
             f"word by word {n['word-by-word correct'] / n['gold morphemes'] * 100:.1f} (same counting for both; the "
             f"official score below may differ by rounding of joined affixes)"]
    for k, a in acc.items():
        lines.append(f"[{k}] n={a['n']}: " + ", ".join(f"{m} {v / a['n'] * 100:.1f}" for m, v in a.items() if m != "n"))
    lines.append("system (morpheme accuracy, word accuracy):")
    for k in systems:
        s = lx.score(lang, d.assign(pred_gloss=out[k]))
        lines.append(f"  {k:32s} {s['gloss_morpheme_accuracy'] * 100:5.1f} {s['gloss_word_accuracy'] * 100:5.1f}")
    rng = np.random.default_rng(42)
    per = {k: lx.per_sentence(lang, out[k], d.gold_gloss) for k in systems}
    for a, b in (("E2 + constrained + rule", "E2"), ("E2 + constrained (seen)", "E2"),
                 ("E2 + constrained (seen)", "E2 + dictionary (seen)"), ("E2 + rule (unseen)", "E2")):
        r = lx.bootstrap(per[a], per[b], rng)
        lines.append(f"  {a} - {b}: {r['diff'] * 100:+.1f} [{r['ci_low'] * 100:+.1f}, {r['ci_high'] * 100:+.1f}]")
    return lines


def main() -> None:
    lines = [l for lang in E2 for l in analyse(lang) + [""]]
    out = ROOT / "results/lexicon_hints/headroom.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
