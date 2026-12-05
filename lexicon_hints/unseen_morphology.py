"""Do the models generalise grammatical morphemes to words they have never seen? CPU analysis (6 Dec).

python lexicon_hints/unseen_morphology.py  ->  results/lexicon_hints/unseen_morphology.txt

Word-level, on test sentences whose input and gold gloss have the same number of words (as in headroom.py).
A gold word is *unseen* when its input word never occurs in an aligned training row. Each gloss morpheme is
*lexical* when it contains a lowercase letter (`house`, `be`, `now_lets`) and *grammatical* otherwise
(`PL`, `PST.UNW`, `IV`, `1SG`). For each run and each unseen word with at least one grammatical morpheme:
- word right: the whole gloss word matches;
- lexical right: its lexical morphemes match (as a sequence);
- grammar right: its grammatical morphemes match (as a sequence, lexical ones removed);
- grammatical morpheme recall: share of gold grammatical morphemes found in the predicted word (multiset);
- novel: the predicted gloss word never occurs as a gloss word in training (a new combination, not a copy).
Reference: the composition rule of headroom.py (stem from the longest-prefix training word, the rest from the
longest-suffix one) and a frequency baseline (the most frequent grammatical sequence of training words).
Comparisons are case-insensitive. Diagnostic only.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "lexicon_hints"))
import lexicon_baseline as lx  # noqa: E402
from headroom import Lexicon, word_morphemes  # noqa: E402

LH = ROOT / "results/lexicon_hints"
RUNS = {
    "tsez": [("Standard", ROOT / "results/lora/tsez/bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_s42"),
             ("+Capacity", LH / "tsez/bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_alllinear_s42"),
             ("+Hints", LH / "tsez/bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_s42"),
             ("+Word-by-word", LH / "tsez/bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_aligned-tsez_s42")],
    "jejueo": [("Standard", ROOT / "results/lora/jejueo/bolmo-1b_jejueo_all_in_one_r16_lr2e-4_train3shotret_s42"),
               ("+Capacity", LH / "jejueo/bolmo-1b_jejueo_all_in_one_r16_lr2e-4_train3shotret_alllinear_s42"),
               ("+Hints", LH / "jejueo/bolmo-1b_jejueo_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_s42"),
               ("+Similar", LH / "jejueo/bolmo-1b_jejueo_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_similar_s42")],
}


def parts(g: str | None) -> tuple[list[str], list[str]]:
    ms = word_morphemes(g or "")
    lexical = [m.casefold() for m in ms if any(c.islower() for c in m)]
    return lexical, [m.casefold() for m in ms if not any(c.islower() for c in m)]


def score(pred: str | None, gold: str, train_glosses: set[str], c: Counter, tag: str) -> None:
    pl, pg = parts(pred)
    gl, gg = parts(gold)
    c[f"{tag} n"] += 1
    c[f"{tag} word"] += (pred or "").casefold() == gold.casefold()
    c[f"{tag} lexical"] += pl == gl
    c[f"{tag} grammar"] += pg == gg
    c[f"{tag} grammar, lexical wrong"] += pg == gg and pl != gl
    c[f"{tag} lexical wrong"] += pl != gl
    c[f"{tag} gram found"] += sum((Counter(pg) & Counter(gg)).values())
    c[f"{tag} gram total"] += len(gg)
    novel = pred is not None and pred.casefold() not in train_glosses
    c[f"{tag} novel"] += novel
    c[f"{tag} novel, grammar right"] += novel and pg == gg
    c[f"{tag} grammar right"] += pg == gg


def analyse(lang: str) -> list[str]:
    lex = Lexicon(lang)
    train_glosses = {g.casefold() for cnt in lex.counts.values() for g in cnt}
    freq_gram = Counter()
    for cnt in lex.counts.values():
        for g, k in cnt.items():
            freq_gram[tuple(parts(g)[1])] += k
    gold_words, c = [], Counter()
    lines = [f"== {lang}"]
    for name, run in RUNS[lang]:
        f = next((run / "predictions").glob("*loss-selected_*3shot_test.csv"))
        d = lx.stopped(lang, "all_in_one", f)
        for _, r in d.iterrows():
            ws, gg, pg = lx.input_words(r.text), lx.gloss_words(lang, r.gold_gloss), lx.gloss_words(lang, r.pred_gloss)
            if len(ws) != len(gg):
                continue
            for i, (w, g) in enumerate(zip(ws, gg)):
                if w in lex.counts or not parts(g)[1]:
                    continue
                score(pg[i] if i < len(pg) else None, g, train_glosses, c, name)
                if name == RUNS[lang][0][0]:
                    gold_words.append((w, g))
        lines.append(f"   file {name}: {f.relative_to(ROOT)}")
    for w, g in gold_words:
        score(lex.compose(w), g, train_glosses, c, "rule (reference)")
        top = freq_gram.most_common(1)[0][0]
        c["frequency baseline n"] += 1
        c["frequency baseline grammar"] += list(top) == parts(g)[1]
    lines.append(f"   unseen gold words with a grammatical morpheme: {len(gold_words)}; "
                 f"most frequent training grammar sequence: {'-'.join(freq_gram.most_common(1)[0][0]) or '(none)'} "
                 f"-> grammar right {100 * c['frequency baseline grammar'] / c['frequency baseline n']:.1f}%")
    hdr = f"   {'system':18s}{'word':>7s}{'lexical':>9s}{'grammar':>9s}{'gram.rec':>9s}{'gram|lex wrong':>16s}{'novel':>7s}{'novel&gram':>11s}"
    lines.append(hdr)
    for name in [n for n, _ in RUNS[lang]] + ["rule (reference)"]:
        n = c[f"{name} n"]
        lw = c[f"{name} lexical wrong"]
        lines.append(f"   {name:18s}{100 * c[f'{name} word'] / n:7.1f}{100 * c[f'{name} lexical'] / n:9.1f}"
                     f"{100 * c[f'{name} grammar'] / n:9.1f}{100 * c[f'{name} gram found'] / c[f'{name} gram total']:9.1f}"
                     f"{(100 * c[f'{name} grammar, lexical wrong'] / lw if lw else 0):16.1f}"
                     f"{100 * c[f'{name} novel'] / n:7.1f}{100 * c[f'{name} novel, grammar right'] / n:11.1f}")
    return lines


def main() -> None:
    lines = [__doc__.strip().splitlines()[0], "",
             "columns (% of unseen gold words with a grammatical morpheme): word right, lexical morphemes right,",
             "grammatical sequence right, grammatical morpheme recall, grammar right among words whose lexical part",
             "is wrong, prediction is a novel gloss word (not in training), novel and grammar right", ""]
    for lang in RUNS:
        lines += analyse(lang) + [""]
    out = LH / "unseen_morphology.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
