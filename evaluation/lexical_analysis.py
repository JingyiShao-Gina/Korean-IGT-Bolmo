"""Is the lexicon the bottleneck? Three word-level analyses of saved predictions (no GPU; diagnostic only).

Builds on evaluation/word_diagnosis.py (same rows, dictionary, word alignment and leave-out rule) and asks:
1. Lexical vs grammatical morphemes. Each gold morpheme is grammatical if it is a tag (capitals, digits and
   tag punctuation only: ERG, GEN1, PFV.CVB, II, 3SG) and lexical otherwise (see, girl, the.most, Bilqisdi).
   Accuracy of each type, within words, for the dictionary, the model at the same word position, and the model
   after word alignment (edit distance over gloss words, so a missing or extra word does not shift the rest;
   uses the gold answer, so it is a diagnostic).
2. Frequency. Words grouped by how often their input word occurs in the aligned training rows (0 = unseen,
   1, 2-4, 5-19, 20+); word accuracy of the dictionary and the model in each group.
3. Error types of the model on SEEN words (after word alignment): correct; missing; lexical part right but a
   grammatical morpheme wrong; lexical part wrong with a gloss this word HAS in training (a sense/ambiguity
   error); lexical part wrong with a gloss this word never has in training.

Only rows whose input has as many words as the gold gloss are used (each gold word then has an input word), as in
word_diagnosis.py. For training rows the dictionary leaves out the row's own group, so `seen` means seen
elsewhere in training.

Usage (repository root):
    python evaluation/lexical_analysis.py            # multi 3-shot (loss-selected): test + 200-row train sample
    python evaluation/lexical_analysis.py <csv> ...  # other prediction files (language and split from the name)
Writes results/evaluation/lexical_by_type.csv, lexical_by_frequency.csv, lexical_errors.csv (default files).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import word_diagnosis as wd  # noqa: E402

lx, af, pd, ROOT = wd.lx, wd.af, wd.pd, wd.ROOT
TAG = re.compile(r"[A-Z0-9][A-Z0-9.:/_\[\]()]*")
BUCKETS = ((0, 0, "0 (unseen)"), (1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 10 ** 9, "20+"))
DIAG = "results/multilingual/bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_s42/diagnostics/loss-selected_step2049"
ERRORS = ("correct", "missing word", "lexical right, grammatical wrong",
          "lexical wrong, a gloss this word has in training", "lexical wrong, a gloss this word never has in training")


def split_morphemes(w: str) -> list[str]:
    return [m for m in wd.SPLIT.split(w) if m]


def is_grammatical(m: str) -> bool:
    return bool(TAG.fullmatch(m))


def parts(w: str) -> tuple[list[str], list[str]]:
    """(lexical morphemes, grammatical morphemes) of a gloss word, case-folded, in order."""
    ms = split_morphemes(w)
    return [m.casefold() for m in ms if not is_grammatical(m)], [m.casefold() for m in ms if is_grammatical(m)]


def by_type(pred: str | None, gold: str) -> Counter:
    """Gold morphemes of each type predicted at their position within the word (as word_diagnosis.in_word)."""
    p, c = [m.casefold() for m in split_morphemes(pred or "")], Counter()
    for k, m in enumerate(split_morphemes(gold)):
        t = "grammatical" if is_grammatical(m) else "lexical"
        c[f"{t}_n"] += 1
        c[f"{t}_ok"] += k < len(p) and p[k] == m.casefold()
    return c


def training_glosses(dic: wd.Dictionary, word: str, row: dict) -> Counter:
    """Gloss counts of an input word in training, without the row's own group if it is a training row
    (the counts behind wd.Dictionary.lookup)."""
    c = Counter(dic.total.get(word, {}))
    if af.row_key(row) in dic.train_keys:
        c.subtract(dic.by_group.get(af.group_of(row["id"]), {}).get(word, {}))
        c = +c
    return c


def bucket(n: int) -> str:
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def error_type(pred: str | None, gold: str, seen_glosses: Counter) -> str:
    if pred is None:
        return "missing word"
    if pred.casefold() == gold.casefold():
        return "correct"
    (pl, _), (gl, _) = parts(pred), parts(gold)
    if pl == gl:
        return "lexical right, grammatical wrong"
    known = {g.casefold() for g in seen_glosses}
    return ERRORS[3] if pred.casefold() in known else ERRORS[4]


def analyse(lang: str, f: Path, dic: wd.Dictionary) -> tuple[list[dict], list[dict], list[dict]]:
    df = lx.stopped(lang, "all_in_one", f)
    split = wd.split_of(f)
    typ = {(g, n): Counter() for g in ("seen", "unseen", "all") for n in ("dictionary", "model", "model_aligned")}
    freq = {b[2]: Counter() for b in BUCKETS}
    err = Counter()
    for rid, text, pg, gg in zip(df.id, df.text, df.pred_gloss, df.gold_gloss):
        iw, gw, pw = lx.input_words(text), lx.gloss_words(lang, gg), lx.gloss_words(lang, pg)
        if len(iw) != len(gw):
            continue
        matched = {gi: pj for op, gi, pj in wd.align(pw, gw) if op in "MS"}
        row = {"id": rid, "text": text}
        for i, g in enumerate(gw):
            seen = training_glosses(dic, iw[i], row)
            d = wd.af.top(seen, 1)[0][0] if seen else None
            grp = "seen" if seen else "unseen"
            preds = {"dictionary": d, "model": pw[i] if i < len(pw) else None,
                     "model_aligned": pw[matched[i]] if i in matched else None}
            for name, p in preds.items():
                c = by_type(p, g)
                typ[(grp, name)].update(c)
                typ[("all", name)].update(c)
            fb = freq[bucket(sum(seen.values()))]
            fb["words"] += 1
            fb["distinct_glosses"] += len(seen)
            for name, p in preds.items():
                fb[name] += p is not None and p.casefold() == g.casefold()
            if seen:
                err[error_type(preds["model_aligned"], g, seen)] += 1
    t_rows = []
    for (grp, name), c in typ.items():
        t_rows.append({"language": lang, "split": split, "group": grp, "predictor": name,
                       "lexical_morphemes": c["lexical_n"], "grammatical_morphemes": c["grammatical_n"],
                       "lexical_acc": c["lexical_ok"] / c["lexical_n"] if c["lexical_n"] else None,
                       "grammatical_acc": c["grammatical_ok"] / c["grammatical_n"] if c["grammatical_n"] else None})
    f_rows = [{"language": lang, "split": split, "training_occurrences": b, "gold_words": c["words"],
               "mean_distinct_training_glosses": c["distinct_glosses"] / c["words"] if c["words"] else None,
               **{f"{n}_word_acc": c[n] / c["words"] if c["words"] else None
                  for n in ("dictionary", "model", "model_aligned")}}
              for b, c in freq.items()]
    n = sum(err.values())
    e_rows = [{"language": lang, "split": split, "seen_words": n, **{k: err[k] / n if n else None for k in ERRORS}}]
    return t_rows, f_rows, e_rows


def default_files() -> list[Path]:
    return wd.default_files() + sorted((ROOT / DIAG).glob("*_train200.csv"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--out-prefix", type=Path, default=None, help="default: results/evaluation/lexical (default files)")
    args = ap.parse_args(argv)
    files = args.files or default_files()
    prefix = args.out_prefix or (ROOT / "results/evaluation/lexical" if not args.files else None)
    dicts, T, F, E = {}, [], [], []
    for f in files:
        lang = wd.lang_of(f)
        if lang not in dicts:
            dicts[lang] = wd.Dictionary(lang, lx.load(lang, "train"))
        t, fr, e = analyse(lang, f, dicts[lang])
        T += t
        F += fr
        E += e
    T, F, E = pd.DataFrame(T), pd.DataFrame(F), pd.DataFrame(E)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False), F.round(3).to_string(index=False), E.round(3).to_string(index=False),
          sep="\n\n")
    if prefix:
        for name, d in (("by_type", T), ("by_frequency", F), ("errors", E)):
            d.to_csv(f"{prefix}_{name}.csv", index=False, float_format="%.4f")
        print("Wrote", f"{prefix}_by_type.csv, {prefix}_by_frequency.csv, {prefix}_errors.csv")
    return T, F, E


if __name__ == "__main__":
    main()
