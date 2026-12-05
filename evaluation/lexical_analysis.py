"""Is word-level gloss knowledge the bottleneck? Word-level analyses of saved predictions (no GPU; diagnostic).

Builds on evaluation/word_diagnosis.py (same rows, dictionary, word alignment and leave-out rule) and asks:
1. Lexical vs grammatical morphemes. Each gold morpheme is grammatical if it is a tag (capitals, digits and
   tag punctuation only: ERG, GEN1, PFV.CVB, II, 3SG) and lexical otherwise (see, girl, the.most, Bilqisdi).
   Accuracy of each type, within words, for the dictionary, the model at the same word position, and the model
   after word alignment (edit distance over gloss words, so a missing or extra word does not shift the rest;
   uses the gold answer, so it is a diagnostic).
2. Frequency. Words grouped by how often their input word occurs in the aligned training rows (0 = unseen,
   1, 2-4, 5-19, 20+, and all seen); word accuracy of the dictionary and the model in each group.
3. Error types of the model on SEEN words (after word alignment): correct; missing; lexical part right but a
   grammatical morpheme wrong; lexical part wrong with a gloss this word HAS in training (a sense/ambiguity
   error); lexical part wrong with a gloss this word never has in training.
4. Comparisons (paired bootstrap over sentences, evaluation/bootstrap_ci.py: 10,000 draws, seed 42): model vs
   dictionary on seen words, and multilingual vs monolingual 3-shot on the same test sentences (where does the
   multilingual gain come from?).
Every ratio gets a 95% bootstrap interval over sentences.

Only rows whose input has as many words as the gold gloss are used (each gold word then has an input word), as in
word_diagnosis.py. For training rows the dictionary leaves out the row's own group, so `seen` means seen
elsewhere in training.

Usage (repository root):
    python evaluation/lexical_analysis.py            # multi and mono 3-shot test (loss-selected) + multi train sample
    python evaluation/lexical_analysis.py <csv> ...  # other prediction files (language and split from the name)
Writes results/evaluation/lexical_by_type.csv, lexical_by_frequency.csv, lexical_errors.csv,
lexical_comparisons.csv (default files).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import word_diagnosis as wd  # noqa: E402
import bootstrap_ci as bc  # noqa: E402

lx, af, pd, ROOT = wd.lx, wd.af, wd.pd, wd.ROOT
TAG = re.compile(r"[A-Z0-9][A-Z0-9.:/_\[\]()]*")
BUCKETS = ((0, 0, "0 (unseen)"), (1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 10 ** 9, "20+"))
PREDICTORS = ("dictionary", "model", "model_aligned")
DIAG = "results/multilingual/bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_s42/diagnostics/loss-selected_step2049"
MONO = "results/lora/{lang}/bolmo-1b_{lang}_all_in_one_r16_lr2e-4_train3shotret_s42/predictions"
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


def row_counts(lang: str, f: Path, dic: wd.Dictionary) -> tuple[list[str], list[Counter]]:
    """(row ids, one Counter per sentence) of every count the ratios below are built from."""
    df = lx.stopped(lang, "all_in_one", f)
    ids, out = [], []
    for rid, text, pg, gg in zip(df.id, df.text, df.pred_gloss, df.gold_gloss):
        c = Counter()
        iw, gw, pw = lx.input_words(text), lx.gloss_words(lang, gg), lx.gloss_words(lang, pg)
        if len(iw) == len(gw):
            matched = {gi: pj for op, gi, pj in wd.align(pw, gw) if op in "MS"}
            row = {"id": rid, "text": text}
            for i, g in enumerate(gw):
                seen = training_glosses(dic, iw[i], row)
                d = af.top(seen, 1)[0][0] if seen else None
                preds = {"dictionary": d, "model": pw[i] if i < len(pw) else None,
                         "model_aligned": pw[matched[i]] if i in matched else None}
                grp = "seen" if seen else "unseen"
                for name, p in preds.items():
                    for k, v in by_type(p, g).items():
                        c[f"type|{grp}|{name}|{k}"] += v
                        c[f"type|all|{name}|{k}"] += v
                for b in (bucket(sum(seen.values())),) + (("all seen",) if seen else ()):
                    c[f"freq|{b}|words"] += 1
                    c[f"freq|{b}|distinct"] += len(seen)
                    for name, p in preds.items():
                        c[f"freq|{b}|{name}"] += p is not None and p.casefold() == g.casefold()
                if seen:
                    c[f"err|{error_type(preds['model_aligned'], g, seen)}"] += 1
        ids.append(str(rid))
        out.append(c)
    return ids, out


class Counts:
    """Sentence x count matrix with bootstrap draws over sentences (shared by the files compared)."""

    def __init__(self, rows: list[Counter], keys: list[str]):
        self.keys = {k: i for i, k in enumerate(keys)}
        self.M = np.array([[r.get(k, 0) for k in keys] for r in rows], dtype=float)

    def sums(self, W: np.ndarray) -> np.ndarray:
        return W @ self.M  # (draws, keys)

    def ratio(self, S: np.ndarray, num: str, den: list[str]) -> np.ndarray:
        d = sum(S[..., self.keys[k]] for k in den)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(d > 0, S[..., self.keys[num]] / np.where(d > 0, d, 1), np.nan)


def weights(n: int, rng) -> np.ndarray:
    draws = rng.integers(0, n, size=(bc.N_DRAWS, n))
    W = np.zeros((bc.N_DRAWS, n))
    np.add.at(W, (np.arange(bc.N_DRAWS)[:, None], draws), 1)
    return W


def ci(values: np.ndarray) -> tuple[float, float]:
    v = values[~np.isnan(values)]
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)


def ratios() -> list[tuple[str, dict, str, list[str]]]:
    """(table, labels, numerator, denominators) of every reported ratio."""
    out = []
    for grp in ("seen", "unseen", "all"):
        for name in PREDICTORS:
            for t in ("lexical", "grammatical"):
                out.append(("type", {"group": grp, "predictor": name, "morpheme_type": t},
                            f"type|{grp}|{name}|{t}_ok", [f"type|{grp}|{name}|{t}_n"]))
    for b in [x[2] for x in BUCKETS] + ["all seen"]:
        for name in PREDICTORS:
            out.append(("freq", {"training_occurrences": b, "predictor": name},
                        f"freq|{b}|{name}", [f"freq|{b}|words"]))
    for e in ERRORS:
        out.append(("err", {"error": e}, f"err|{e}", [f"err|{x}" for x in ERRORS]))
    return out


def system_of(f: Path) -> str:
    n = f.name
    kind = "multi" if "_multi_" in n or "eval1" in n else "mono"
    return f"{kind} 3-shot" + (", train sample" if wd.split_of(f) == "train" else "")


def describe(lang: str, system: str, split: str, C: Counts, W: np.ndarray) -> list[dict]:
    full, S = C.sums(np.ones((1, C.M.shape[0])))[0], C.sums(W)
    rows = []
    for table, labels, num, den in ratios():
        if num not in C.keys:
            continue
        n = sum(full[C.keys[k]] for k in den)
        lo, hi = ci(C.ratio(S, num, den))
        rows.append({"table": table, "language": lang, "system": system, "split": split, **labels, "n": int(n),
                     "value": full[C.keys[num]] / n if n else np.nan, "ci_low": lo, "ci_high": hi})
    return rows


def compare(lang: str, label: str, A: Counts, a: tuple, B: Counts, b: tuple, W: np.ndarray) -> dict:
    """a, b = (numerator, denominators) in A and B; paired over the same sentences (same W)."""
    fa, fb = A.sums(np.ones((1, A.M.shape[0])))[0], B.sums(np.ones((1, B.M.shape[0])))[0]
    va = fa[A.keys[a[0]]] / sum(fa[A.keys[k]] for k in a[1])
    vb = fb[B.keys[b[0]]] / sum(fb[B.keys[k]] for k in b[1])
    lo, hi = ci(A.ratio(A.sums(W), *a) - B.ratio(B.sums(W), *b))
    return {"language": lang, "comparison": label, "a": va, "b": vb, "a_minus_b": va - vb, "ci_low": lo,
            "ci_high": hi, "significant": not (lo <= 0 <= hi)}


def comparisons(lang: str, C: Counts, mono: Counts | None, W: np.ndarray) -> list[dict]:
    seen = ("freq|all seen|model", ["freq|all seen|words"])
    dic = ("freq|all seen|dictionary", ["freq|all seen|words"])
    out = [compare(lang, "multi: model vs dictionary, seen-word accuracy", C, seen, C, dic, W)]
    if mono is not None:
        specs = [("seen-word accuracy", seen),
                 ("unseen-word accuracy", ("freq|0 (unseen)|model", ["freq|0 (unseen)|words"])),
                 ("seen words, lexical morphemes (aligned)",
                  ("type|seen|model_aligned|lexical_ok", ["type|seen|model_aligned|lexical_n"])),
                 ("seen words, grammatical morphemes (aligned)",
                  ("type|seen|model_aligned|grammatical_ok", ["type|seen|model_aligned|grammatical_n"])),
                 ("unseen words, lexical morphemes (aligned)",
                  ("type|unseen|model_aligned|lexical_ok", ["type|unseen|model_aligned|lexical_n"])),
                 ("unseen words, grammatical morphemes (aligned)",
                  ("type|unseen|model_aligned|grammatical_ok", ["type|unseen|model_aligned|grammatical_n"])),
                 ("seen words: invented gloss (share of seen words)",
                  (f"err|{ERRORS[4]}", [f"err|{x}" for x in ERRORS])),
                 ("seen words: missing (share of seen words)", (f"err|{ERRORS[1]}", [f"err|{x}" for x in ERRORS]))]
        out += [compare(lang, f"multi vs mono: {name}", C, s, mono, s, W) for name, s in specs]
    return out


def default_files() -> list[Path]:
    multi = wd.default_files()
    mono = [next((ROOT / MONO.format(lang=lang)).glob("*_loss-selected_*_3shot_test.csv")) for lang in lx.LANGS]
    return multi + mono + sorted((ROOT / DIAG).glob("*_train200.csv"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--out-prefix", type=Path, default=None, help="default: results/evaluation/lexical (default files)")
    args = ap.parse_args(argv)
    files = args.files or default_files()
    prefix = args.out_prefix or (ROOT / "results/evaluation/lexical" if not args.files else None)
    rng = np.random.default_rng(bc.SEED)
    dicts, loaded = {}, []
    for f in files:
        lang = wd.lang_of(f)
        if lang not in dicts:
            dicts[lang] = wd.Dictionary(lang, lx.load(lang, "train"))
        ids, rows = row_counts(lang, f, dicts[lang])
        loaded.append((lang, system_of(f), wd.split_of(f), ids, rows))
    keys = sorted({k for *_, rows in loaded for r in rows for k in r})
    table, comps, draws = [], [], {}
    for lang, system, split, ids, rows in loaded:
        n = len(rows)
        W = draws.setdefault((lang, split, tuple(ids)), weights(n, rng))
        table += describe(lang, system, split, Counts(rows, keys), W)
    for lang in dicts:
        tests = {s: (ids, rows) for la, s, sp, ids, rows in loaded if la == lang and sp == "test"}
        if "multi 3-shot" not in tests:
            continue
        ids, rows = tests["multi 3-shot"]
        mono = None
        if "mono 3-shot" in tests:
            if tests["mono 3-shot"][0] != ids:
                raise SystemExit(f"{lang}: mono and multi test files hold different rows")
            mono = Counts(tests["mono 3-shot"][1], keys)
        comps += comparisons(lang, Counts(rows, keys), mono, draws[(lang, "test", tuple(ids))])
    T, K = pd.DataFrame(table), pd.DataFrame(comps)
    pd.set_option("display.width", 250)
    show = lambda d: d.drop(columns=["table"]).round(3).to_string(index=False)  # noqa: E731
    for name in ("type", "freq", "err"):
        print(show(T[T.table == name].dropna(axis=1, how="all")), "\n")
    print(K.round(3).to_string(index=False))
    if prefix:
        for name, t in (("by_type", "type"), ("by_frequency", "freq"), ("errors", "err")):
            T[T.table == t].drop(columns=["table"]).dropna(axis=1, how="all").to_csv(
                f"{prefix}_{name}.csv", index=False, float_format="%.4f")
        K.to_csv(f"{prefix}_comparisons.csv", index=False, float_format="%.4f")
        print("Wrote", f"{prefix}_by_type.csv, _by_frequency.csv, _errors.csv, _comparisons.csv")
    return T, K


if __name__ == "__main__":
    main()
