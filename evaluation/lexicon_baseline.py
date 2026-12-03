"""Dictionary baseline, and dictionary + model, for every saved test result (no GPU, no model).

Dictionary. From the training rows whose input text has as many words as the gloss (after re-joining detached
affixes), every input word is paired with the gloss word at the same position. The dictionary maps a normalized
input word (NFC, case-folded, punctuation removed) to its most frequent gloss (ties: the first one seen in the
training data). A test sentence is glossed word by word from its input text; a word not in the dictionary gets "?".
Only the training data and the test input text are used, as in every other method.

Dictionary + model. The same, except that a word not in the dictionary takes the model's gloss word at the same
position (the model's loop-stopped answer, parsed as in rescore_loop_stop.py); "?" if the model's gloss is shorter.
The rule has no parameters. The model's transliteration is kept unchanged.

Scoring is the unified scoring of rescore_loop_stop.py (loop-stopped outputs, detached affixes re-joined,
case-insensitive), so the `model` rows equal the `loop_stop` rows of results/evaluation/unified_test_scores.csv
(checked). Every score is given for all test rows (`subset` all) and for the rows whose text does not occur in the
training data (`subset` unseen_text).

Usage (from the repository root; needs pandas, sacrebleu and the datasets of configs/zero_shot.json):
    python evaluation/lexicon_baseline.py
Writes
    results/evaluation/lexicon_test_scores.csv   dictionary (per language, test and dev), and model vs
                                                 dictionary + model for every result file
    results/evaluation/lexicon_bootstrap.csv     paired bootstrap (morpheme accuracy) for the comparisons we report
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_loop_stop as rs  # noqa: E402
import bootstrap_ci as bc  # noqa: E402
from metrics import morphemes, normalize, positional_correct, words  # noqa: E402

pd, sz, rz = rs.pd, rs.sz, rs.rz
ROOT = rs.ROOT
LANGS = rs.LANGS
UNKNOWN = "?"
MULTI_PRED = re.compile(r"_(?P<sel>loss|chrf)-selected_step(?P<step>\d+)(?:_(?P<k>\d+)shot)?_test\.csv$")
METRICS = ["gloss_morpheme_accuracy", "gloss_word_accuracy", "gloss_mer", "gloss_wer", "gloss_morpheme_bag_f1",
           "gloss_chrfpp", "transliteration_chrfpp", "transliteration_word_accuracy", "parse_failure_rate"]


# ----------------------------------------------------------------------------- dictionary

def key(word: str) -> str:
    """Normalized input word: NFC, case-folded, apostrophe variants unified, other punctuation removed."""
    w = unicodedata.normalize("NFC", word).casefold().replace("’", "'").replace("ʼ", "'")
    return re.sub(r"[^\w'ː]", "", w)


def input_words(text: str) -> list[str]:
    return [k for k in (key(w) for w in normalize(text).split()) if k]


def joins_affixes(lang: str) -> bool:
    return bool(sz.manifest_for(lang).get("gloss_affixes_detached", False))


def gloss_words(lang: str, gloss: str) -> list[str]:
    return words(sz.join_detached_affixes(gloss) if joins_affixes(lang) else gloss)


def build(rows: list[dict], lang: str) -> tuple[dict[str, str], int]:
    """word -> most frequent gloss word, from the rows whose input and gloss have the same number of words."""
    counts: dict[str, Counter] = defaultdict(Counter)
    aligned = 0
    for r in rows:
        ws, gs = input_words(r.get("text") or ""), gloss_words(lang, r.get("glosses") or "")
        if ws and len(ws) == len(gs):
            aligned += 1
            for w, g in zip(ws, gs):
                counts[w][g] += 1
    return {w: c.most_common(1)[0][0] for w, c in counts.items()}, aligned


def dictionary_gloss(lexicon: dict[str, str], text: str) -> str:
    return " ".join(lexicon.get(w, UNKNOWN) for w in input_words(text))


def hybrid_gloss(lexicon: dict[str, str], text: str, model_words: list[str]) -> str:
    out = []
    for i, w in enumerate(input_words(text)):
        out.append(lexicon[w] if w in lexicon else (model_words[i] if i < len(model_words) else UNKNOWN))
    return " ".join(out)


def coverage(lexicon: dict[str, str], texts) -> float:
    ws = [w for t in texts for w in input_words(t)]
    return sum(w in lexicon for w in ws) / max(1, len(ws))


# ----------------------------------------------------------------------------- data and scoring

def load(lang: str, split: str) -> list[dict]:
    cfg = json.loads((ROOT / "configs/zero_shot.json").read_text(encoding="utf-8"))
    return rz.load_rows(split, None, ROOT / cfg["languages"][lang]["dataset_manifest"])


def text_key(text: str) -> str:
    return re.sub(r"\W", "", unicodedata.normalize("NFC", text or "").casefold())


def stopped(lang: str, strategy: str, f: Path) -> pd.DataFrame:
    """The result file with the loop-stopped answer of every row, as rescore_loop_stop.rescore computes it."""
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    fmt = rs.answer_format(f)
    kind = "three_step" if strategy == "three_step_seg" else (rs.wf.KIND if fmt == "word" else "all_in_one")
    parsed = [rs.parse(strategy, rs.cut(raw, kind)[0], fmt) for raw in df.raw_output]
    df["pred_transliteration"] = [p[0] for p in parsed]
    df["pred_gloss"] = [p[1] for p in parsed]
    df["parse_status"] = [p[2] for p in parsed]
    return df


def score(lang: str, d: pd.DataFrame) -> dict:
    d = d.copy()
    if joins_affixes(lang):
        d["gold_gloss"] = d.gold_gloss.map(sz.join_detached_affixes)
        d["pred_gloss"] = d.pred_gloss.map(sz.join_detached_affixes)
    res = sz.score(d)
    res.pop("truncation_rate")
    return {"n": len(d), **res}


def per_sentence(lang: str, preds, golds) -> dict[str, np.ndarray]:
    """Positional-correct and gold morpheme counts per row, as bootstrap_ci.per_sentence."""
    out = {"correct": [], "gold": []}
    for p_text, g_text in zip(preds, golds):
        if joins_affixes(lang):
            p_text, g_text = sz.join_detached_affixes(p_text), sz.join_detached_affixes(g_text)
        p = [t.casefold() for t in morphemes(normalize(p_text))]
        g = [t.casefold() for t in morphemes(normalize(g_text))]
        out["correct"].append(positional_correct(p, g))
        out["gold"].append(len(g))
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def bootstrap(a: dict, b: dict, rng) -> dict:
    n = len(a["gold"])
    draws = rng.integers(0, n, size=(bc.N_DRAWS, n))
    diff = bc.acc(a, draws) - bc.acc(b, draws)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"a": bc.acc(a, np.arange(n)), "b": bc.acc(b, np.arange(n)),
            "diff": bc.acc(a, np.arange(n)) - bc.acc(b, np.arange(n)), "ci_low": lo, "ci_high": hi,
            "significant": not (lo <= 0 <= hi)}


def result_files(langs):
    """(lang, method, strategy, selection, checkpoint, file): every file of the unified table, and the
    multilingual runs (results/multilingual/<run_id>/predictions/<lang>/)."""
    yield from rs.files(langs)
    for lang in langs:
        for f in sorted((ROOT / "results/multilingual").glob(f"*/predictions/{lang}/*_test.csv")):
            m = MULTI_PRED.search(f.name)
            if m:
                run = f.parent.parent.parent.name
                method = f"multilingual LoRA ({run})" + (f" + {m['k']} retrieved examples" if m["k"] else "")
                yield lang, method, "all_in_one", m["sel"], m["step"], f


# ----------------------------------------------------------------------------- comparisons

MULTI3 = "results/multilingual/bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_s42"


def comparisons() -> list[tuple[str, str]]:
    """(language, model file) whose dictionary + model is compared with the model and with the dictionary."""
    out = []
    for lang in LANGS:
        for f in sorted((ROOT / MULTI3 / "predictions" / lang).glob("*_loss-selected_*_test.csv")):
            out.append((lang, f.relative_to(ROOT).as_posix()))
    return out


# ----------------------------------------------------------------------------- main

def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=LANGS, default=None, help="default: all three")
    ap.add_argument("--out", type=Path, default=ROOT / "results/evaluation/lexicon_test_scores.csv")
    ap.add_argument("--bootstrap-out", type=Path, default=ROOT / "results/evaluation/lexicon_bootstrap.csv")
    args = ap.parse_args(argv)
    langs = [args.lang] if args.lang else list(LANGS)

    unified = pd.read_csv(ROOT / "results/evaluation/unified_test_scores.csv")
    unified = unified[unified.rule == "loop_stop"].set_index("file")
    lexicons, train_texts, rows = {}, {}, []
    for lang in langs:
        train = load(lang, "train")
        lexicons[lang], aligned = build(train, lang)
        train_texts[lang] = {text_key(r["text"]) for r in train}
        print(f"{lang}: dictionary of {len(lexicons[lang])} words from {aligned} of {len(train)} training rows "
              f"(input and gloss with the same number of words)")
        for split in ("dev", "test"):
            ev = load(lang, split)
            d = pd.DataFrame({"text": [r["text"] for r in ev], "gold_gloss": [r["glosses"] for r in ev],
                              "gold_transliteration": [r["transcription"] for r in ev]})
            d["pred_gloss"] = [dictionary_gloss(lexicons[lang], t) for t in d.text]
            d["pred_transliteration"], d["parse_status"], d["truncated"] = "", "ok", "False"
            for subset, mask in (("all", [True] * len(d)), ("unseen_text", [text_key(t) not in train_texts[lang]
                                                                              for t in d.text])):
                res = score(lang, d[mask])
                res["transliteration_chrfpp"] = res["transliteration_word_accuracy"] = np.nan
                rows.append({"language": lang, "split": split, "system": "dictionary", "method": "dictionary",
                             "strategy": "", "selection": "", "checkpoint": "", "subset": subset, **res,
                             "dictionary_coverage": coverage(lexicons[lang], d.text[mask]), "file": ""})

    for lang, method, strategy, sel, step, f in result_files(langs):
        rel = f.relative_to(ROOT).as_posix()
        df = stopped(lang, strategy, f)
        model_words = [gloss_words(lang, g) for g in df.pred_gloss]
        hyb = df.copy()
        hyb["pred_gloss"] = [hybrid_gloss(lexicons[lang], t, w) for t, w in zip(df.text, model_words)]
        unseen = [text_key(t) not in train_texts[lang] for t in df.text]
        for system, d in (("model", df), ("dictionary + model", hyb)):
            for subset, mask in (("all", [True] * len(d)), ("unseen_text", unseen)):
                res = score(lang, d[mask])
                if system == "model" and subset == "all" and rel in unified.index:
                    ref = unified.loc[rel]
                    for c in ("gloss_morpheme_accuracy", "gloss_chrfpp", "transliteration_chrfpp"):
                        assert abs(ref[c] - res[c]) < 1e-3, (rel, c, ref[c], res[c])
                rows.append({"language": lang, "split": "test", "system": system, "method": method,
                             "strategy": strategy, "selection": sel, "checkpoint": step, "subset": subset, **res,
                             "dictionary_coverage": coverage(lexicons[lang], d.text[mask]), "file": rel})
        print(f"{lang:7s} {method[:60]:60s} {strategy:14s} model {100 * rows[-4]['gloss_morpheme_accuracy']:5.1f} "
              f"-> dictionary + model {100 * rows[-2]['gloss_morpheme_accuracy']:5.1f}", flush=True)

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.4f")

    # paired bootstrap, morpheme accuracy, all test rows
    rng, bs = np.random.default_rng(bc.SEED), []
    for lang, rel in comparisons():
        if lang not in langs:
            continue
        df = stopped(lang, "all_in_one", ROOT / rel)
        golds = list(df.gold_gloss)
        model = per_sentence(lang, df.pred_gloss, golds)
        dic = per_sentence(lang, [dictionary_gloss(lexicons[lang], t) for t in df.text], golds)
        hyb = per_sentence(lang, [hybrid_gloss(lexicons[lang], t, gloss_words(lang, g))
                                  for t, g in zip(df.text, df.pred_gloss)], golds)
        for name, a, b in (("dictionary vs model", dic, model), ("dictionary + model vs model", hyb, model),
                           ("dictionary + model vs dictionary", hyb, dic)):
            bs.append({"language": lang, "comparison": name, "model_file": rel, **bootstrap(a, b, rng)})
    if bs:
        b = pd.DataFrame(bs)
        b.to_csv(args.bootstrap_out, index=False, float_format="%.4f")
        for _, r in b.iterrows():
            print(f"{r.language:7s} {r.comparison:34s} {100 * r.a:5.1f} vs {100 * r.b:5.1f}  diff {100 * r['diff']:+6.2f} "
                  f"[{100 * r.ci_low:+.2f}, {100 * r.ci_high:+.2f}]{'  *' if r.significant else ''}")
    print("checked: the model rows equal the loop_stop rows of unified_test_scores.csv")
    print("Wrote", args.out.relative_to(ROOT), "and", args.bootstrap_out.relative_to(ROOT))
    return out


if __name__ == "__main__":
    main()
