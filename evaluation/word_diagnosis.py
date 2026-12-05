"""Why are the models below a dictionary? Word-level diagnosis of saved predictions (no GPU, diagnostic only).

For each prediction file (test, or the training sample of `lora_multilingual.py predict --split train`):
- Sentence level: morpheme accuracy as reported (positional, loop-stopped, unified scoring) and an
  alignment-corrected version (gold and predicted morphemes aligned by edit distance; a morpheme counts when it
  is matched). The corrected score uses the gold answer to align, so it is a DIAGNOSTIC, never a result.
- Word level, on the rows whose input text has as many words as the gold gloss (so each gold word has an input
  word): gold words grouped by whether their input word is in the training dictionary (`seen`) or not
  (`unseen`); rows that are not aligned to the input form a third group. For each group: the dictionary's
  accuracy, the model's accuracy at the same position, and the model's accuracy after word alignment (edit
  distance over gloss words; diagnostic). Exact word match and morphemes within the word, case-insensitive.
- Error types of the model's gloss words after word alignment: correct, wrong gloss (same or different number of
  morphemes; stem right or wrong), missing word, extra word.

The dictionary is evaluation/lexicon_baseline.py's (most frequent gloss per input word, from aligned training
rows). For training rows it leaves out the row's own group (the row; a DoReCo recording for Jejueo), as the word
hints do, so `seen` means "seen elsewhere in training".

Usage (from the repository root):
    python evaluation/word_diagnosis.py                       # multilingual 3-shot, test, loss-selected
    python evaluation/word_diagnosis.py <prediction csv> ...  # train sample, dev, oracle files of `diagnose`
Splits are read from the file name: *_test.csv, *_dev.csv (or a training-time <lang>_step-NNNNNN.csv),
*_dev_goldtranslit.csv (oracle), *_train<N>.csv. A dev file in the training-time name has no run-id tag, so
for --aligned runs use the exported / diagnose names (their tag selects the aligned parser).
Writes results/evaluation/word_diagnosis.csv and word_diagnosis_errors.csv (default files only; with explicit
files, --out-prefix sets where).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicon_baseline as lx  # noqa: E402
from metrics import morphemes, normalize  # noqa: E402

sys.path.insert(0, str(lx.ROOT / "multilingual"))
import aligned_format as af  # noqa: E402  (group_of: leave-out group of a training row)

pd, ROOT = lx.pd, lx.ROOT
SPLIT = re.compile(r"[-=]")
GROUPS = ("seen", "unseen", "row not aligned to input")


def mph(w: str) -> list[str]:
    return [m.casefold() for m in SPLIT.split(w) if m]


def align(p: list[str], g: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Edit-distance alignment of predicted to gold tokens (exact match, case-insensitive): (op, gold i, pred j),
    op in M (match), S (substitution), D (gold token missing), I (extra predicted token)."""
    pc, gc = [x.casefold() for x in p], [x.casefold() for x in g]
    n, m = len(pc), len(gc)
    D = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        D[i][0] = i
    for j in range(n + 1):
        D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (gc[i - 1] != pc[j - 1]))
    i, j, ops = m, n, []
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (gc[i - 1] != pc[j - 1]):
            ops.append(("M" if gc[i - 1] == pc[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    return ops[::-1]


def in_word(pred: str | None, gold: str) -> tuple[int, int]:
    """Morphemes of the gold word predicted at their position within the word."""
    p, g = mph(pred or ""), mph(gold)
    return sum(1 for k, x in enumerate(g) if k < len(p) and p[k] == x), len(g)


class Dictionary:
    """Input word -> gloss counts from the aligned training rows, by leave-out group."""

    def __init__(self, lang: str, train: list[dict]):
        self.lang, self.total = lang, defaultdict(Counter)
        self.by_group: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        self.train_keys = {af.row_key(r) for r in train}  # ids alone repeat across splits (Tsez)
        for r in train:
            ws, gs = lx.input_words(r.get("text") or ""), lx.gloss_words(lang, r.get("glosses") or "")
            if ws and len(ws) == len(gs):
                for w, g in zip(ws, gs):
                    self.total[w][g] += 1
                    self.by_group[af.group_of(r["id"])][w][g] += 1

    def lookup(self, word: str, row: dict) -> str | None:
        c = Counter(self.total.get(word, {}))
        if af.row_key(row) in self.train_keys:
            c.subtract(self.by_group.get(af.group_of(row["id"]), {}).get(word, {}))
            c = +c
        return af.top(c, 1)[0][0] if c else None  # ties alphabetical (the row's own position must not matter)


def diagnose(lang: str, f: Path, dic: Dictionary) -> tuple[list[dict], dict]:
    df = lx.stopped(lang, "all_in_one", f)
    split = split_of(f)
    g_stats = {k: Counter() for k in GROUPS}
    err, sent = Counter(), Counter()
    for rid, text, pg, gg in zip(df.id, df.text, df.pred_gloss, df.gold_gloss):
        iw, gw, pw = lx.input_words(text), lx.gloss_words(lang, gg), lx.gloss_words(lang, pg)
        # sentence level: positional and alignment-corrected morpheme accuracy
        gm = [m.casefold() for m in morphemes(normalize(" ".join(gw)))]
        pm = [m.casefold() for m in morphemes(normalize(" ".join(pw)))]
        sent["gold"] += len(gm)
        sent["positional"] += sum(1 for k, x in enumerate(gm) if k < len(pm) and pm[k] == x)
        sent["aligned"] += sum(op == "M" for op, _, _ in align(pm, gm))
        sent["rows"] += 1
        sent["word_count_ok"] += len(pw) == len(gw)
        # word level
        ops = align(pw, gw)
        matched = {gi: pj for op, gi, pj in ops if op in "MS"}
        for op, gi, pj in ops:
            if op == "I":
                err["extra word"] += 1
            elif op == "D":
                err["missing word"] += 1
            elif op == "M":
                err["correct"] += 1
            else:
                p_m, g_m = mph(pw[pj]), mph(gw[gi])
                if len(p_m) != len(g_m):
                    err["wrong gloss, different number of morphemes"] += 1
                elif p_m[:1] == g_m[:1]:
                    err["wrong gloss, same number of morphemes, stem right"] += 1
                else:
                    err["wrong gloss, same number of morphemes, stem wrong"] += 1
        aligned_row = len(iw) == len(gw)
        for i, g in enumerate(gw):
            d = dic.lookup(iw[i], {"id": rid, "text": text}) if aligned_row else None
            grp = ("seen" if d is not None else "unseen") if aligned_row else "row not aligned to input"
            c = g_stats[grp]
            c["words"] += 1
            c["morphemes"] += len(mph(g))
            pos = pw[i] if i < len(pw) else None
            al = pw[matched[i]] if i in matched else None
            for name, pred in (("dictionary", d), ("model", pos), ("model_aligned", al)):
                c[f"{name}_word"] += pred is not None and pred.casefold() == g.casefold()
                c[f"{name}_morph"] += in_word(pred, g)[0]
    total_words = sum(c["words"] for c in g_stats.values())
    rows = []
    for grp in GROUPS + ("all",):
        c = sum(g_stats.values(), Counter()) if grp == "all" else g_stats[grp]
        if not c["words"]:
            continue
        rows.append({"language": lang, "split": split, "group": grp, "share_of_gold_words": c["words"] / total_words,
                     "gold_words": c["words"],
                     **{f"{n}_word_acc": c[f"{n}_word"] / c["words"] for n in ("dictionary", "model", "model_aligned")},
                     **{f"{n}_morph_acc": c[f"{n}_morph"] / c["morphemes"] for n in ("dictionary", "model", "model_aligned")},
                     "file": f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else str(f)})
    n_err = sum(err.values())
    summary = {"language": lang, "split": split, "rows": sent["rows"],
               "sentence_morph_acc_positional": sent["positional"] / sent["gold"],
               "sentence_morph_acc_aligned_diagnostic": sent["aligned"] / sent["gold"],
               "rows_with_right_word_count": sent["word_count_ok"] / sent["rows"],
               **{f"words_{k.replace(' ', '_').replace(',', '')}": v / n_err for k, v in err.items()},
               "file": rows[0]["file"] if rows else str(f)}
    return rows, summary


def default_files() -> list[Path]:
    base = ROOT / lx.MULTI3 / "predictions"
    return [next((base / lang).glob("*_loss-selected_*_test.csv")) for lang in lx.LANGS]


def lang_of(f: Path) -> str:
    """Language of a prediction file: bolmo-1b_<lang>_..., else a <lang>_... name or a predictions/<lang>/ folder."""
    parts = f.name.split("_")
    for cand in (parts[1] if len(parts) > 1 else "", parts[0], f.parent.name):
        if cand in lx.LANGS:
            return cand
    raise SystemExit(f"cannot tell the language of {f}")


def split_of(f: Path) -> str:
    """test | dev | dev, gold transliteration (oracle) | train (from the file name)."""
    n = f.name
    if n.endswith("_dev_goldtranslit.csv"):
        return "dev, gold transliteration (oracle)"
    if re.search(r"_train\d*\.csv$", n):
        return "train"
    if n.endswith("_dev.csv") or re.fullmatch(r"[a-z]+_step-\d+\.csv", n):
        return "dev"
    return "test"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--out-prefix", type=Path, default=None,
                    help="default: results/evaluation/word_diagnosis (only for the default files)")
    args = ap.parse_args(argv)
    files = args.files or default_files()
    prefix = args.out_prefix or (ROOT / "results/evaluation/word_diagnosis" if not args.files else None)
    dicts, rows, sums = {}, [], []
    for f in files:
        lang = lang_of(f)
        if lang not in dicts:
            dicts[lang] = Dictionary(lang, lx.load(lang, "train"))
        r, s = diagnose(lang, f, dicts[lang])
        rows += r
        sums.append(s)
    out, err = pd.DataFrame(rows), pd.DataFrame(sums)
    pd.set_option("display.width", 250)
    show = ["language", "split", "group", "share_of_gold_words", "dictionary_word_acc", "model_word_acc",
            "model_aligned_word_acc", "dictionary_morph_acc", "model_morph_acc", "model_aligned_morph_acc"]
    print(out[show].round(3).to_string(index=False))
    print(err.drop(columns=["file"]).round(3).to_string(index=False))
    if prefix:
        out.to_csv(f"{prefix}.csv", index=False, float_format="%.4f")
        err.to_csv(f"{prefix}_errors.csv", index=False, float_format="%.4f")
        print("Wrote", f"{prefix}.csv", "and", f"{prefix}_errors.csv")
    return out, err


if __name__ == "__main__":
    main()
