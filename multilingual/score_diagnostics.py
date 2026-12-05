"""Score the output of `lora_multilingual.py diagnose` (CPU; diagnostic numbers, not results).

Usage (from the repository root): python multilingual/score_diagnostics.py <unzipped diagnostics folder>

Writes into the folder:
- diagnostic_scores.csv: unified scoring (loop-stopped, as results/evaluation/unified_test_scores.csv) of every
  prediction file: train sample, dev (normal generation), dev with the gold transliteration forced (oracle).
- oracle_vs_normal.csv: per language, morpheme accuracy of the oracle minus normal generation on the SAME dev
  rows, with a paired bootstrap 95% CI (evaluation/bootstrap_ci.py's procedure). The gain is the accuracy lost
  through transliteration errors (error propagation); the oracle uses the gold answer, so it is never a result.
- word_diagnosis.csv / word_diagnosis_errors.csv: evaluation/word_diagnosis.py on every file.
and prints region_losses.csv (loss per byte of transliteration, gloss, header and <eos>).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "multilingual"))
import lexicon_baseline as lx  # noqa: E402
import word_diagnosis as wd  # noqa: E402
import bootstrap_ci as bc  # noqa: E402

pd = lx.pd


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(__doc__)
    folder = Path(argv[0])
    files = sorted(folder.glob("*.csv"))
    preds = [f for f in files if f.name not in ("region_losses.csv",) and not f.name.startswith(("diagnostic_",
             "oracle_", "word_diagnosis"))]
    if not preds:
        raise SystemExit(f"no prediction files in {folder}")
    scores, by = [], {}
    for f in preds:
        lang, split = wd.lang_of(f), wd.split_of(f)
        df = lx.stopped(lang, "all_in_one", f)
        scores.append({"language": lang, "split": split, **lx.score(lang, df), "file": f.name})
        by[(lang, split)] = (f, df)
    s = pd.DataFrame(scores)
    s.to_csv(folder / "diagnostic_scores.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(s[["language", "split", "n", "gloss_morpheme_accuracy", "gloss_word_accuracy", "gloss_chrfpp",
             "transliteration_chrfpp", "parse_failure_rate"]].round(4).to_string(index=False))

    rows, rng = [], np.random.default_rng(bc.SEED)
    for lang in lx.LANGS:
        o, n = by.get((lang, "dev, gold transliteration (oracle)")), by.get((lang, "dev"))
        if not (o and n):
            continue
        common = [i for i in n[1].id if i in set(o[1].id)]
        a = o[1].set_index("id").loc[common]
        b = n[1].set_index("id").loc[common]
        bs = lx.bootstrap(lx.per_sentence(lang, a.pred_gloss, a.gold_gloss),
                          lx.per_sentence(lang, b.pred_gloss, b.gold_gloss), rng)
        rows.append({"language": lang, "rows": len(common), "oracle_morph_acc": bs["a"], "normal_morph_acc": bs["b"],
                     "oracle_minus_normal": bs["diff"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"]})
    if rows:
        ov = pd.DataFrame(rows)
        ov.to_csv(folder / "oracle_vs_normal.csv", index=False, float_format="%.4f")
        print("\nGold transliteration forced (oracle, diagnostic) vs normal generation, dev, same rows:")
        print(ov.round(4).to_string(index=False))

    wrows, wsums = [], []
    dicts = {}
    for f in preds:
        lang = wd.lang_of(f)
        if lang not in dicts:
            dicts[lang] = wd.Dictionary(lang, lx.load(lang, "train"))
        r, sm = wd.diagnose(lang, f, dicts[lang])
        wrows += r
        wsums.append(sm)
    pd.DataFrame(wrows).to_csv(folder / "word_diagnosis.csv", index=False, float_format="%.4f")
    pd.DataFrame(wsums).to_csv(folder / "word_diagnosis_errors.csv", index=False, float_format="%.4f")
    w = pd.DataFrame(wrows)
    print("\nWord diagnosis (seen / unseen words):")
    print(w[w.group.isin(["seen", "unseen"])][["language", "split", "group", "share_of_gold_words",
                                                "dictionary_word_acc", "model_word_acc", "model_aligned_word_acc"]]
          .round(3).to_string(index=False))
    if (folder / "region_losses.csv").exists():
        print("\nLoss per byte by region (teacher-forced):")
        rl = pd.read_csv(folder / "region_losses.csv")
        print(rl.pivot_table(index=["language", "split", "format"], columns="region", values="loss_per_byte")
              .round(4).to_string())
    print("Wrote", folder / "diagnostic_scores.csv")


if __name__ == "__main__":
    main()
