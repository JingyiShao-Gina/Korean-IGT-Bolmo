"""Score a multilingual LoRA run and compare it with the monolingual LoRA runs (no GPU).

Uses the unified scoring of evaluation/rescore_loop_stop.py (both rules: `original` and `loop_stop`) and the
paired bootstrap of evaluation/bootstrap_ci.py, both unchanged. The monolingual reference is the LoRA run of each
language with the same prompt, all-in-one and the same selection rule, in results/evaluation/unified_test_scores.csv:
zero-shot files (--shots 0) -> `LoRA r16 lr2e-4`; 3-shot files (--shots 3) -> the monolingual --run 3shot
(`LoRA r16 lr2e-4, trained with 3 retrieved examples + 3 retrieved examples`).

Usage (from the repository root; needs pandas and sacrebleu):
    python multilingual/score_multilingual.py results/multilingual/<run_id>
Writes <run dir>/scores.csv (every prediction file, both rules) and <run dir>/comparison.csv
(loop-stop, multilingual vs monolingual per language and rule, with a bootstrap CI on morpheme accuracy).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
import rescore_loop_stop as rs  # noqa: E402
import bootstrap_ci as bc  # noqa: E402

pd = rs.pd
STRATEGY = "all_in_one"
PRED = re.compile(r"_(?P<sel>loss|chrf)-selected_step(?P<step>\d+)(?:_(?P<shots>\d+)shot)?_test\.csv$")
MONO_METHOD = {0: "LoRA r16 lr2e-4", 3: "LoRA r16 lr2e-4, trained with 3 retrieved examples + 3 retrieved examples"}
KEYS = ["gloss_morpheme_accuracy", "gloss_word_accuracy", "gloss_chrfpp", "gloss_morpheme_bag_f1", "gloss_mer",
        "gloss_wer", "transliteration_chrfpp", "transliteration_word_accuracy", "parse_failure_rate"]


def monolingual_reference(unified: pd.DataFrame, lang: str, sel: str, shots: int = 0) -> pd.Series:
    method = MONO_METHOD[shots]
    m = unified[(unified.language == lang) & (unified.method == method) & (unified.strategy == STRATEGY)
                & (unified.selection == sel) & (unified.rule == "loop_stop")]
    if len(m) != 1:
        raise SystemExit(f"expected one monolingual {lang} {sel} row of {method!r} in unified_test_scores.csv, "
                         f"found {len(m)}")
    return m.iloc[0]


def bootstrap(lang: str, file_a: str, file_b: str, n_draws: int = bc.N_DRAWS, seed: int = bc.SEED) -> dict:
    a, b = bc.per_sentence(lang, file_a, STRATEGY), bc.per_sentence(lang, file_b, STRATEGY)
    assert a["ids"] == b["ids"], f"{lang}: the files do not list the same test rows in the same order"
    n = len(a["ids"])
    draws = np.random.default_rng(seed).integers(0, n, size=(n_draws, n))
    diff = bc.acc(a, draws) - bc.acc(b, draws)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"morph_acc_diff": bc.acc(a, np.arange(n)) - bc.acc(b, np.arange(n)), "ci_low": lo, "ci_high": hi,
            "significant": not (lo <= 0 <= hi)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="results/multilingual/<run_id>")
    args = ap.parse_args(argv)
    run_dir = (ROOT / args.run_dir) if not Path(args.run_dir).is_absolute() else Path(args.run_dir)
    unified = pd.read_csv(ROOT / "results/evaluation/unified_test_scores.csv")
    rows, comp = [], []
    for f in sorted((run_dir / "predictions").glob("*/*_test.csv")):
        lang, m = f.parent.name, PRED.search(f.name)
        if not m:
            continue
        for r in rs.rescore(lang, STRATEGY, f):
            rows.append({"language": lang, "selection": m["sel"], "checkpoint": int(m["step"]), **r,
                         "file": f.relative_to(ROOT).as_posix()})
        ours = rows[-1]  # loop_stop
        ref = monolingual_reference(unified, lang, m["sel"], int(m["shots"] or 0))
        bs = bootstrap(lang, f.relative_to(ROOT).as_posix(), ref.file)
        comp.append({"language": lang, "selection": m["sel"],
                     **{f"multi_{k}": ours[k] for k in KEYS}, **{f"mono_{k}": ref[k] for k in KEYS},
                     **{f"morph_acc_{k}": v for k, v in bs.items()}})
    if not rows:
        raise SystemExit(f"no prediction files under {run_dir / 'predictions'}")
    pd.DataFrame(rows).to_csv(run_dir / "scores.csv", index=False, float_format="%.4f")
    c = pd.DataFrame(comp)
    c.to_csv(run_dir / "comparison.csv", index=False, float_format="%.4f")
    for _, r in c.iterrows():
        print(f"{r.language:7s} {r.selection:4s}  gloss chrF++ multi {r.multi_gloss_chrfpp:6.2f} vs mono "
              f"{r.mono_gloss_chrfpp:6.2f} | morph acc {100 * r.multi_gloss_morpheme_accuracy:5.1f}% vs "
              f"{100 * r.mono_gloss_morpheme_accuracy:5.1f}%  diff {100 * r.morph_acc_morph_acc_diff:+.2f} "
              f"[{100 * r.morph_acc_ci_low:+.2f}, {100 * r.morph_acc_ci_high:+.2f}]{'  *' if r.morph_acc_significant else ''}")
    print(f"Wrote {run_dir / 'scores.csv'} and {run_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
