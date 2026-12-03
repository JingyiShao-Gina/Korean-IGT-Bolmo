"""Paired bootstrap confidence intervals for the comparisons we report (no GPU).

Our claims "A and B are within noise" and "A beats B" rest on one run each, so we check them
by resampling test sentences: draw the test rows with replacement, recompute corpus morpheme
accuracy (and morpheme bag F1) for both systems on the SAME draw, and take the 2.5th and
97.5th percentiles of the difference over 10,000 draws. A 95% interval that contains 0 means
the difference is not distinguishable from sentence sampling noise. (It does not cover
training-seed variance, which would need several training runs.)

Scores are computed exactly as in rescore_loop_stop.py: loop-stopped outputs, affixes
re-joined for Ainu and Jejueo, case-insensitive. Word-format files (--format word, recognised by
rescore_loop_stop.answer_format) are cut with the word stop rule and parsed with the word parser.

Usage (from the repository root): python evaluation/bootstrap_ci.py
Writes results/evaluation/bootstrap_ci.csv.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_loop_stop as rs  # noqa: E402
from metrics import morphemes, normalize, positional_correct  # noqa: E402

pd, sz = rs.pd, rs.sz
ROOT = rs.ROOT
N_DRAWS, SEED = 10_000, 42

ZS, FS, ICL = "results/zero_shot/{l}/bolmo-1b_{s}_test.csv", "results/few_shot/{l}/bolmo-1b_{s}_3shot_test.csv", \
    "results/icl/{l}/bolmo-1b_{s}_icl21_test.csv"
LORA = "results/lora/{l}/bolmo-1b_{l}_{s}_r16_lr2e-4_s42/predictions/bolmo-1b_{l}_{s}_r16_lr2e-4_s42_{sel}_test.csv"
ICL_WORD = "results/icl/{l}/bolmo-1b_{s}_icl21_word_test.csv"  # --format word (LoRA: LORA with s="<strategy>_word")
# --run 3shot: trained, validated and tested with 3 retrieved examples (run id gets "_train3shotret")
LORA3 = ("results/lora/{l}/bolmo-1b_{l}_{s}_r16_lr2e-4_train3shotret_s42/predictions/"
         "bolmo-1b_{l}_{s}_r16_lr2e-4_train3shotret_s42_{sel}_3shot_test.csv")
LORA_EP6 = ("results/lora/jejueo/bolmo-1b_jejueo_all_in_one_r16_lr2e-4_ep6_s42/predictions/"
            "bolmo-1b_jejueo_all_in_one_r16_lr2e-4_ep6_s42_loss-selected_step264_test.csv")  # 6 epochs
# Tsez (Theo, 2-3 Dec): 6 epochs (line and word), and word format trained + tested with 3 retrieved examples
TSEZ = "results/lora/tsez/{r}/predictions/{r}_{sel}"
TSEZ_LINE_EP6 = TSEZ.format(r="bolmo-1b_tsez_all_in_one_r16_lr2e-4_ep6_s42", sel="loss-selected_step1334_test.csv")
TSEZ_WORD_EP6 = TSEZ.format(r="bolmo-1b_tsez_all_in_one_word_r16_lr2e-4_ep6_s42", sel="loss-selected_step1329_test.csv")
TSEZ_WORD3 = TSEZ.format(r="bolmo-1b_tsez_all_in_one_word_r16_lr2e-4_train3shotret_s42",
                         sel="loss-selected_step665_3shot_test.csv")

# (language, label, system A file, strategy A, system B file, strategy B)
COMPARISONS = [
    *[(l, f"{m}: step-by-step vs all-in-one", p.format(l=l, s="step_by_step"), "step_by_step",
       p.format(l=l, s="all_in_one"), "all_in_one")
      for l, m, p in [("ainu", "zero-shot", ZS), ("tsez", "zero-shot", ZS), ("jejueo", "zero-shot", ZS),
                      ("ainu", "3-shot", FS), ("jejueo", "3-shot", FS), ("ainu", "ICL-21", ICL)]],
    ("tsez", "LoRA: step-by-step vs all-in-one (loss-selected)",
     LORA.format(l="tsez", s="step_by_step", sel="loss-selected_step667"), "step_by_step",
     LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one"),
    ("tsez", "LoRA step-by-step: chrF-selected (555) vs loss-selected (667)",
     LORA.format(l="tsez", s="step_by_step", sel="chrf-selected_step555"), "step_by_step",
     LORA.format(l="tsez", s="step_by_step", sel="loss-selected_step667"), "step_by_step"),
    ("ainu", "3-shot vs zero-shot (all-in-one)", FS.format(l="ainu", s="all_in_one"), "all_in_one",
     ZS.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("jejueo", "3-shot vs zero-shot (all-in-one)", FS.format(l="jejueo", s="all_in_one"), "all_in_one",
     ZS.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("ainu", "segmentation vs 3-shot step-by-step",
     "results/segmentation/ainu/bolmo-1b_three_step_seg_3shot_test.csv", "three_step_seg",
     FS.format(l="ainu", s="step_by_step"), "step_by_step"),
    ("ainu", "ICL-21 vs 3-shot (all-in-one)", ICL.format(l="ainu", s="all_in_one"), "all_in_one",
     FS.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("tsez", "ICL-21 step-by-step vs all-in-one", ICL.format(l="tsez", s="step_by_step"), "step_by_step",
     ICL.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "ICL-21 vs zero-shot (all-in-one)", ICL.format(l="tsez", s="all_in_one"), "all_in_one",
     ZS.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "LoRA vs ICL-21 (all-in-one, same language)",
     LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one",
     ICL.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "LoRA vs zero-shot (all-in-one)",
     LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one",
     ZS.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "ICL-21: word-by-word vs line format (all-in-one)",
     "results/icl/tsez/bolmo-1b_all_in_one_icl21_word_test.csv", "all_in_one",
     ICL.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "ICL-21 word-by-word vs LoRA (all-in-one)",
     "results/icl/tsez/bolmo-1b_all_in_one_icl21_word_test.csv", "all_in_one",
     LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one"),
    ("tsez", "3-shot vs zero-shot (all-in-one)", FS.format(l="tsez", s="all_in_one"), "all_in_one",
     ZS.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "3-shot: step-by-step vs all-in-one", FS.format(l="tsez", s="step_by_step"), "step_by_step",
     FS.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("jejueo", "ICL-21 vs 3-shot (all-in-one)", ICL.format(l="jejueo", s="all_in_one"), "all_in_one",
     FS.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("jejueo", "ICL-21: word-by-word vs line format (all-in-one)",
     "results/icl/jejueo/bolmo-1b_all_in_one_icl21_word_test.csv", "all_in_one",
     ICL.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("jejueo", "ICL-21 word-by-word vs LoRA (all-in-one)",
     "results/icl/jejueo/bolmo-1b_all_in_one_icl21_word_test.csv", "all_in_one",
     LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one"),
    ("jejueo", "ICL-21 (line) vs LoRA (all-in-one)", ICL.format(l="jejueo", s="all_in_one"), "all_in_one",
     LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one"),
    ("jejueo", "LoRA vs zero-shot (all-in-one)",
     LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one",
     ZS.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("jejueo", "LoRA vs 3-shot (all-in-one)",
     LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one",
     FS.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("jejueo", "LoRA: step-by-step vs all-in-one",
     LORA.format(l="jejueo", s="step_by_step", sel="loss-selected_step132"), "step_by_step",
     LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one"),
    # word-by-word answer format (appended last, so the draws of the comparisons above are unchanged)
    ("tsez", "LoRA word vs line (all-in-one, loss-selected)",
     LORA.format(l="tsez", s="all_in_one_word", sel="loss-selected_step665"), "all_in_one",
     LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one"),
    ("tsez", "LoRA word vs ICL-21 word (all-in-one)",
     LORA.format(l="tsez", s="all_in_one_word", sel="loss-selected_step665"), "all_in_one",
     ICL_WORD.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("jejueo", "LoRA word vs line (all-in-one, loss-selected)",
     LORA.format(l="jejueo", s="all_in_one_word", sel="loss-selected_step121"), "all_in_one",
     LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one"),
    ("jejueo", "LoRA word vs ICL-21 word (all-in-one)",
     LORA.format(l="jejueo", s="all_in_one_word", sel="loss-selected_step121"), "all_in_one",
     ICL_WORD.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("jejueo", "LoRA word vs zero-shot (all-in-one)",
     LORA.format(l="jejueo", s="all_in_one_word", sel="loss-selected_step121"), "all_in_one",
     ZS.format(l="jejueo", s="all_in_one"), "all_in_one"),
    ("ainu", "LoRA vs ICL-21 (all-in-one)",
     LORA.format(l="ainu", s="all_in_one", sel="loss-selected_step1261"), "all_in_one",
     ICL.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("ainu", "LoRA vs zero-shot (all-in-one)",
     LORA.format(l="ainu", s="all_in_one", sel="loss-selected_step1261"), "all_in_one",
     ZS.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("ainu", "ICL-21 word vs line (all-in-one)", ICL_WORD.format(l="ainu", s="all_in_one"), "all_in_one",
     ICL.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("ainu", "LoRA vs ICL-21 word (all-in-one)",
     LORA.format(l="ainu", s="all_in_one", sel="loss-selected_step1261"), "all_in_one",
     ICL_WORD.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("ainu", "LoRA word vs line (all-in-one, loss-selected)",
     LORA.format(l="ainu", s="all_in_one_word", sel="loss-selected_step148"), "all_in_one",
     LORA.format(l="ainu", s="all_in_one", sel="loss-selected_step1261"), "all_in_one"),
    # LoRA trained and tested with 3 retrieved examples (--run 3shot), loss-selected
    ("ainu", "LoRA 3-shot trained vs LoRA (all-in-one, loss-selected)",
     LORA3.format(l="ainu", s="all_in_one", sel="loss-selected_step1255"), "all_in_one",
     LORA.format(l="ainu", s="all_in_one", sel="loss-selected_step1261"), "all_in_one"),
    ("ainu", "LoRA 3-shot trained vs LoRA + 3-shot prompt at test only",
     LORA3.format(l="ainu", s="all_in_one", sel="loss-selected_step1255"), "all_in_one",
     LORA.format(l="ainu", s="all_in_one", sel="loss-selected_step1261_3shot"), "all_in_one"),
    ("ainu", "LoRA 3-shot trained vs ICL-21 (all-in-one)",
     LORA3.format(l="ainu", s="all_in_one", sel="loss-selected_step1255"), "all_in_one",
     ICL.format(l="ainu", s="all_in_one"), "all_in_one"),
    ("tsez", "LoRA 3-shot trained vs LoRA (all-in-one, loss-selected)",
     LORA3.format(l="tsez", s="all_in_one", sel="loss-selected_step665"), "all_in_one",
     LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one"),
    ("tsez", "LoRA 3-shot trained vs ICL-21 (all-in-one)",
     LORA3.format(l="tsez", s="all_in_one", sel="loss-selected_step665"), "all_in_one",
     ICL.format(l="tsez", s="all_in_one"), "all_in_one"),
    ("tsez", "LoRA word vs LoRA 3-shot trained (all-in-one, loss-selected)",
     LORA.format(l="tsez", s="all_in_one_word", sel="loss-selected_step665"), "all_in_one",
     LORA3.format(l="tsez", s="all_in_one", sel="loss-selected_step665"), "all_in_one"),
    # Jejueo LoRA: 6 epochs, and trained + tested with 3 retrieved examples (2 Dec)
    ("jejueo", "LoRA 6 epochs vs 3 epochs (all-in-one, loss-selected)",
     LORA_EP6, "all_in_one", LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one"),
    ("jejueo", "LoRA 3-shot trained vs LoRA (all-in-one, loss-selected)",
     LORA3.format(l="jejueo", s="all_in_one", sel="loss-selected_step129"), "all_in_one", LORA.format(l="jejueo", s="all_in_one", sel="loss-selected_step132"), "all_in_one"),
    ("jejueo", "LoRA 3-shot trained vs LoRA 6 epochs (all-in-one, loss-selected)",
     LORA3.format(l="jejueo", s="all_in_one", sel="loss-selected_step129"), "all_in_one", LORA_EP6, "all_in_one"),
    ("jejueo", "LoRA 3-shot trained vs ICL-21 (all-in-one)",
     LORA3.format(l="jejueo", s="all_in_one", sel="loss-selected_step129"), "all_in_one", ICL.format(l="jejueo", s="all_in_one"), "all_in_one"),
    # Tsez LoRA: 6 epochs, and word format with 3 retrieved examples (Theo, 2-3 Dec)
    ("tsez", "LoRA 6 epochs vs 3 epochs (all-in-one, line, loss-selected)",
     TSEZ_LINE_EP6, "all_in_one", LORA.format(l="tsez", s="all_in_one", sel="loss-selected_step667"), "all_in_one"),
    ("tsez", "LoRA word 6 epochs vs word 3 epochs (all-in-one, loss-selected)",
     TSEZ_WORD_EP6, "all_in_one", LORA.format(l="tsez", s="all_in_one_word", sel="loss-selected_step665"), "all_in_one"),
    ("tsez", "LoRA word vs line, 6 epochs (all-in-one, loss-selected)",
     TSEZ_WORD_EP6, "all_in_one", TSEZ_LINE_EP6, "all_in_one"),
    ("tsez", "LoRA word 3-shot trained vs line 3-shot trained (all-in-one, loss-selected)",
     TSEZ_WORD3, "all_in_one", LORA3.format(l="tsez", s="all_in_one", sel="loss-selected_step665"), "all_in_one"),
    ("tsez", "LoRA word 3-shot trained vs word (all-in-one, loss-selected)",
     TSEZ_WORD3, "all_in_one", LORA.format(l="tsez", s="all_in_one_word", sel="loss-selected_step665"), "all_in_one"),
]


def per_sentence(lang: str, path: str, strategy: str) -> dict[str, np.ndarray]:
    """Per test row: positional-correct morphemes, gold morphemes, bag overlap, predicted morphemes."""
    df = pd.read_csv(ROOT / path, dtype=str, keep_default_na=False)
    fmt = rs.answer_format(Path(path))  # "word" for --format word runs: their own stop rule and parser
    kind = "three_step" if strategy == "three_step_seg" else (rs.wf.KIND if fmt == "word" else "all_in_one")
    preds = [rs.parse(strategy, rs.cut(raw, kind)[0], fmt)[1] for raw in df.raw_output]
    golds = list(df.gold_gloss)
    if sz.manifest_for(lang).get("gloss_affixes_detached", False):
        preds = [sz.join_detached_affixes(p) for p in preds]
        golds = [sz.join_detached_affixes(g) for g in golds]
    out = {"correct": [], "gold": [], "overlap": [], "pred": []}
    for p_text, g_text in zip(preds, golds):
        p = [t.casefold() for t in morphemes(normalize(p_text))]
        g = [t.casefold() for t in morphemes(normalize(g_text))]
        out["correct"].append(positional_correct(p, g))
        out["gold"].append(len(g))
        out["overlap"].append(sum((Counter(p) & Counter(g)).values()))
        out["pred"].append(len(p))
    return {k: np.array(v, dtype=float) for k, v in out.items()} | {"ids": df["id"].tolist()}


def acc(s, idx):
    return s["correct"][idx].sum(axis=-1) / s["gold"][idx].sum(axis=-1)


def bag_f1(s, idx):
    o, p, g = s["overlap"][idx].sum(axis=-1), s["pred"][idx].sum(axis=-1), s["gold"][idx].sum(axis=-1)
    prec, rec = np.divide(o, p, out=np.zeros_like(o), where=p > 0), o / g
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(o), where=(prec + rec) > 0)


def main() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for lang, label, fa, sa, fb, sb in COMPARISONS:
        if not ((ROOT / fa).exists() and (ROOT / fb).exists()):
            print("skipped (missing file):", label)
            continue
        a, b = per_sentence(lang, fa, sa), per_sentence(lang, fb, sb)
        assert a["ids"] == b["ids"], f"{label}: the two files do not list the same test rows in the same order"
        n = len(a["ids"])
        full = np.arange(n)
        draws = rng.integers(0, n, size=(N_DRAWS, n))
        row = {"language": lang, "comparison": label, "n": n}
        for name, fn in (("morpheme_acc", acc), ("morpheme_bag_f1", bag_f1)):
            diff = fn(a, draws) - fn(b, draws)
            lo, hi = np.percentile(diff, [2.5, 97.5])
            row.update({f"{name}_A": fn(a, full), f"{name}_B": fn(b, full),
                        f"{name}_diff": fn(a, full) - fn(b, full), f"{name}_ci_low": lo, f"{name}_ci_high": hi,
                        f"{name}_significant": not (lo <= 0 <= hi)})
        rows.append(row)
        print(f"{lang:7s} {label:62s} morph diff {100 * row['morpheme_acc_diff']:+6.2f} "
              f"[{100 * row['morpheme_acc_ci_low']:+6.2f}, {100 * row['morpheme_acc_ci_high']:+6.2f}]"
              f"{'  *' if row['morpheme_acc_significant'] else ''}")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/evaluation/bootstrap_ci.csv", index=False, float_format="%.4f")
    print("Wrote results/evaluation/bootstrap_ci.csv  (* = 95% interval excludes 0)")
    return out


if __name__ == "__main__":
    main()
