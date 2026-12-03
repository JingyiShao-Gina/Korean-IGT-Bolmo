"""Leakage checks and training-data differences for the hints / aligned runs (CPU, real data; no model).

Runs A (multilingual 3-shot), B (--aligned), C (--hints) and D (--hints --aligned), all for tsez and jejueo, and
writes results/multilingual/hints_data_check.json:

1. Training data per setting and language: examples, examples in the aligned format, rows left out as too long,
   the longest example, rows left out because their text is in dev/test; total examples and optimizer steps
   (the schedule of lora_multilingual.cmd_train). Ainu is identical in every setting.
2. Leakage checks (D, tsez and jejueo), each recomputed independently of aligned_format.Hints:
   a. hints of training rows (a sample) = analyses from the other training rows only: the row's own group
      (row; DoReCo recording) is left out, and so are rows whose text is in dev/test;
   b. hints of dev and test rows = analyses from the training rows only (no dev/test row contributes);
   c. the 3 retrieved examples of a training row are never the row itself or a row with the same text;
   d. (information) training prompts that contain their own gold transliteration + gloss lines. Expected only
      through near-duplicates (another row, different text, same answer), which the 3-shot runs allow as ICL does.
Usage: python multilingual/check_hints_data.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_multilingual as ml  # noqa: E402

lb, af, rz = ml.lb, ml.af, ml.rz
LANGS = ["ainu", "tsez", "jejueo"]
TARGET = ["tsez", "jejueo"]
SETTINGS = {"A": ([], []), "B": (TARGET, []), "C": ([], TARGET), "D": (TARGET, TARGET)}  # (aligned, hints)


def reference_hints(train_rows: list[dict], aj: bool, exclude_group: str | None) -> dict[str, Counter]:
    """word key -> Counter((hint transliteration, gloss)) from scratch, leaving out one group."""
    out = defaultdict(Counter)
    for r in train_rows:
        if exclude_group is not None and af.group_of(r["id"]) == exclude_group:
            continue
        if not af.aligned_row(r, aj):
            continue
        for w, t, g in zip(af.input_words(r["text"]), rz._one_line(r["transcription"]).split(),
                           af.wf.gloss_words(r["glosses"], aj)):
            out[af.key(w)][(af.hint_form(t), g)] += 1
    return out


def check_leakage(lang: str, n_sample: int = 150) -> dict:
    aj = lb.join_affixes(lang)
    all_train = lb._rows(lang, "train", None)
    hint_rows = lb.without_dev_test_texts(all_train, lang)  # the rows the hints may use
    prompt = ml.language_prompt(lang, 3, aligned=True, hints=True)
    h = prompt.hints
    res = {"hint_source_rows": len(hint_rows), "rows_left_out_dev_test_text": len(all_train) - len(hint_rows)}
    # the hint table holds training rows only, none with a dev/test text
    eval_keys = {af.row_key(r) for sp in ("dev", "test") for r in lb._rows(lang, sp, None)}
    assert not (h.train_keys & eval_keys), f"{lang}: a dev/test row among the hint rows"
    assert h.train_keys == {af.row_key(r) for r in hint_rows}
    res["eval_rows_sharing_an_id_with_a_hint_row"] = sum(k[0] in {t[0] for t in h.train_keys} for k in eval_keys)
    rng = random.Random(0)
    sample = rng.sample(hint_rows, min(n_sample, len(hint_rows)))
    # a. training rows: leave own group out
    bad = 0
    for r in sample:
        ref = reference_hints(hint_rows, aj, af.group_of(r["id"]))
        for w in af.input_words(r["text"]):
            want = [(t, g, n) for (t, g), n in af.top(ref.get(af.key(w), Counter()), af.N_HINTS)]
            bad += h.candidates(w, r) != want
    res["a_train_rows_checked"], res["a_mismatching_words"] = len(sample), bad
    # b. dev/test rows: all training rows, no dev/test contribution
    full = reference_hints(hint_rows, aj, None)
    bad_b = n_b = 0
    for sp in ("dev", "test"):
        for r in lb._rows(lang, sp, None)[:n_sample]:
            for w in af.input_words(r["text"]):
                n_b += 1
                want = [(t, g, n) for (t, g), n in af.top(full.get(af.key(w), Counter()), af.N_HINTS)]
                bad_b += h.candidates(w, r) != want
    res["b_eval_words_checked"], res["b_mismatching_words"] = n_b, bad_b
    # c. retrieval never returns the row itself or its text
    bad_c = 0
    for r in sample:
        for e in prompt.examples(r):
            bad_c += str(e["id"]) == str(r["id"]) or rz._one_line(e["text"]) == rz._one_line(r["text"])
    res["c_retrieval_self_or_same_text"] = bad_c
    # d. (information) training prompts containing their own gold answer lines: only via near-duplicate rows
    d = ml.language_data(lang, ml.ALIGNED_MAX_SEQ_BYTES, False, shots=3, drop_dev_test_text=True, aligned=True,
                         hints=True)
    gold = {str(r["id"]): f"Transliteration: {rz._one_line(r['transcription'])}\nGloss: {rz._one_line(r['glosses'])}\n"
            for r in all_train}
    res["d_info_prompts_containing_own_answer_via_near_duplicates"] = sum(gold[str(e["row_id"])] in e["prompt"]
                                                                          for e in d["train_ex"])
    return res


def data_report(settings: dict) -> dict:
    cfg = lb.load_config()
    out, ainu = {}, None
    for name, (aligned, hints) in settings.items():
        s = ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0, shots=3, aligned=aligned,
                            hints=hints)
        tr = s["training"]
        per, n_total = {}, 0
        for lang in LANGS:
            if lang == "ainu" and ainu is not None and name != "A":
                per[lang] = ainu  # Ainu is plain in every setting
            else:
                d = ml.language_data(lang, tr["max_seq_bytes"], False, False, 3, True, lang in aligned,
                                     lang in hints)
                per[lang] = {"train_examples": len(d["train_ex"]),
                             "aligned_format_examples": sum(e["target"].startswith("\n1. ") for e in d["train_ex"]),
                             "left_out_too_long": len(d["train_rep"]["dropped_too_long"]),
                             "longest_example_bytes": d["train_rep"]["max_example_bytes"],
                             "left_out_dev_test_text": len(d["train_rows_left_out_dev_test_text"]),
                             "dev_examples": len(d["dev_ex"])}
                if lang == "ainu" and name == "A":
                    ainu = per[lang]
            n_total += per[lang]["train_examples"]
        steps, ckpts = lb.eval_steps(n_total, tr["num_train_epochs"], tr["gradient_accumulation_steps"],
                                     tr["eval_every_epochs"])
        out[name] = {"run_id": s["run_id"], "max_seq_bytes": tr["max_seq_bytes"], "per_language": per,
                     "train_examples": n_total, "optimizer_steps": steps, "checkpoint_steps": ckpts}
        print(f"{name}: {n_total} train examples, {steps} steps, max_seq_bytes {tr['max_seq_bytes']}; "
              + "; ".join(f"{l} {v['train_examples']} (aligned {v['aligned_format_examples']}, too long "
                          f"{v['left_out_too_long']}, longest {v['longest_example_bytes']} B)" for l, v in per.items()),
              flush=True)
    return out


def main():
    report = {"settings": data_report(SETTINGS)}
    report["leakage"] = {}
    for lang in TARGET:
        r = check_leakage(lang)
        report["leakage"][lang] = r
        print(lang, r, flush=True)
        assert r["a_mismatching_words"] == 0 and r["b_mismatching_words"] == 0, "hint mismatch"
        assert r["c_retrieval_self_or_same_text"] == 0
    path = ml.ROOT / "results/multilingual/hints_data_check.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("all leakage checks passed; wrote", path.relative_to(ml.ROOT))


if __name__ == "__main__":
    main()
