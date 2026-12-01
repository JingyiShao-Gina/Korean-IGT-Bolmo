"""Check a language's data before LoRA training (no GPU, no model):

    python lora/check_data.py --lang ainu
    python lora/check_data.py                 # every language in configs/zero_shot.json
    python lora/check_data.py --lang tsez --shots 3 20
    python lora/check_data.py --lang tsez --run 3shot      # training prompt and max_seq_bytes of that run

Per split: rows, rows with an empty script/translation/transliteration/gloss (left out of training), the longest training
example in bytes per strategy (with the run's training prompt: zero-shot, or K-shot for a run with train_shots)
and how many exceed the run's max_seq_bytes, and the longest gold answer
against generation.max_new_bytes. With --shots K: the longest K-shot prompt (fixed examples of
run_zero_shot.py) that `predict --shots K` would send.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_bolmo as lb  # noqa: E402

rz = lb.rz


def check(lang: str, shots: list[int], fmt: str = "line", run: str = "baseline") -> dict:
    cfg = lb.load_config()
    training = lb.run_settings(cfg, run, "all_in_one", lang, fmt=fmt)["training"]
    max_seq, train_shots = training["max_seq_bytes"], training.get("train_shots", 0)
    selection = training.get("train_example_selection", "fixed")
    max_new = cfg["generation"]["max_new_bytes_word" if fmt == "word" else "max_new_bytes"]
    info = lb.lang_info(lang)
    templates = lb.load_templates(lang, fmt)
    aj = lb.join_affixes(lang)
    print(f"\n=== {lang} ({info['language_name']}, format {fmt}, run {run}: {train_shots}-shot training prompt{', ' + selection + ' examples' if train_shots else ''})  "
          f"max_seq_bytes={max_seq}  max_new_bytes={max_new}")
    out = {}
    for split in ("train", "dev", "test"):
        rows = lb._rows(lang, split, None)
        if fmt == "word":
            answers = [len(lb.word_target(r, aj).encode()) for r in rows if lb.usable(r) and lb.wf.aligned(r, aj)]
        else:
            answers = [len(lb.answer_fields(r)[0].encode()) + len(lb.answer_fields(r)[1].encode()) + 8
                       for r in rows]  # ' ' + translit + '\nGloss: ' + gloss
        line = f"{split:5s} rows {len(rows):5d}  empty field {sum(not lb.usable(r) for r in rows):4d}  " \
               f"longest answer {max(answers, default=0)} bytes ({sum(a >= max_new for a in answers)} >= budget)"
        for strategy in lb.STRATEGIES:
            make_prompt, examples = lb.train_prompt(lang, strategy, fmt, train_shots, selection)
            if split == "train":
                rows_s = lb.without_example_rows(rows, examples)
                if training.get("drop_train_rows_with_dev_test_text", False):
                    rows_s = lb.without_dev_test_texts(rows_s, lang)
            else:
                rows_s = rows
            _, rep = lb.prepare_examples(rows_s, strategy, make_prompt, max_seq, fmt, aj)
            line += f"  | {strategy}: longest {rep['max_example_bytes']}, too long {len(rep['dropped_too_long'])}"
            if fmt == "word":
                line += f", not word-aligned {len(rep['dropped_not_word_aligned'])}"
            out[(split, strategy)] = rep
        print(line)
    for k in (shots if fmt == "line" else []):
        try:
            ex = lb.few_shot_examples(lang, k)
        except ValueError as err:
            print(f"{k}-shot: {err}")
            continue
        for strategy in lb.STRATEGIES:
            make_prompt = lb.prompt_fn(templates, strategy, info["language_name"], ex)
            longest = max(len(make_prompt(r).encode()) for r in lb._rows(lang, "test", None))
            print(f"{k}-shot {strategy}: longest test prompt {longest} bytes (+ up to {max_new} generated)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", nargs="*", default=None, help=f"default: all of {lb.languages()}")
    ap.add_argument("--shots", nargs="*", type=int, default=[], help="also measure K-shot prompts (line format)")
    ap.add_argument("--format", default="line", choices=lb.FORMATS, help="answer format (word: icl/word_format.py)")
    ap.add_argument("--run", default="baseline", help="key of 'runs' in configs/lora.json (its training prompt and max_seq_bytes)")
    args = ap.parse_args(argv)
    for lang in args.lang or lb.languages():
        check(lang, args.shots, args.format, args.run)


if __name__ == "__main__":
    main()
