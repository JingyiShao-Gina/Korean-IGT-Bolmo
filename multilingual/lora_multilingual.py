"""Multilingual LoRA: ONE adapter trained on several languages at once (all-in-one; zero-shot or 3-shot prompt).

Experiment (2 Dec): does a shared adapter help, especially the small Jejueo set (704 train rows), compared
with the monolingual LoRA runs (one adapter per language, `lora/lora_bolmo.py --run baseline`)?

This script does NOT change lora/lora_bolmo.py. It imports it and reuses its prompts, data filters,
encoding, model wrapper (loss, generation, parsing), checkpoint schedule, selection rules and output
format, so the only differences from the monolingual baseline are:
  - the training set is the union of the languages' training sets (optionally upsampled, see --upsample);
  - each row keeps its OWN language's zero-shot all-in-one prompt ("Language: Ainu", ...);
  - dev evaluation and test prediction are done per language;
  - checkpoint selection uses the macro average over languages (each language counts equally):
      loss rule: mean of the per-language dev losses; chrF rule: mean of the per-language dev gloss chrF++.
Everything else (r16, alpha 32, lr 2e-4, 3 epochs, effective batch 16, max_seq_bytes 2048, seed 42,
no dev/test-text filtering) is the monolingual baseline of configs/lora.json.

Usage (Colab, from the repository root; see multilingual/README.md and multilingual/lora_multilingual.ipynb):
    python multilingual/lora_multilingual.py train   --smoke          # pipeline check, not a result
    python multilingual/lora_multilingual.py train                    # resumable
    python multilingual/lora_multilingual.py select
    python multilingual/lora_multilingual.py predict                  # test, both selection rules, all languages
    python multilingual/lora_multilingual.py export                   # -> results/multilingual/<run_id>/
Options: --langs ainu tsez jejueo (default), --upsample jejueo=5 (default: none), --eval-every 1.0 (epochs),
         --train-only korean (extra languages used for training only: no dev evaluation, not in checkpoint
         selection, no test predictions; so the run compares directly with the --langs-only run),
         --shots 0 (default) or 3.
--shots 3 = the monolingual `--run 3shot` (configs/lora.json) for every language: each row's prompt gets the 3
most similar train rows OF ITS OWN LANGUAGE (word overlap, exactly as icl/run_icl.py; a row never sees itself)
for training, dev and test; train rows whose text is in that language's dev/test are left out; max_seq_bytes
4096. Run id gets "_train3shotret". --shots 0 is the zero-shot run above, unchanged.
--hints tsez jejueo / --aligned tsez jejueo (3 Dec; multilingual/aligned_format.py), two independent switches:
--hints lists the input words with their analyses in the training data in the prompt; --aligned answers one
line per input word (training rows that cannot be written that way keep the line format). With either,
max_seq_bytes is 6144. Run id gets "_hints-<langs>" / "_aligned-<langs>". Without them nothing changes.
predict --split train --sample 200: a diagnostic on training rows (a seeded sample of the rows the run actually
trained on, with the prompts they were trained with).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lora"))
import lora_bolmo as lb  # noqa: E402  (monolingual LoRA code, used read-only)
sys.path.insert(0, str(ROOT / "multilingual"))
import aligned_format as af  # noqa: E402  (word hints and the input-aligned answer format, --hints / --aligned)

rz = lb.rz
STRATEGY = "all_in_one"
FMT = "line"
DEFAULT_LANGS = ("ainu", "tsez", "jejueo")
DEFAULT_EVAL_EVERY = 1.0  # epochs; the monolingual runs use 0.5, but dev generation for 3 languages is slow
SHOT_RUNS = {0: "baseline", 3: "3shot"}  # --shots -> the monolingual run in configs/lora.json whose settings are used
ALIGNED_MAX_SEQ_BYTES = 6144  # --hints / --aligned: the words block adds up to ~1.5 KB to the 3-shot prompt (Tsez)


# ============================================================================ settings (no torch)


def parse_upsample(spec: str | None, langs: list[str]) -> dict[str, int]:
    """'jejueo=5,tsez=2' -> {lang: integer repeat factor}; languages not named keep 1."""
    out = {lang: 1 for lang in langs}
    if not spec or spec.lower() == "none":
        return out
    for part in spec.split(","):
        lang, _, factor = part.partition("=")
        lang = lang.strip()
        if lang not in out:
            raise SystemExit(f"--upsample: {lang!r} is not one of --langs {langs}")
        if not factor.strip().isdigit() or int(factor) < 1:
            raise SystemExit(f"--upsample: factor for {lang} must be a whole number >= 1, got {factor!r}")
        out[lang] = int(factor)
    return out


def run_settings(cfg: dict, langs: list[str], upsample: dict[str, int], seed: int | None,
                 eval_every: float, train_only: list[str] | None = None, shots: int = 0,
                 aligned: list[str] | None = None, hints: list[str] | None = None) -> dict:
    """The monolingual settings (lb.run_settings, run 'baseline' for shots 0, '3shot' for shots 3) plus a
    multilingual run id. langs: evaluated languages; train_only: extra training languages (not evaluated,
    not predicted)."""
    if shots not in SHOT_RUNS:
        raise SystemExit(f"--shots must be one of {sorted(SHOT_RUNS)}, got {shots!r}")
    train_only = list(train_only or [])
    if len(set(langs)) != len(langs) or len(langs) < 2:
        raise SystemExit(f"--langs needs at least two different languages, got {langs}")
    if len(set(train_only)) != len(train_only) or set(train_only) & set(langs):
        raise SystemExit(f"--train-only must differ from --langs and from each other, got {train_only}")
    aligned, hints = list(aligned or []), list(hints or [])
    for name, val in (("--aligned", aligned), ("--hints", hints)):
        if len(set(val)) != len(val) or not set(val) <= set(langs):
            raise SystemExit(f"{name} must be evaluated languages (--langs), each once, got {val}")
    all_langs = list(langs) + train_only
    for lang in all_langs:
        lb.lang_info(lang)
    s = lb.run_settings(cfg, SHOT_RUNS[shots], STRATEGY, langs[0], seed, FMT)
    tr = s["training"]
    tr["eval_every_epochs"] = eval_every
    if aligned or hints:
        tr["max_seq_bytes"] = max(tr["max_seq_bytes"], ALIGNED_MAX_SEQ_BYTES)
    up_tag = "".join(f"_up{lang}{upsample[lang]}" for lang in all_langs if upsample[lang] != 1)
    ev_tag = "" if eval_every == cfg["training"]["eval_every_epochs"] else f"_eval{eval_every:g}"
    tag = "-".join(langs) + "".join(f"+{l}" for l in train_only)  # e.g. ainu-tsez-jejueo+korean
    shot_tag = f"_train{shots}shotret" if shots else ""  # as the monolingual 3-shot run id
    al_tag = (f"_hints-{'-'.join(hints)}" if hints else "") + (f"_aligned-{'-'.join(aligned)}" if aligned else "")
    run_id = (f"bolmo-{cfg['model']['size'].lower()}_multi-{tag}_{STRATEGY}_r{s['adapter']['r']}"
              f"_lr{lb.fmt_lr(tr['learning_rate'])}{up_tag}{ev_tag}{shot_tag}{al_tag}_s{tr['seed']}")
    return {**s, "lang": "multilingual", "langs": list(langs), "train_only": train_only, "train_langs": all_langs,
            "multi_tag": tag, "upsample": upsample, "shots": shots, "aligned": aligned, "hints": hints,
            "run_id": run_id}


def run_path(args, cfg: dict, s: dict) -> Path:
    root = Path(args.out_root) if args.out_root else lb.default_out_root(cfg)
    return root / "multilingual" / (s["run_id"] + ("_smoke" if args.smoke else ""))


def lang_run_id(s: dict, lang: str) -> str:
    """Per-language name used in prediction files: the monolingual pattern with '_multi' before the seed."""
    return s["run_id"].replace(f"multi-{s['multi_tag']}", lang).replace(f"_s{s['training']['seed']}",
                                                                              f"_multi_s{s['training']['seed']}")


def language_prompt(lang: str, shots: int = 0, aligned: bool = False, hints: bool = False):
    """row -> prompt of one language: its zero-shot all-in-one prompt (shots 0), or the same prompt with
    `shots` examples retrieved per row from that language's ICL pool (lb.RetrievedPrompt, as --run 3shot).
    aligned: the input-aligned answer instruction and a words block (af.WordsPrompt). hints: a words block with
    each word's analyses, from the training rows whose text does not occur in dev or test (a training row never
    sees its own group, af.Hints). Without either, the prompt is exactly the one of the runs before 3 Dec."""
    if not aligned and not hints:
        if not shots:
            return lb._zero_shot_prompt(lang, STRATEGY, FMT)
        return lb.train_prompt(lang, STRATEGY, FMT, shots, "retrieved")[0]
    template = lb.load_templates(lang, FMT)[STRATEGY]
    if aligned:
        template = af.aligned_instructions(template)
    name = lb.lang_info(lang)["language_name"]
    base = (lb.RetrievedPrompt(template, name, lb.example_pool(lang), shots) if shots
            else lb.prompt_fn({STRATEGY: template}, STRATEGY, name))
    h = (af.Hints(lb.without_dev_test_texts(lb._rows(lang, "train", None), lang), lb.join_affixes(lang))
         if hints else None)
    return af.WordsPrompt(base, h)


def aligned_examples(rows: list[dict], make_prompt, max_bytes: int, aj: bool, kind: str) -> tuple[list[dict], dict]:
    """(prompt, target) pairs in the input-aligned format for the usable aligned rows, and a report."""
    examples = [{"row_id": r["id"], "kind": kind, "prompt": make_prompt(r), "target": af.target(r, aj)}
                for r in rows if lb.usable(r) and af.aligned_row(r, aj)]
    kept = [ex for ex in examples if lb.example_bytes(ex) <= max_bytes]
    return kept, {"n_rows": len(rows), "n_examples": len(kept),
                  "dropped_too_long": [ex["row_id"] for ex in examples if lb.example_bytes(ex) > max_bytes],
                  "max_example_bytes": max((lb.example_bytes(ex) for ex in examples), default=0)}


def predict_rows(model, rows: list[dict], make_prompt, gen_cfg: dict, fmt: str) -> list[dict]:
    """model.predict_rows for the line format; for the aligned format the same columns, with af's stop rule and
    parser and the word-format byte budget."""
    if fmt != af.KIND:
        return model.predict_rows(rows, STRATEGY, make_prompt, gen_cfg, FMT)
    outs = model.generate([make_prompt(r) for r in rows], af.KIND, gen_cfg["max_new_bytes_word"], gen_cfg["batch_size"])
    recs = []
    for r, (raw, n_new, trunc) in zip(rows, outs):
        translit, gloss, status = af.parse_aligned(raw)
        recs.append({**rz._gold(r), "pred_transliteration": translit, "pred_gloss": gloss,
                     "parse_status": status, "truncated": trunc, "raw_output": raw, "n_new_tokens": n_new})
    return recs


def language_data(lang: str, max_bytes: int, smoke: bool, train_only: bool = False, shots: int = 0,
                  drop_dev_test_text: bool = False, aligned: bool = False, hints: bool = False) -> dict:
    """Train / dev rows and examples of one language with its own all-in-one prompt (language_prompt).
    Each example's 'kind' is set to the language, so Bolmo.validation_loss reports a loss per language.
    train_only: no dev rows (the language is not evaluated). drop_dev_test_text: leave out train rows whose
    text also occurs in that language's dev or test split (as the monolingual 3-shot runs).
    aligned: rows whose input, transcription and gloss have the same number of words get the aligned prompt and
    target; the other rows keep the line format (with the hints block if hints). hints: every row's prompt gets
    the words block with analyses. Dev/test generation uses the prompt of the answer format."""
    make_prompt = language_prompt(lang, shots, False, hints)  # line-format prompt (plain, or with hints)
    aj = lb.join_affixes(lang)
    train_rows = lb._rows(lang, "train", 32 if smoke else None)
    left_out = []
    if drop_dev_test_text:
        kept = lb.without_dev_test_texts(train_rows, lang)
        kept_ids = {r["id"] for r in kept}
        left_out = [r["id"] for r in train_rows if r["id"] not in kept_ids]
        train_rows = kept
    dev_rows = [] if train_only else lb._rows(lang, "dev", 4 if smoke else None)
    if not aligned:
        train_ex, train_rep = lb.prepare_examples(train_rows, STRATEGY, make_prompt, max_bytes, FMT, aj)
        dev_ex, dev_rep = lb.prepare_examples(dev_rows, STRATEGY, make_prompt, max_bytes, FMT, aj)
        al_rep = {}
        gen_prompt, fmt = make_prompt, FMT
    else:
        gen_prompt, fmt = language_prompt(lang, shots, True, hints), af.KIND
        is_al = lambda r: lb.usable(r) and af.aligned_row(r, aj)  # noqa: E731
        reps = {}
        for split, rows in (("train", train_rows), ("dev", dev_rows)):
            a_ex, a_rep = aligned_examples([r for r in rows if is_al(r)], gen_prompt, max_bytes, aj, lang)
            l_ex, l_rep = lb.prepare_examples([r for r in rows if not is_al(r)], STRATEGY, make_prompt, max_bytes,
                                              FMT, aj)
            l_rep["n_rows"] = len(rows)  # so the printed report counts all rows of the split
            l_rep["n_examples"] += a_rep["n_examples"]
            l_rep["dropped_too_long"] += a_rep["dropped_too_long"]
            l_rep["max_example_bytes"] = max(l_rep["max_example_bytes"], a_rep["max_example_bytes"])
            reps[split] = (a_ex + l_ex, l_rep, a_rep["n_examples"])
        (train_ex, train_rep, n_tr), (dev_ex, dev_rep, n_dev) = reps["train"], reps["dev"]
        al_rep = {"train_aligned_examples": n_tr, "dev_aligned_examples": n_dev}
    for ex in train_ex + dev_ex:
        ex["kind"] = lang
    return {"prompt": gen_prompt, "fmt": fmt, "train_ex": train_ex, "dev_ex": dev_ex, "dev_rows": dev_rows,
            "train_rep": train_rep, "dev_rep": dev_rep, "aligned_report": al_rep,
            "pool_size": len(example_pool_of(make_prompt)) if shots else None, "fmt_hints": hints,
            "train_rows_left_out_dev_test_text": left_out}


def example_pool_of(prompt) -> list[dict]:
    return (prompt.base if isinstance(prompt, af.WordsPrompt) else prompt).retriever.pool


def combine_training(data: dict[str, dict], upsample: dict[str, int]) -> list[dict]:
    """Training examples of all languages; a language with factor k appears k times per epoch."""
    out = []
    for lang, d in data.items():
        out.extend(d["train_ex"] * upsample[lang])
    return out


def macro_row(step: int, epoch: float, losses: dict, per_lang: dict[str, dict], seconds: float) -> dict:
    """One metrics.csv row. val_loss / val_gloss_chrfpp / val_transliteration_chrfpp are MACRO averages over the
    languages (the keys lb.select_checkpoints reads); per-language values and the pooled loss are kept too."""
    langs = list(per_lang)
    row = {"step": step, "epoch": round(epoch, 4),
           "val_loss": round(statistics.mean(losses[l] for l in langs), 6),
           "val_gloss_chrfpp": round(statistics.mean(per_lang[l]["gloss_chrfpp"] for l in langs), 4),
           "val_transliteration_chrfpp": round(statistics.mean(per_lang[l]["transliteration_chrfpp"] for l in langs), 4),
           "val_loss_pooled": round(losses["all"], 6), "eval_seconds": round(seconds, 1)}
    for l in langs:
        row[f"val_loss_{l}"] = round(losses[l], 6)
        row[f"val_gloss_chrfpp_{l}"] = per_lang[l]["gloss_chrfpp"]
        row[f"val_transliteration_chrfpp_{l}"] = per_lang[l]["transliteration_chrfpp"]
        row[f"parse_failure_rate_{l}"] = per_lang[l]["parse_failure_rate"]
    return row


def metric_fields(langs: list[str]) -> list[str]:
    fields = ["step", "epoch", "val_loss", "val_gloss_chrfpp", "val_transliteration_chrfpp", "val_loss_pooled",
              "eval_seconds"]
    for l in langs:
        fields += [f"val_loss_{l}", f"val_gloss_chrfpp_{l}", f"val_transliteration_chrfpp_{l}", f"parse_failure_rate_{l}"]
    return fields


class RunDir(lb.RunDir):
    """lb.RunDir with metrics.csv columns for the per-language scores."""

    def __init__(self, path: Path, langs: list[str]):
        super().__init__(path)
        self.METRIC_FIELDS = metric_fields(langs)


# ============================================================================ GPU commands


def evaluate_checkpoint(model, run: RunDir, step: int, epoch: float, data: dict, dev_enc: list[dict],
                        cfg: dict) -> dict:
    t0 = time.time()
    losses = model.validation_loss(dev_enc)  # {"all": pooled, <lang>: per language}
    per_lang = {}
    for lang, d in data.items():
        recs = predict_rows(model, d["dev_rows"], d["prompt"], cfg["generation"], d["fmt"])
        sc = lb.chrf_scores(recs, cfg["chrf"])
        rz.write_outputs(recs, run.dev_pred / f"{lang}_step-{step:06d}.csv",
                         {"split": "dev", "language": lang, "step": step, "epoch": epoch, **sc})
        per_lang[lang] = {**sc, "parse_failure_rate": round(sum(r["parse_status"] != "ok" for r in recs) / len(recs), 4)}
    row = macro_row(step, epoch, losses, per_lang, time.time() - t0)
    run.add_metrics(row)
    langs = " ".join(f"{l}={per_lang[l]['gloss_chrfpp']:.2f}" for l in data)
    print(f"  [eval step {step}] macro val_loss={row['val_loss']:.4f}  macro gloss chrF++={row['val_gloss_chrfpp']:.2f}"
          f"  ({langs})  ({row['eval_seconds']}s)", flush=True)
    return row


def cmd_train(args, cfg) -> Path:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_linear_schedule_with_warmup

    s = settings_from_args(args, cfg)
    tr = s["training"]
    run = RunDir(run_path(args, cfg, s), s["langs"])
    print(f"Run {run.path.name} -> {run.path}")
    seed = tr["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    shots, drop = s["shots"], bool(tr.get("drop_train_rows_with_dev_test_text", False))
    data = {lang: language_data(lang, tr["max_seq_bytes"], args.smoke, lang in s["train_only"], shots, drop,
                                lang in s["aligned"], lang in s["hints"])
            for lang in s["train_langs"]}
    if shots:
        print(f"Prompt: {shots}-shot, examples retrieved per row by word overlap from the row's own language "
              f"(pool rows: { {l: d['pool_size'] for l, d in data.items()} }; a row never sees itself)")
    for lang in s["hints"]:
        print(f"{lang}: word hints in the prompt")
    for lang in s["aligned"]:
        print(f"{lang}: input-aligned answers; aligned examples {data[lang]['aligned_report']}")
    for lang, d in data.items():
        if drop:
            print(f"{lang}: left out {len(d['train_rows_left_out_dev_test_text'])} train rows whose text also occurs in dev or test")
        lb._print_report(f"{lang} train (x{s['upsample'][lang]})", d["train_rep"])
        if lang not in s["train_only"]:
            lb._print_report(f"{lang} dev", d["dev_rep"])
    train_ex = combine_training(data, s["upsample"])
    eval_data = {lang: data[lang] for lang in s["langs"]}  # train-only languages are not evaluated
    dev_ex = [ex for d in eval_data.values() for ex in d["dev_ex"]]

    model = lb.Bolmo(cfg, s, trainable=True)
    trainable, total = model.trainable_parameters()
    print(f"LoRA on {len(model.lora_modules)} modules; trainable {trainable:,} / {total:,} parameters; dtype {model.dtype}")
    model.check_encoding(train_ex[0]["prompt"], train_ex[0]["target"])
    train_enc = lb._encode_all(model, train_ex)
    dev_enc = lb._encode_all(model, dev_ex)

    accum, epochs = tr["gradient_accumulation_steps"], tr["num_train_epochs"]
    if args.smoke:
        accum, epochs = 4, 8 / len(train_enc)  # 2 optimizer steps on 8 examples
    total_steps, ckpt_steps = lb.eval_steps(len(train_enc), epochs, accum,
                                            tr["eval_every_epochs"] if not args.smoke else epochs)
    order = lb.micro_order(len(train_enc), epochs, seed)
    share = {l: round(sum(e["kind"] == l for e in train_ex) / len(train_ex), 4) for l in s["train_langs"]}
    print(f"{len(train_enc)} train examples {share} / {len(dev_enc)} dev examples; {total_steps} optimizer steps; "
          f"checkpoints at {ckpt_steps}")

    meta_path = run.path / "run_meta.json"
    if not meta_path.exists():
        zs = lb.load_zs_config()
        meta = {
            **s, "run_id": run.path.name, "smoke": args.smoke, "model": cfg["model"],
            "experiment": (f"multilingual LoRA (one adapter, all languages), "
                           f"{f'{shots}-shot prompt (examples retrieved per row, own language)' if shots else 'zero-shot prompt'}"
                           ", all-in-one"),
            "train_shots": shots, "train_example_selection": "retrieved" if shots else None,
            "retrieval_pool_size": {l: d["pool_size"] for l, d in data.items()} if shots else None,
            "aligned_langs": s["aligned"], "hints_langs": s["hints"],
            "answer_format": {l: d["fmt"] for l, d in data.items()},
            "aligned_examples": {l: d["aligned_report"] for l, d in data.items() if d["aligned_report"]},
            "train_rows_left_out_dev_test_text": {l: d["train_rows_left_out_dev_test_text"] for l, d in data.items()},
            "selection_note": "val_loss / val_gloss_chrfpp in metrics.csv are macro averages over the languages",
            "dataset_manifests": {l: json.loads(lb.lang_info(l)["manifest_path"].read_text(encoding="utf-8"))
                                  for l in s["train_langs"]},
            "prompt_version": zs["prompt_version"], "prompt_file": zs["prompts"][STRATEGY],
            "prompt_sha256": {l: rz.prompt_sha256(lb.load_templates(l, FMT)[STRATEGY]) for l in s["train_langs"]},
            "train_data": {l: d["train_rep"] for l, d in data.items()},
            "dev_data": {l: d["dev_rep"] for l, d in eval_data.items()},
            "n_train_examples_per_language": {l: len(d["train_ex"]) for l, d in data.items()},
            "train_share_after_upsampling": share,
            "lora_modules": model.lora_modules, "trainable_parameters": trainable, "total_parameters": total,
            "dtype": str(model.dtype), "n_train_examples": len(train_enc), "n_dev_examples": len(dev_enc),
            "effective_batch_size": accum * tr["per_device_train_batch_size"], "total_optimizer_steps": total_steps,
            "checkpoint_steps": ckpt_steps, "generation": cfg["generation"], "chrf": cfg["chrf"],
            "git_sha": rz._git_sha(), "versions": rz._versions(),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    params = [p for p in model.base.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tr["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tr["learning_rate"])
    sched = get_linear_schedule_with_warmup(opt, math.ceil(tr["warmup_ratio"] * total_steps), total_steps)
    if tr["gradient_checkpointing"]:
        model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def load_adapter(src: Path) -> None:
        set_peft_model_state_dict(model.peft, load_file(str(src / "adapter_model.safetensors"), device=model.device))

    def load_state(src: Path) -> dict:
        return torch.load(src / "trainer_state.pt", map_location="cpu", weights_only=False)

    def save_state(dst: Path, step: int, epoch: float, t_start: float) -> None:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.peft.save_pretrained(str(tmp))
        torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step, "epoch": epoch,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "python_rng": random.getstate(), "elapsed_seconds": time.time() - t_start},
                   tmp / "trainer_state.pt")
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)

    # ---- resume (same rules as lora_bolmo.py): evaluate a checkpoint whose evaluation was cut off, then
    # continue from the newest checkpoint or quick resume save
    step, elapsed0 = 0, 0.0
    evaluated = {int(m["step"]) for m in run.metrics()}
    for st in run.checkpoints():
        if st not in evaluated:
            print(f"Evaluating checkpoint {st}, which has no metrics yet")
            load_adapter(run.ckpt(st))
            evaluate_checkpoint(model, run, st, load_state(run.ckpt(st))["epoch"], eval_data, dev_enc, cfg)
    sources = [(st, run.ckpt(st)) for st in run.checkpoints()]
    quick = run.resume_step()
    if quick is not None:
        sources.append((quick, run.resume_dir))
    if sources:
        step, src = max(sources, key=lambda x: x[0])
        load_adapter(src)
        state = load_state(src)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        elapsed0 = state.get("elapsed_seconds", 0.0)
        run.trim_log(step)
        print(f"Resumed from step {step} ({'quick resume save' if src == run.resume_dir else 'checkpoint'})")

    resume_every = 0 if args.smoke else int(tr.get("resume_every_steps", 0))
    t_start = time.time() - elapsed0
    while step < total_steps:
        model.base.train()
        group = order[step * accum:(step + 1) * accum]
        n_tok = sum(train_enc[i]["n_target"] for i in group)
        loss_total = 0.0
        for i in group:
            loss_sum, _ = model.example_loss(train_enc[i])
            (loss_sum / n_tok).backward()
            loss_total += loss_sum.item()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, tr["max_grad_norm"]).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        epoch = min(step * accum, len(order)) / len(train_enc)
        lr_used = sched.get_last_lr()[0]
        run.log_step({"step": step, "epoch": round(epoch, 4), "train_loss": round(loss_total / n_tok, 6),
                      "learning_rate": lr_used, "grad_norm": round(grad_norm, 4),
                      "elapsed_seconds": round(time.time() - t_start, 1)})
        if step % 10 == 0 or step == 1:
            print(f"  step {step}/{total_steps}  epoch {epoch:.2f}  loss {loss_total / n_tok:.4f}  "
                  f"lr {lr_used:.2e}  ({time.time() - t_start:.0f}s)", flush=True)
        if step in ckpt_steps:
            save_state(run.ckpt(step), step, epoch, t_start)
            evaluate_checkpoint(model, run, step, epoch, eval_data, dev_enc, cfg)
        elif resume_every and step % resume_every == 0:
            save_state(run.resume_dir, step, epoch, t_start)
    print(f"Training done: {run.path}")
    return run.path


def cmd_select(args, cfg) -> dict:
    s = settings_from_args(args, cfg)
    run = RunDir(run_path(args, cfg, s), s["langs"])
    sel = lb.select_checkpoints(run.metrics())
    sel["note"] = "loss = lowest macro-average dev loss; chrf = highest macro-average dev gloss chrF++"
    (run.path / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(json.dumps(sel, indent=2))
    return sel


def cmd_predict(args, cfg) -> list[Path]:
    import torch

    s = settings_from_args(args, cfg)
    run = RunDir(run_path(args, cfg, s), s["langs"])
    sel_path = run.path / "selection.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else cmd_select(args, cfg)
    rules = ["loss", "chrf"] if args.rule == "both" else [args.rule]
    targets = [(f"{rule}-selected", int(sel[rule]["step"])) for rule in rules]
    shots = s["shots"]  # tested with the prompt it was trained with
    prompts = {lang: language_prompt(lang, shots, lang in s["aligned"], lang in s["hints"]) for lang in s["langs"]}
    fmts = {lang: af.KIND if lang in s["aligned"] else FMT for lang in s["langs"]}
    written, cache = [], {}
    for label, step in targets:
        model = None
        for lang in s["langs"]:
            out_dir = run.pred / lang
            out_dir.mkdir(parents=True, exist_ok=True)
            split_tag = f"{args.split}{args.sample}" if args.split == "train" else args.split
            out_csv = out_dir / lb.prediction_name(lang_run_id(s, lang), label, step, shots, split_tag)
            if (step, lang) in cache:  # both rules picked the same checkpoint
                shutil.copy(cache[(step, lang)], out_csv)
                shutil.copy(cache[(step, lang)].with_suffix(".meta.json"), out_csv.with_suffix(".meta.json"))
                written.append(out_csv)
                continue
            if model is None:
                model = lb._load_for_checkpoint(cfg, run, step)
            rows = (training_sample(s, lang, args.sample, args.smoke) if args.split == "train"
                    else lb._rows(lang, args.split, 4 if args.smoke else args.limit))
            t0 = time.time()
            recs = predict_rows(model, rows, prompts[lang], cfg["generation"], fmts[lang])
            if shots:  # which examples each row saw (most similar last), as in the ICL output files
                for rec, r in zip(recs, rows):
                    rec["icl_example_ids"] = " ".join(str(e["id"]) for e in prompts[lang].examples(r))
            meta = {"run_id": run.path.name, "language": lang, "strategy": STRATEGY, "answer_format": fmts[lang],
                    "selection": label, "step": step, "split": args.split, "limit": args.limit, "model": cfg["model"],
                    "train_sample": ({"n": len(rows), "seed": SAMPLE_SEED, "of": "rows the run trained on"}
                                     if args.split == "train" else None),
                    "hints": lang in s["hints"],
                    "shots": shots, "train_shots": shots, "example_selection": "retrieved" if shots else None,
                    "multilingual_langs": s["langs"], "train_only_langs": s["train_only"],
                    "upsample": s["upsample"],
                    "adapter": s["adapter"], "training": s["training"], "generation": cfg["generation"],
                    "prompt_version": lb.load_zs_config()["prompt_version"], **lb.chrf_scores(recs, cfg["chrf"]),
                    "git_sha": rz._git_sha(), "runtime_seconds": round(time.time() - t0, 1), "versions": rz._versions()}
            rz.write_outputs(recs, out_csv, meta)
            cache[(step, lang)] = out_csv
            written.append(out_csv)
            print(f"Wrote {out_csv} ({len(recs)} rows; gloss chrF++ {meta['gloss_chrfpp']:.2f})", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return written


SAMPLE_SEED = 42


def training_sample(s: dict, lang: str, n: int, smoke: bool = False, data: dict | None = None) -> list[dict]:
    """A seeded sample of n rows that the run actually trained on (after the dev/test-text filter, the alignment
    split and the length limit), in training-data order. Their prompts are rebuilt exactly as in training.
    data: the language's language_data() if already built (same settings)."""
    tr = s["training"]
    d = data if data is not None else language_data(
        lang, tr["max_seq_bytes"], smoke, False, s["shots"], bool(tr.get("drop_train_rows_with_dev_test_text", False)),
        lang in s["aligned"], lang in s["hints"])
    # with --aligned, only the rows trained in the aligned format (the prediction uses the aligned prompt)
    used = {ex["row_id"] for ex in d["train_ex"] if lang not in s["aligned"] or ex["target"].startswith("\n1. ")}
    rows = [r for r in lb._rows(lang, "train", 32 if smoke else None) if r["id"] in used]
    keep = set(r["id"] for r in random.Random(SAMPLE_SEED).sample(rows, min(n, len(rows))))
    return [r for r in rows if r["id"] in keep]


def cmd_export(args, cfg) -> Path:
    """Small shareable files (no adapters) -> results/multilingual/<run_id>/."""
    s = settings_from_args(args, cfg)
    src = run_path(args, cfg, s)
    dst = ROOT / "results" / "multilingual" / src.name
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("run_meta.json", "train_log.csv", "metrics.csv", "selection.json"):
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    if (src / "predictions").exists():
        shutil.copytree(src / "predictions", dst / "predictions", dirs_exist_ok=True)
    if getattr(args, "with_dev", False):
        for p in export_dev_predictions(s, src, dst):
            print(f"  dev predictions: {p.relative_to(dst)}")
        if (src / "diagnostics").exists():
            shutil.copytree(src / "diagnostics", dst / "diagnostics", dirs_exist_ok=True)
    print(f"Exported to {dst}")
    return dst


def export_dev_predictions(s: dict, src: Path, dst: Path) -> list[Path]:
    """--with-dev: the dev predictions of the selected checkpoints (written during training as
    dev_predictions/<lang>_step-NNNNNN.csv), copied to dst/dev_predictions/<lang>/ under the prediction-file
    name pattern (..._<rule>-selected_step<N>[_<K>shot]_dev.csv), so the scoring scripts recognise their
    language and answer format."""
    sel_path = src / "selection.json"
    if not sel_path.exists():
        return []
    sel, out = json.loads(sel_path.read_text()), []
    for rule in ("loss", "chrf"):
        step = int(sel[rule]["step"])
        for lang in s["langs"]:
            f = src / "dev_predictions" / f"{lang}_step-{step:06d}.csv"
            if not f.exists():
                continue
            to = dst / "dev_predictions" / lang / lb.prediction_name(lang_run_id(s, lang), f"{rule}-selected", step,
                                                                     s["shots"], "dev")
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, to)
            if f.with_suffix(".meta.json").exists():
                shutil.copy(f.with_suffix(".meta.json"), to.with_suffix(".meta.json"))
            out.append(to)
    return out


# ============================================================================ CLI


def settings_from_args(args, cfg) -> dict:
    return run_settings(cfg, args.langs, parse_upsample(args.upsample, args.langs + args.train_only), args.seed,
                        args.eval_every, args.train_only, args.shots, getattr(args, "aligned", []),
                        getattr(args, "hints", []))


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "select", "predict", "export", "diagnose"])
    ap.add_argument("--langs", nargs="+", default=list(DEFAULT_LANGS), help=f"default: {' '.join(DEFAULT_LANGS)}")
    ap.add_argument("--train-only", nargs="*", default=[],
                    help="extra training languages, not evaluated or predicted (e.g. korean)")
    ap.add_argument("--upsample", default=None, help="e.g. jejueo=5 (repeat a language's train rows k times per epoch)")
    ap.add_argument("--eval-every", type=float, default=DEFAULT_EVAL_EVERY, help="dev evaluation every N epochs")
    ap.add_argument("--shots", type=int, default=0, choices=sorted(SHOT_RUNS),
                    help="examples in the prompt for training, dev and test: 0 (default, zero-shot) or 3 (retrieved "
                         "per row from the row's own language, as lora_bolmo.py --run 3shot)")
    ap.add_argument("--hints", nargs="*", default=[],
                    help="languages whose prompt lists the input words with their training analyses (e.g. tsez "
                         "jejueo); multilingual/aligned_format.py")
    ap.add_argument("--aligned", nargs="*", default=[],
                    help="languages answered one line per input word, with word hints (e.g. tsez jejueo); "
                         "multilingual/aligned_format.py")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-root", default=None, help="default: Google Drive on Colab, else outputs/lora/")
    ap.add_argument("--smoke", action="store_true", help="tiny pipeline check (2 steps, 4 dev rows); not a result")
    ap.add_argument("--split", default="test", choices=["dev", "test", "train"],
                    help="predict: which split (train = a diagnostic sample of the rows the run trained on)")
    ap.add_argument("--sample", type=int, default=200, help="predict --split train / diagnose: rows per language")
    ap.add_argument("--parts", default="train,dev,oracle,loss",
                    help="diagnose: which diagnostics (multilingual/diagnostics.py): train,dev,oracle,loss")
    ap.add_argument("--with-dev", action="store_true",
                    help="export: also the dev predictions of the selected checkpoints, and diagnostics/")
    ap.add_argument("--rule", default="both", choices=["loss", "chrf", "both"], help="predict: selected checkpoint(s)")
    ap.add_argument("--limit", type=int, default=None, help="predict: only the first N rows per language")
    args = ap.parse_args(argv)
    cfg = lb.load_config()
    if args.command == "diagnose":
        import diagnostics  # noqa: E402  (imports this module; only needed here)
        return diagnostics.run(args, cfg)
    return {"train": cmd_train, "select": cmd_select, "predict": cmd_predict, "export": cmd_export}[args.command](args, cfg)


if __name__ == "__main__":
    main()
