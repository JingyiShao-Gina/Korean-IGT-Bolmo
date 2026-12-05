"""Diagnostics of a trained multilingual adapter with ONE model load (`lora_multilingual.py diagnose`).

Nothing here trains, and nothing here is a result: these numbers explain errors. Run on the selected checkpoint
of a finished run (run A = multilingual 3-shot first), they answer:

1. **Did the model learn its training data?** `train<N>`: normal generation on a seeded sample of N rows per
   language that the run trained on, with the prompts it was trained with (`lora_multilingual.training_sample`).
2. **Dev, normal generation** (`dev`): the dev predictions written during training at that checkpoint, copied,
   but only if this session runs in the same precision as training (run_meta.json `dtype`). Otherwise (e.g. a T4,
   float32, for a run trained in bf16) they are generated again here, so that the oracle below and its normal
   reference come from the same precision. Same rows and scoring as the oracle.
3. **Oracle diagnostic: gold transliteration** (`dev_goldtranslit`). The SAME prompt as the run's normal
   generation, followed by the gold transliteration line and 'Gloss:' (forced); the model generates only the gloss.
   During training the model always saw the gold transliteration before 'Gloss:' (teacher forcing), so this is not
   a train/test prompt mismatch. It measures how much gloss accuracy is lost through transliteration errors
   (error propagation). It does NOT measure the effect of native-script input itself (the input is still the
   original script) and it uses the gold answer, so it is never a result. Line-format languages only (not for
   --aligned languages, whose answer interleaves transliteration and gloss).
4. **Loss by region** (`region_losses.csv`), teacher-forced, on the train sample and on dev: the target bytes are
   split into transliteration, gloss, header (format bytes: ' ', '\\nGloss: ', 'N. ', ' = ', newlines) and the
   end-of-sequence byte; each region's loss is its summed cross-entropy divided by its own number of bytes.
   The per-byte losses are the ones lb.Bolmo.example_loss sums (checked at run time on the first example).

Files go to <run>/diagnostics/<rule>-selected_step<N>/ (on Drive) and are zipped; score them on CPU with
`python multilingual/score_diagnostics.py <unzipped folder>`. The parts can run in separate sessions
(`--parts loss,train`, later `--parts dev,oracle`): files accumulate in the folder, each zip holds all of them,
and diagnostics_meta.json lists every session with its parts and precision.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_multilingual as ml  # noqa: E402

lb, af, rz = ml.lb, ml.af, ml.rz
GOLD_KIND = "gloss_line"
REGIONS = ("transliteration", "gloss", "header", "eos")
PARTS = ("train", "dev", "oracle", "loss")


# ----------------------------------------------------------------------------- oracle: forced gold transliteration


def gold_prefix(r: dict) -> str:
    """What the model is given after 'Transliteration:' in the oracle: the gold transliteration line and the gloss
    label, exactly as in a training target (lb.build_examples: f' {translit}\\nGloss: {gloss}')."""
    translit, _ = lb.answer_fields(r)
    return f" {translit}\nGloss:"


def gloss_line_complete(completion: str) -> bool:
    """The oracle generates only the rest of the gloss line: done at the first newline (or <eos>)."""
    return "\n" in completion


_is_complete = rz.is_complete


def is_complete(kind: str, completion: str) -> bool:
    if kind == GOLD_KIND:
        return gloss_line_complete(completion)
    return _is_complete(kind, completion)


rz.is_complete = is_complete


def parse_oracle(prefix: str, completion: str) -> tuple[str, str, str]:
    """(gold transliteration, predicted gloss, status), parsed from prefix + completion with the line-format parser."""
    return lb.parse_answer(ml.STRATEGY, ml.FMT, prefix + completion)


# ----------------------------------------------------------------------------- loss by region


def target_regions(target: str) -> list[tuple[str, str]]:
    """The target split into (text, region); the texts concatenate to the target exactly."""
    if target.startswith("\n1. "):  # aligned format: '\n1. t = g\n2. t = g'
        out = []
        for k, line in enumerate(target[1:].split("\n")):
            out.append(("\n", "header"))
            m = re.match(r"^(\d+\. )(.*?)( = )(.*)$", line)
            if not m:
                raise ValueError(f"not an aligned target line: {line!r}")
            out += [(m.group(1), "header"), (m.group(2), "transliteration"), (m.group(3), "header"),
                    (m.group(4), "gloss")]
        regions = out
    else:  # line format: ' translit\nGloss: gloss'
        m = re.match(r"^( )(.*)(\nGloss: )(.*)$", target, re.S)
        if not m:
            raise ValueError(f"not a line-format target: {target[:60]!r}")
        regions = [(m.group(1), "header"), (m.group(2), "transliteration"), (m.group(3), "header"),
                   (m.group(4), "gloss")]
    if "".join(t for t, _ in regions) != target:
        raise AssertionError("regions do not rebuild the target")
    return [(t, r) for t, r in regions if t]


def byte_labels(target: str) -> list[str]:
    """One region label per target byte, plus 'eos' for the end-of-sequence byte (the loss positions of
    lb.Bolmo.example_loss, in order)."""
    labels = []
    for text, region in target_regions(target):
        labels += [region] * len(text.encode("utf-8"))
    return labels + ["eos"]


def per_byte_loss(model, ex: dict):
    """Cross-entropy of every target byte (+ eos) of one encoded example: lb.Bolmo.example_loss with
    reduction='none' (same padding, boundary mask and targets)."""
    import math
    torch = model.torch
    n = len(ex["ids"])
    width = math.ceil(n / model.chunk_size) * model.chunk_size
    pad = [model.pad] * (width - n)
    ids = torch.tensor([ex["ids"] + pad], device=model.device)
    expanded = torch.tensor([model.core.tokenizer.expand_byte_ids(ex["ids"]) + pad], device=model.device)
    model.reset_cache()
    with torch.no_grad():
        bmask = model.core.prefill_boundary_prediction_forward(ids, expanded_input_ids=expanded)
        out = model.base(input_ids=ids, expanded_input_ids=expanded, boundary_mask=bmask, use_cache=False)
    logits = out.logits[0, :n - 1].float()
    target = ids[0, 1:n] + model.boundary_offset * bmask[0, 1:n].long()
    start = ex["n_prompt"] - 1
    return torch.nn.functional.cross_entropy(logits[start:], target[start:], reduction="none")


def region_losses(model, examples: list[dict], check_first: bool = True) -> dict[str, list[float]]:
    """{region: [summed loss, bytes, examples]} over examples (dicts with prompt and target)."""
    acc = {r: [0.0, 0, 0] for r in REGIONS}
    model.base.eval()
    for i, ex in enumerate(examples):
        enc = lb.encode_example(ex["prompt"], ex["target"], bos=model.bos, eos=model.eos, offset=model.offset)
        losses = per_byte_loss(model, enc)
        labels = byte_labels(ex["target"])
        if len(labels) != len(losses):
            raise AssertionError(f"{len(labels)} labels for {len(losses)} loss positions")
        if check_first and i == 0:  # must be what training optimised
            with model.torch.no_grad():
                ref, _ = model.example_loss(enc)
            if abs(ref.item() - losses.sum().item()) > 1e-3 * max(1.0, abs(ref.item())):
                raise AssertionError(f"per-byte losses sum to {losses.sum().item()}, example_loss gives {ref.item()}")
        seen = set()
        for lab, v in zip(labels, losses.tolist()):
            acc[lab][0] += v
            acc[lab][1] += 1
            seen.add(lab)
        for lab in seen:
            acc[lab][2] += 1
    return acc


# ----------------------------------------------------------------------------- the runner


def training_dtype(run_dir) -> str | None:
    """The precision the run was trained (and its dev predictions generated) in, from run_meta.json."""
    f = run_dir.path / "run_meta.json"
    return json.loads(f.read_text(encoding="utf-8")).get("dtype") if f.exists() else None


def can_copy_dev(trained: str | None, now) -> bool:
    """Copy the training-time dev predictions only if this session uses the same precision."""
    return trained is not None and str(trained) == str(now)


def write(recs: list[dict], path: Path, meta: dict) -> Path:
    rz.write_outputs(recs, path, meta)
    print(f"Wrote {path.name} ({len(recs)} rows)", flush=True)
    return path


def run(args, cfg) -> Path:
    """lora_multilingual.py diagnose: all parts on one loaded checkpoint; returns the zip."""
    s = ml.settings_from_args(args, cfg)
    tr = s["training"]
    run_dir = ml.RunDir(ml.run_path(args, cfg, s), s["langs"])
    sel_path = run_dir.path / "selection.json"
    if not sel_path.exists():
        raise SystemExit(f"{sel_path} not found: run `select` (notebook section 6) first")
    sel = json.loads(sel_path.read_text())
    rule = "loss" if args.rule == "both" else args.rule
    label, step = f"{rule}-selected", int(sel[rule]["step"])
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    if set(parts) - set(PARTS):
        raise SystemExit(f"--parts: choose from {PARTS}, got {parts}")
    out = run_dir.path / "diagnostics" / (f"{label}_step{step}" + ("_quickcheck" if args.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    gen = cfg["generation"]
    print(f"Diagnostics of {run_dir.path.name}, checkpoint {step} ({label}); parts {parts}; one model load")
    model = lb._load_for_checkpoint(cfg, run_dir, step)
    trained = training_dtype(run_dir)
    print(f"Precision: this session {model.dtype}, training {trained}")
    losses, info = [], {"run_id": run_dir.path.name, "checkpoint": step, "selection": label, "parts": parts,
                        "dtype": str(model.dtype), "training_dtype": trained,
                        "train_sample": args.sample, "sample_seed": ml.SAMPLE_SEED, "languages": {}}
    for lang in s["langs"]:
        t0 = time.time()
        d = ml.language_data(lang, tr["max_seq_bytes"], args.smoke, False, s["shots"],
                             bool(tr.get("drop_train_rows_with_dev_test_text", False)), lang in s["aligned"],
                             lang in s["hints"])
        name = lambda split: lb.prediction_name(ml.lang_run_id(s, lang), label, step, s["shots"], split)  # noqa: E731
        meta = {"run_id": run_dir.path.name, "language": lang, "selection": label, "step": step,
                "answer_format": d["fmt"], "hints": lang in s["hints"], "diagnostic": True,
                "dtype": str(model.dtype), "training_dtype": trained}
        sample = ml.training_sample(s, lang, args.sample, args.smoke, data=d)
        dev_rows = d["dev_rows"][:args.limit] if args.limit else d["dev_rows"]  # --limit: a quick check
        li = {"train_sample_rows": len(sample), "dev_rows": len(dev_rows)}
        if "train" in parts:
            recs = ml.predict_rows(model, sample, d["prompt"], gen, d["fmt"])
            write(recs, out / name(f"train{args.sample}"), {**meta, "split": "train", "sample_seed": ml.SAMPLE_SEED,
                                                           **lb.chrf_scores(recs, cfg["chrf"])})
        if "dev" in parts:
            src = run_dir.dev_pred / f"{lang}_step-{step:06d}.csv"
            dst = out / name("dev")
            if src.exists() and not args.limit and can_copy_dev(trained, model.dtype):
                # written during training by the same predict_rows, same checkpoint, same precision
                shutil.copy(src, dst)
                if src.with_suffix(".meta.json").exists():
                    shutil.copy(src.with_suffix(".meta.json"), dst.with_suffix(".meta.json"))
                li["dev_predictions"] = f"copied from {src.name}"
            else:
                recs = ml.predict_rows(model, dev_rows, d["prompt"], gen, d["fmt"])
                write(recs, dst, {**meta, "split": "dev", **lb.chrf_scores(recs, cfg["chrf"])})
                li["dev_predictions"] = f"generated ({model.dtype})"
        if "oracle" in parts:
            if d["fmt"] != ml.FMT:
                li["oracle"] = "skipped: aligned answer format"
            else:
                rows = dev_rows
                prefixes = [gold_prefix(r) for r in rows]
                outs = model.generate([d["prompt"](r) + p for r, p in zip(rows, prefixes)], GOLD_KIND,
                                      gen["max_new_bytes"], gen["batch_size"])
                recs = []
                for r, p, (raw, n_new, trunc) in zip(rows, prefixes, outs):
                    translit, gloss, status = parse_oracle(p, raw)
                    recs.append({**rz._gold(r), "pred_transliteration": translit, "pred_gloss": gloss,
                                 "parse_status": status, "truncated": trunc, "raw_output": p + raw,
                                 "n_new_tokens": n_new, "forced_prefix": p})
                write(recs, out / name("dev_goldtranslit"),
                      {**meta, "split": "dev", "oracle": "gold transliteration forced after 'Transliteration:'; "
                       "diagnostic of transliteration error propagation, not a result",
                       **lb.chrf_scores(recs, cfg["chrf"])})
        if "loss" in parts:
            ids = {r["id"] for r in sample}
            dev_ids = {r["id"] for r in dev_rows}
            for split, exs in (("train", [e for e in d["train_ex"] if e["row_id"] in ids]),
                               ("dev", [e for e in d["dev_ex"] if e["row_id"] in dev_ids])):
                for fmt_name, group in (("line", [e for e in exs if not e["target"].startswith("\n1. ")]),
                                        ("aligned", [e for e in exs if e["target"].startswith("\n1. ")])):
                    if not group:
                        continue
                    acc = region_losses(model, group)
                    for region, (tot, nb, ne) in acc.items():
                        losses.append({"language": lang, "split": split, "format": fmt_name, "region": region,
                                       "examples": ne, "bytes": nb, "loss_sum": round(tot, 4),
                                       "loss_per_byte": round(tot / nb, 6) if nb else None})
        li["seconds"] = round(time.time() - t0, 1)
        info["languages"][lang] = li
        print(f"{lang}: {li}", flush=True)
    if losses:
        import csv
        for row in losses:
            row["dtype"] = str(model.dtype)
        with (out / "region_losses.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(losses[0]))
            w.writeheader()
            w.writerows(losses)
    meta_path = out / "diagnostics_meta.json"  # one entry per session, so split runs keep their history
    sessions = json.loads(meta_path.read_text()).get("sessions", []) if meta_path.exists() else []
    meta_path.write_text(json.dumps({"sessions": sessions + [info]}, indent=2), encoding="utf-8")
    zip_path = shutil.make_archive(str(Path("/content" if Path("/content").exists() else out.parent)
                                       / f"{run_dir.path.name}_diagnostics"), "zip", out)
    print("Zipped", zip_path)
    return Path(zip_path)
