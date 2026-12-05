"""Input-script ablation (4 Dec): does glossing from the native script limit Bolmo 1B + LoRA?

Three conditions, one language at a time (Tsez, Jejueo), everything else equal:
    A  native script -> transliteration + gloss   the existing '3shot' LoRA run (lora/lora_bolmo.py --run 3shot);
                                                  not trained here, its test predictions are in results/lora/<lang>/
    B  native script -> gloss                     this script, --cond B ('gloss-from-native')
    C  Latin transliteration -> gloss             this script, --cond C ('gloss-from-translit'): the input of
                                                  prior glossing work (e.g. SIGMORPHON 2023), from the gold
                                                  transliteration of the dataset
How to read it: B vs A = the effect of also writing the transliteration; C vs B = the effect of the input script
(native vs Latin) when the output is the same gloss line.

Equal to A (configs/lora.json '3shot', the settings of results/lora/<lang>/*_train3shotret_s42):
- the same training rows (train split minus rows whose text occurs in dev or test, minus rows with an empty
  field), the same seed, order, LoRA (r16, alpha 32, dropout 0.05, q/v of the 16 global layers), lr 2e-4,
  3 epochs, linear decay with 3% warmup, effective batch 16, weight decay, clipping, max 4096 bytes;
- the same 3 in-context examples for every row: retrieved by word overlap on the native-script text exactly as
  A (lb.RetrievedPrompt: same pool, retriever and order; a training row never sees itself), so only how the
  examples and the sentence are SHOWN differs;
- the same checkpoints (every 0.5 epoch) and selection by minimum validation loss (A's loss-selected step was
  its last step for both Tsez and Jejueo);
- the same generation settings (greedy), test split, output columns and scorer.
Different, by design: the prompt (prompts/gloss_from_native.txt, gloss_from_translit.txt: A's prompt with the
transliteration step removed, and for C the native-script line replaced by the transliteration), the target
(' <gloss>' instead of ' <transliteration>\\nGloss: <gloss>'), and the completion rule (one line).
Cheaper than A: dev is scored by validation loss only at each checkpoint; generation runs once, on test (and
on dev with --with-dev), with the selected checkpoint. Validation losses are NOT comparable with A's (other
targets); only the generated glosses are compared.

Usage (Colab, repository root; input_ablation/input_ablation.ipynb):
    python input_ablation/input_ablation.py --lang tsez --cond B            # train, select, predict test, zip
    python input_ablation/input_ablation.py --lang tsez --cond B --smoke    # pipeline check, not a result
Resumable: run the same command again after a disconnect.
Outputs: <Drive>/igt-lora/input_ablation/<lang>/<run_id>/ and a zip of the small files (no adapters).
"""
from __future__ import annotations

import argparse
import math
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lora"))
import lora_bolmo as lb  # noqa: E402

rz = lb.rz
HERE = Path(__file__).resolve().parent
STRATEGY, FMT, RUN = "all_in_one", "line", "3shot"  # A's settings
CONDITIONS = {
    "B": {"name": "gloss-from-native", "prompt": "prompts/gloss_from_native.txt", "field": "text",
          "label": "Original {language} script"},
    "C": {"name": "gloss-from-translit", "prompt": "prompts/gloss_from_translit.txt", "field": "transcription",
          "label": "Transliteration"},
}
LANGS = ("tsez", "jejueo")
STOP_KIND = "single"  # one answer line (rz.is_complete)
LABEL = "\n\nGloss:"


# ============================================================================ settings, prompts, examples (no torch)


def settings(lang: str, cond: str) -> dict:
    """A's settings (configs/lora.json '3shot') with this condition's run id."""
    if cond not in CONDITIONS:
        raise SystemExit(f"--cond: choose from {list(CONDITIONS)}")
    if lang not in LANGS:
        raise SystemExit(f"--lang: choose from {LANGS}")
    s = lb.run_settings(lb.load_config(), RUN, STRATEGY, lang, None, FMT)
    a_id = s["run_id"]  # bolmo-1b_<lang>_all_in_one_r16_lr2e-4_train3shotret_s42
    s.update({"condition": cond, "condition_name": CONDITIONS[cond]["name"], "baseline_run_id": a_id,
              "run_id": a_id.replace(f"_{STRATEGY}_", f"_{CONDITIONS[cond]['name']}_")})
    return s


def template(lang: str, cond: str) -> str:
    """The zero-shot prompt of the condition with {language} filled in (ends with 'Gloss:')."""
    t = rz.fill_language(rz.load_prompt(str((HERE / CONDITIONS[cond]["prompt"]).relative_to(ROOT))),
                         lb.lang_info(lang)["language_name"])
    if not t.endswith(LABEL):
        raise ValueError("the prompt must end with 'Gloss:'")
    return t


def input_line(cond: str, language_name: str, value: str) -> str:
    return f"{CONDITIONS[cond]['label'].format(language=language_name)}: {value}"


def fields(cond: str, language_name: str, r: dict) -> str:
    """The input lines of one row: the native script (B) or the transliteration (C), then the translation."""
    return (input_line(cond, language_name, rz._one_line(r.get(CONDITIONS[cond]["field"])))
            + f"\nEnglish translation: {rz._one_line(r.get('translation'))}\n")


def examples_block(cond: str, language_name: str, examples: list[dict]) -> str:
    """The examples in exactly the field and answer format the sentence gets (as rz.examples_block)."""
    return "\n\n".join(f"{fields(cond, language_name, e)}Gloss: {rz._one_line(e['glosses'])}" for e in examples)


class ConditionPrompt:
    """row -> 3-shot prompt of condition B or C, with A's retrieved examples (lb.RetrievedPrompt on the native
    script: same pool, retriever, order; a training row never sees itself). Built like rz.add_examples:
        <header and instructions> <example 1..3> <input lines of the row> Gloss:"""

    def __init__(self, lang: str, cond: str, pool: list[dict] | None = None, k: int = 3):
        self.lang, self.cond, self.k = lang, cond, k
        self.name = lb.lang_info(lang)["language_name"]
        self.template = template(lang, cond)
        self.retrieved = lb.RetrievedPrompt(lb.load_templates(lang, FMT)[STRATEGY], self.name,
                                            pool if pool is not None else lb.example_pool(lang), k)
        placeholder = (input_line(cond, self.name, "{" + ("original_script" if cond == "B" else "transliteration")
                                  + "}") + "\nEnglish translation: {translation}\n")
        if self.template.count(placeholder) != 1:
            raise ValueError("the prompt must hold the input and translation lines once")
        self.instructions = self.template.replace(placeholder, "")[: -len(LABEL)].rstrip()

    def examples(self, r: dict) -> list[dict]:
        return self.retrieved.examples(r)

    def __call__(self, r: dict) -> str:
        block = examples_block(self.cond, self.name, self.examples(r))
        return f"{self.instructions}\n\n{block}\n\n{fields(self.cond, self.name, r)}Gloss:"


def target(r: dict) -> str:
    return " " + rz._one_line(r.get("glosses"))


def build_examples(rows: list[dict], cond: str, make_prompt, max_bytes: int) -> tuple[list[dict], dict]:
    """(prompt, target) pairs for A's usable rows (lb.usable: all fields non-empty, so B, C and A train on the
    same rows) that fit max_bytes, and a report of what was left out."""
    exs = [{"row_id": r["id"], "kind": cond, "prompt": make_prompt(r), "target": target(r)}
           for r in rows if lb.usable(r)]
    kept = [e for e in exs if lb.example_bytes(e) <= max_bytes]
    return kept, {"n_rows": len(rows), "n_examples": len(kept),
                  "dropped_empty_field": [r["id"] for r in rows if not lb.usable(r)],
                  "dropped_not_word_aligned": [],
                  "dropped_too_long": [e["row_id"] for e in exs if lb.example_bytes(e) > max_bytes],
                  "max_example_bytes": max((lb.example_bytes(e) for e in exs), default=0), "max_seq_bytes": max_bytes}


def parse(raw: str) -> tuple[str, str]:
    """(gloss, parse_status): the first non-empty line of the completion, nothing repaired."""
    gloss = rz.parse_single(raw) if raw.strip() else ""
    return gloss, "ok" if gloss else "empty_gloss"


def records(rows: list[dict], outs: list[tuple[str, int, bool]], make_prompt) -> list[dict]:
    """Same columns as A's prediction CSVs; no transliteration is predicted (empty)."""
    recs = []
    for r, (raw, n_new, trunc) in zip(rows, outs):
        gloss, status = parse(raw)
        recs.append({**rz._gold(r), "pred_transliteration": "", "pred_gloss": gloss, "parse_status": status,
                     "truncated": trunc, "raw_output": raw, "n_new_tokens": n_new,
                     "icl_example_ids": " ".join(str(e["id"]) for e in make_prompt.examples(r))})
    return recs


def train_rows(lang: str, smoke: bool) -> tuple[list[dict], list[dict]]:
    """(all train rows, A's training rows: minus rows with dev or test text)."""
    rows = lb._rows(lang, "train", 32 if smoke else None)
    return rows, lb.without_dev_test_texts(rows, lang)


def out_root(args) -> Path:
    if args.out_root:
        return Path(args.out_root)
    cfg = lb.load_config()
    return lb.default_out_root(cfg) / "input_ablation" if lb.COLAB_DRIVE.is_dir() else ROOT / "outputs" / "input_ablation"


def zip_outputs(run_path: Path) -> Path:
    """Zip the small files (no checkpoints) to /content and copy the zip next to the run."""
    stage = run_path / "_zip"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    for p in run_path.iterdir():
        if p.is_file():
            shutil.copy(p, stage / p.name)
    for p in (run_path / "predictions").glob("*"):
        shutil.copy(p, stage / p.name)
    base = Path("/content") if Path("/content").exists() else run_path.parent
    z = Path(shutil.make_archive(str(base / run_path.name), "zip", stage))
    shutil.rmtree(stage, ignore_errors=True)
    if z.parent != run_path.parent:
        shutil.copy(z, run_path.parent / z.name)
    print("Zipped", z, flush=True)
    return z


# ============================================================================ training and prediction


def run(args) -> Path:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_linear_schedule_with_warmup

    cfg = lb.load_config()
    s = settings(args.lang, args.cond)
    tr = s["training"]
    rd = lb.RunDir(out_root(args) / args.lang / (s["run_id"] + ("_smoke" if args.smoke else "")))
    print(f"Run {rd.path.name} -> {rd.path}")
    seed = tr["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    make_prompt = ConditionPrompt(args.lang, args.cond)
    all_rows, rows = train_rows(args.lang, args.smoke)
    print(f"Left out {len(all_rows) - len(rows)} train rows whose text also occurs in dev or test")
    dev_rows = lb._rows(args.lang, "dev", 4 if args.smoke else None)
    train_ex, train_rep = build_examples(rows, args.cond, make_prompt, tr["max_seq_bytes"])
    dev_ex, dev_rep = build_examples(dev_rows, args.cond, make_prompt, tr["max_seq_bytes"])
    lb._print_report("train", train_rep)
    lb._print_report("dev (validation loss)", dev_rep)

    model = lb.Bolmo(cfg, s, trainable=True)
    trainable, total = model.trainable_parameters()
    print(f"LoRA on {len(model.lora_modules)} modules; trainable {trainable:,} / {total:,}; dtype {model.dtype}")
    model.check_encoding(train_ex[0]["prompt"], train_ex[0]["target"])
    train_enc, dev_enc = lb._encode_all(model, train_ex), lb._encode_all(model, dev_ex)
    accum, epochs = tr["gradient_accumulation_steps"], tr["num_train_epochs"]
    if args.smoke:
        accum, epochs = 4, 8 / len(train_enc)  # 2 optimizer steps on 8 examples
    total_steps, ckpt_steps = lb.eval_steps(len(train_enc), epochs, accum,
                                            epochs if args.smoke else tr["eval_every_epochs"])
    order = lb.micro_order(len(train_enc), epochs, seed)
    print(f"{len(train_enc)} train / {len(dev_enc)} dev examples; {total_steps} optimizer steps; "
          f"checkpoints at {ckpt_steps}")

    meta_path = rd.path / "run_meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({
            **s, "smoke": args.smoke, "model": cfg["model"], "language_name": make_prompt.name,
            "prompt_file": CONDITIONS[args.cond]["prompt"], "prompt_sha256": rz.prompt_sha256(make_prompt.template),
            "answer_format": "gloss line only", "train_shots": 3, "train_example_selection": "retrieved (as A)",
            "retrieval_pool_size": len(make_prompt.retrieved.retriever.pool),
            "train_rows_left_out_dev_test_text": sorted({r["id"] for r in all_rows} - {r["id"] for r in rows}, key=str),
            "lora_modules": model.lora_modules, "trainable_parameters": trainable, "total_parameters": total,
            "dtype": str(model.dtype), "n_train_examples": len(train_enc), "n_dev_examples": len(dev_enc),
            "train_data": train_rep, "dev_data": dev_rep,
            "effective_batch_size": accum * tr["per_device_train_batch_size"], "total_optimizer_steps": total_steps,
            "checkpoint_steps": ckpt_steps, "checkpoint_evaluation": "validation loss only",
            "selection": "min validation loss (ties: earlier step)", "generation": cfg["generation"],
            "chrf": cfg["chrf"], "git_sha": rz._git_sha(), "versions": rz._versions(),
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    params = [p for p in model.base.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim >= 2], "weight_decay": tr["weight_decay"]},
                             {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}],
                            lr=tr["learning_rate"])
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
                    "python_rng": random.getstate(), "elapsed_seconds": time.time() - t_start}, tmp / "trainer_state.pt")
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)

    def evaluate(step: int, epoch: float) -> None:
        t0 = time.time()
        loss = model.validation_loss(dev_enc)["all"]
        rd.add_metrics({"step": step, "epoch": round(epoch, 4), "val_loss": round(loss, 6), "n_dev": len(dev_enc),
                        "eval_seconds": round(time.time() - t0, 1)})
        print(f"  [eval step {step}] val_loss={loss:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- resume (as lb.cmd_train): evaluate checkpoints a disconnect left without metrics, then continue
    evaluated = {int(m["step"]) for m in rd.metrics()}
    for st in rd.checkpoints():
        if st not in evaluated:
            print(f"Evaluating checkpoint {st}, which has no metrics yet")
            load_adapter(rd.ckpt(st))
            evaluate(st, load_state(rd.ckpt(st))["epoch"])
    step, elapsed0 = 0, 0.0
    sources = [(st, rd.ckpt(st)) for st in rd.checkpoints()]
    if rd.resume_step() is not None:
        sources.append((rd.resume_step(), rd.resume_dir))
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
        rd.trim_log(step)
        print(f"Resumed from step {step}")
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
        lr_used = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        epoch = min(step * accum, len(order)) / len(train_enc)
        rd.log_step({"step": step, "epoch": round(epoch, 4), "train_loss": round(loss_total / n_tok, 6),
                     "learning_rate": lr_used, "grad_norm": round(grad_norm, 4),
                     "elapsed_seconds": round(time.time() - t_start, 1)})
        if step % 10 == 0 or step == 1:
            print(f"  step {step}/{total_steps}  epoch {epoch:.2f}  loss {loss_total / n_tok:.4f}  lr {lr_used:.2e}  "
                  f"({time.time() - t_start:.0f}s)", flush=True)
        if step in ckpt_steps:
            save_state(rd.ckpt(step), step, epoch, t_start)
            evaluate(step, epoch)
        elif resume_every and step % resume_every == 0:
            save_state(rd.resume_dir, step, epoch, t_start)
    print("Training done")

    # ---- selection (min validation loss) and generation with the selected checkpoint
    metrics = sorted(rd.metrics(), key=lambda m: int(m["step"]))
    best = min(metrics, key=lambda m: (float(m["val_loss"]), int(m["step"])))
    sel = {"loss": {k: best[k] for k in ("step", "epoch", "val_loss")}, "rule": "min validation loss"}
    (rd.path / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    sel_step = int(best["step"])
    print(f"Selected step {sel_step} (validation loss {best['val_loss']})")
    load_adapter(rd.ckpt(sel_step))
    model.base.eval()
    for split in ["test"] + (["dev"] if args.with_dev else []):
        out_csv = rd.pred / lb.prediction_name(rd.path.name, "loss-selected", sel_step, 3, split)
        if out_csv.exists():
            print("Already predicted:", out_csv.name)
            continue
        split_rows = lb._rows(args.lang, split, 4 if args.smoke else None)
        t0 = time.time()
        outs = model.generate([make_prompt(r) for r in split_rows], STOP_KIND, cfg["generation"]["max_new_bytes"],
                              cfg["generation"]["batch_size"])
        recs = records(split_rows, outs, make_prompt)
        rz.write_outputs(recs, out_csv, {
            "run_id": rd.path.name, "language": args.lang, "condition": args.cond,
            "condition_name": CONDITIONS[args.cond]["name"], "baseline_run_id": s["baseline_run_id"],
            "selection": "loss-selected", "step": sel_step, "split": split, "shots": 3,
            "example_selection": "retrieved (as A)", "adapter": s["adapter"], "training": s["training"],
            "generation": cfg["generation"], "dtype": str(model.dtype), **lb.chrf_scores(recs, cfg["chrf"]),
            "transliteration_note": "not predicted in this condition (empty)", "git_sha": rz._git_sha(),
            "runtime_seconds": round(time.time() - t0, 1), "versions": rz._versions()})
        print(f"Wrote {out_csv.name} ({len(recs)} rows, {time.time() - t0:.0f}s)", flush=True)
    return zip_outputs(rd.path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=LANGS)
    ap.add_argument("--cond", required=True, choices=list(CONDITIONS),
                    help="B: native script -> gloss; C: Latin transliteration -> gloss")
    ap.add_argument("--with-dev", action="store_true", help="also generate dev predictions (selected checkpoint)")
    ap.add_argument("--out-root", default=None,
                    help="default: <Drive>/igt-lora/input_ablation on Colab, else outputs/input_ablation")
    ap.add_argument("--smoke", action="store_true", help="pipeline check: 2 steps, 4 dev and 4 test rows; not a result")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
