"""Small-data capacity test (diagnostic, 3 Dec): can Bolmo 1B + LoRA learn Tsez IGT from 256 sentences, and is
the limit the amount of training (epochs) or the LoRA scope (q/v only vs every linear layer of the global
transformer)?

Why: the multilingual 3-shot adapter does not reproduce its own training data (Tsez train-sample morpheme
accuracy 19.5 vs test 18.8; seen-word accuracy 23 vs a dictionary's 82; multilingual/README.md, diagnostics).

Design (two training runs give the four conditions):
    run qv          LoRA r16 on q_proj, v_proj of the 16 global layers (the existing runs' scope)
    run all-linear  LoRA r16 on q, k, v, o and gate, up, down of the 16 global layers
Each run trains 20 epochs with a CONSTANT learning rate after 10 warmup steps, so the epoch-3 checkpoint of
the 20-epoch run is the same model a 3-epoch run would be (no decay that depends on the total length).
    epochs 3, 5, 10, 15, 20: teacher-forced loss by region on the 256 training rows and the dev subset
    epochs 3, 20 (and 0, the base model without LoRA, once for both runs): generation on both
Everything else is fixed and equal: the same 256 Tsez training rows (seeded), the same 100 dev rows (seeded),
seed 42, lr 2e-4, effective batch 16 (1 x 16 accumulation), r 16, alpha 32, dropout 0.05, weight decay 0.01,
gradient clipping 1.0, max 4096 bytes, the 3-shot all-in-one prompt and training objective of the existing
runs (loss on the answer bytes and <eos> only).

Retrieval pool control: the 3 in-context examples come ONLY from the 256 training rows (word overlap, the
retriever of icl/run_icl.py). A training row never sees itself or a row with the same text; dev rows see the
256 rows (none has dev or test text). So no Tsez data outside the 256 rows reaches the model.

The 256 rows are drawn from the Tsez ICL pool (lb.example_pool: train rows with all fields, a gloss tag, 3+
words, text <= 60 characters, gloss <= 100 characters, no dev/test text), so that every training row can also
be an in-context example, as in the existing runs. They are therefore shorter than average training rows; the
100 dev rows are a seeded sample of all dev rows (not filtered).

Not a controlled comparison with the existing runs (those used a linear decay schedule, all Tsez rows, and
three languages). Limits: one seed; the two scopes differ in the number of trainable parameters as well as in
where they are (both are recorded); 256 rows are easier to memorise than the full data, so success here does
not show that the full data fits; 20 epochs is not shown to be enough (if the loss still falls at epoch 20, the
model has not converged); the small retrieval pool gives less similar examples than the full pool.

Usage (Colab, from the repository root; capacity/capacity_test.ipynb):
    python capacity/capacity_test.py train --scope qv          # resumable; evaluates at its checkpoints
    python capacity/capacity_test.py train --scope all-linear
    python capacity/capacity_test.py base                      # epoch 0: the base model, once
    python capacity/capacity_test.py train --scope qv --smoke  # pipeline check: 8 rows, 2 steps
Outputs: <Drive>/igt-lora/capacity/<run>/ (checkpoints, logs, eval/) and a zip of the small files.
Score on CPU: python capacity/score_capacity.py <unzipped folder> [<more folders>]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "multilingual"))
import diagnostics as dg  # noqa: E402  (region losses; also registers its stop rule, harmless here)

ml, lb, af, rz = dg.ml, dg.lb, dg.af, dg.rz
icl = lb.icl

LANG = "tsez"
STRATEGY, FMT = "all_in_one", "line"
SHOTS = 3
N_TRAIN, N_DEV = 256, 100
SEED = 42
EPOCHS = 20
LOSS_EPOCHS = (3, 5, 10, 15, 20)
GEN_EPOCHS = (3, 20)
WARMUP_STEPS = 10
SCOPES = {
    "qv": r"model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",  # = configs/lora.json adapter.target_modules_regex
    "all-linear": r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
}
# Follow-up (5 Dec): is it WHERE the parameters are or HOW MANY? Same test, other scopes. alpha = 2 r as r16/alpha 32.
# Parameter counts (16 global layers, hidden 2048, feed-forward 8192): q/v r92 and attention r46 have exactly the
# all-linear count, 12,058,624; feed-forward only has fewer at r16 (7,864,320) and
# nearly as many at r24 (11,796,480).
EXTRA_SCOPES = {
    "qv-r92": (SCOPES["qv"], 92),
    "attn-r46": (r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)", 46),
    "ffn": (r"model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)", 16),
    "ffn-r24": (r"model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)", 24),  # 11,796,480: close to all-linear
}
ALL_SCOPES = {**{k: (v, 16) for k, v in SCOPES.items()}, **EXTRA_SCOPES}
RESUME_EVERY = 20


# ============================================================================ settings and data (no torch)


def settings(scope: str) -> dict:
    """configs/lora.json '3shot' settings with this test's overrides: scope, constant LR, 20 epochs."""
    if scope not in ALL_SCOPES:
        raise SystemExit(f"--scope: choose from {list(ALL_SCOPES)}")
    cfg = lb.load_config()
    s = lb.run_settings(cfg, "3shot", STRATEGY, LANG, SEED, FMT)
    a, tr = s["adapter"], s["training"]
    if scope == "qv" and a["target_modules_regex"] != SCOPES["qv"]:
        raise AssertionError("the qv scope must be the existing runs' regex")
    a["target_modules_regex"], r = ALL_SCOPES[scope]
    if r != a["r"]:
        a["r"], a["lora_alpha"] = r, 2 * r
    tr.update({"num_train_epochs": EPOCHS, "lr_scheduler_type": "constant_with_warmup", "warmup_steps": WARMUP_STEPS,
               "warmup_ratio": None, "eval_every_epochs": None, "resume_every_steps": RESUME_EVERY})
    s.update({"scope": scope, "run_id": f"capacity_{LANG}{N_TRAIN}_{scope}_r{a['r']}_lr{lb.fmt_lr(tr['learning_rate'])}"
                                         f"_const_ep{EPOCHS}_s{SEED}",
              "n_train": N_TRAIN, "n_dev": N_DEV, "loss_epochs": list(LOSS_EPOCHS), "gen_epochs": list(GEN_EPOCHS)})
    return s


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """A seeded sample of n rows, in their original order (deterministic for a fixed input order)."""
    if n >= len(rows):
        return list(rows)
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in idx]


class SubsetPrompt:
    """row -> 3-shot prompt with examples retrieved from the training subset only (icl.Retriever, as
    lb.RetrievedPrompt). A training row (same id and text) never sees itself or a row with the same text
    (Retriever exclude_self). Dev rows are not excluded by id, because Tsez reuses ids across splits; the pool
    holds no dev or test text, so they cannot see themselves."""

    def __init__(self, pool: list[dict], k: int = SHOTS):
        self.template = lb.load_templates(LANG, FMT)[STRATEGY]
        self.name = lb.lang_info(LANG)["language_name"]
        self.k, self.retriever = k, icl.Retriever(pool)
        self.keys = {af.row_key(r) for r in pool}

    def examples(self, r: dict) -> list[dict]:
        return self.retriever.select(r, self.k, exclude_self=af.row_key(r) in self.keys)[0]

    def __call__(self, r: dict) -> str:
        filled = rz.add_examples(self.template, rz.examples_block(self.examples(r), self.name), self.name)
        return rz.render(filled, original_script=r["text"] or "", translation=r["translation"] or "")


def data(smoke: bool = False) -> dict:
    """The training subset, the dev subset, the prompt and the (prompt, target) examples."""
    pool = lb.example_pool(LANG)  # train rows with the few-shot filters and no dev/test text
    train_rows = sample_rows(pool, 8 if smoke else N_TRAIN, SEED)
    dev_rows = sample_rows(lb._rows(LANG, "dev", None), 4 if smoke else N_DEV, SEED)
    if {rz._one_line(r["text"]) for r in train_rows} & {rz._one_line(r["text"]) for sp in ("dev", "test")
                                                         for r in lb._rows(LANG, sp, None)}:
        raise AssertionError("a training row has dev or test text")
    prompt = SubsetPrompt(train_rows)
    max_bytes = lb.load_config()["runs"]["3shot"]["max_seq_bytes"]
    train_ex, train_rep = lb.prepare_examples(train_rows, STRATEGY, prompt, max_bytes, FMT)
    dev_ex, dev_rep = lb.prepare_examples(dev_rows, STRATEGY, prompt, max_bytes, FMT)
    return {"train_rows": train_rows, "dev_rows": dev_rows, "prompt": prompt, "train_ex": train_ex,
            "dev_ex": dev_ex, "train_report": train_rep, "dev_report": dev_rep,
            "pool_size_full": len(pool)}


def steps_per_epoch(n_examples: int, accum: int) -> float:
    return n_examples / accum


def epoch_steps(n_examples: int, accum: int, epochs) -> dict[int, int]:
    """{epoch: optimizer step at its end}. 256 / 16 = 16 steps per epoch, so every epoch ends on a step."""
    return {e: math.ceil(n_examples * e / accum) for e in epochs}


def file_name(scope: str, epoch: int, split: str) -> str:
    """capacity_tsez_<scope>_ep<NN>_<train256|dev>.csv (readable by evaluation/word_diagnosis.py: language at
    position 1, split from the ending)."""
    return f"capacity_{LANG}_{scope}_ep{epoch:02d}_{split}.csv"


def split_label(split: str, n_train: int) -> str:
    return f"train{n_train}" if split == "train" else "dev"


# ============================================================================ evaluation


def evaluate(model, d: dict, out: Path, scope: str, epoch: int, generate: bool, gen_cfg: dict, chrf_cfg: dict,
             meta: dict) -> list[dict]:
    """Region losses on train and dev (always) and generation on both (if generate). Returns loss rows."""
    t0 = time.time()
    rows = []
    for split, exs in (("train", d["train_ex"]), ("dev", d["dev_ex"])):
        acc = dg.region_losses(model, exs)
        tot = sum(v[0] for v in acc.values())
        nb = sum(v[1] for v in acc.values())
        for region, (s, b, ne) in list(acc.items()) + [("all", (tot, nb, len(exs)))]:
            rows.append({"scope": scope, "epoch": epoch, "split": split, "region": region, "examples": ne,
                         "bytes": b, "loss_sum": round(s, 4), "loss_per_byte": round(s / b, 6) if b else None,
                         "dtype": str(model.dtype)})
    if generate:
        for split, rs_ in (("train", d["train_rows"]), ("dev", d["dev_rows"])):
            recs = model.predict_rows(rs_, STRATEGY, d["prompt"], gen_cfg, FMT)
            for rec, r in zip(recs, rs_):
                rec["icl_example_ids"] = " ".join(str(e["id"]) for e in d["prompt"].examples(r))
            dg.write(recs, out / file_name(scope, epoch, split_label(split, len(d["train_rows"]))),
                     {**meta, "epoch": epoch, "split": split, "dtype": str(model.dtype), "diagnostic": True,
                      **lb.chrf_scores(recs, chrf_cfg)})
    # written last: an epoch counts as evaluated only when its losses AND generations are complete
    with (out / "losses.csv").open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)
    print(f"  [eval epoch {epoch}] " + "  ".join(f"{r['split']} {r['region']} {r['loss_per_byte']:.4f}"
                                                 for r in rows if r["region"] in ("all", "gloss"))
          + f"  ({time.time() - t0:.0f}s)", flush=True)
    return rows


def evaluated_epochs(out: Path) -> set[int]:
    f = out / "losses.csv"
    if not f.exists():
        return set()
    with f.open(encoding="utf-8") as fh:
        return {int(r["epoch"]) for r in csv.DictReader(fh)}


def zip_outputs(run_path: Path, name: str) -> Path:
    """Zip the small files (no checkpoints) to /content and copy the zip next to the run on Drive."""
    stage = run_path / "_zip"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    for p in run_path.iterdir():
        if p.is_file():
            shutil.copy(p, stage / p.name)
    for p in (run_path / "eval").glob("*"):
        shutil.copy(p, stage / p.name)
    base = Path("/content") if Path("/content").exists() else run_path.parent
    z = Path(shutil.make_archive(str(base / name), "zip", stage))
    shutil.rmtree(stage, ignore_errors=True)
    if z.parent != run_path.parent:
        shutil.copy(z, run_path.parent / z.name)
    print("Zipped", z, flush=True)
    return z


# ============================================================================ commands


def out_root(args) -> Path:
    if args.out_root:
        return Path(args.out_root)
    cfg = lb.load_config()
    return lb.default_out_root(cfg) / "capacity" if lb.COLAB_DRIVE.is_dir() else ROOT / "outputs" / "capacity"


def cmd_base(args) -> Path:
    """Epoch 0: the base model without LoRA, same prompts, losses and generation (shared by both runs)."""
    cfg = lb.load_config()
    d = data(args.smoke)
    path = out_root(args) / (f"capacity_{LANG}{N_TRAIN}_base_s{SEED}" + ("_smoke" if args.smoke else ""))
    out = path / "eval"
    out.mkdir(parents=True, exist_ok=True)
    if 0 in evaluated_epochs(out):
        print("Epoch 0 already evaluated:", out)
    else:
        model = lb.Bolmo(cfg, None)
        meta = {"run_id": path.name, "language": LANG, "scope": "none (base model)", "shots": SHOTS}
        write_meta(path, {"run_id": path.name, "scope": "base", "model": cfg["model"], "dtype": str(model.dtype),
                          **data_meta(d), "git_sha": rz._git_sha(), "versions": rz._versions()})
        evaluate(model, d, out, "base", 0, True, cfg["generation"], cfg["chrf"], meta)
    return zip_outputs(path, path.name)


def data_meta(d: dict) -> dict:
    return {"language": LANG, "shots": SHOTS, "train_row_ids": [r["id"] for r in d["train_rows"]],
            "dev_row_ids": [r["id"] for r in d["dev_rows"]], "sample_seed": SEED,
            "train_sampled_from": f"lb.example_pool('{LANG}') ({d['pool_size_full']} rows)",
            "retrieval_pool": f"the {len(d['train_rows'])} training rows only (a training row never sees itself or its text)",
            "train_data": d["train_report"], "dev_data": d["dev_report"]}


def write_meta(path: Path, meta: dict) -> None:
    f = path / "run_meta.json"
    if not f.exists():
        f.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_train(args) -> Path:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_constant_schedule_with_warmup

    cfg = lb.load_config()
    s = settings(args.scope)
    tr = s["training"]
    run = lb.RunDir(out_root(args) / (s["run_id"] + ("_smoke" if args.smoke else "")))
    out = run.path / "eval"
    out.mkdir(exist_ok=True)
    print(f"Run {run.path.name} -> {run.path}")
    random.seed(SEED)
    torch.manual_seed(SEED)
    d = data(args.smoke)
    lb._print_report("train", d["train_report"])
    lb._print_report("dev", d["dev_report"])
    model = lb.Bolmo(cfg, s, trainable=True)
    trainable, total = model.trainable_parameters()
    print(f"LoRA scope {args.scope}: {len(model.lora_modules)} modules; trainable {trainable:,} / {total:,}; "
          f"dtype {model.dtype}")
    model.check_encoding(d["train_ex"][0]["prompt"], d["train_ex"][0]["target"])
    enc = lb._encode_all(model, d["train_ex"])
    accum = 4 if args.smoke else tr["gradient_accumulation_steps"]
    epochs = 1 if args.smoke else EPOCHS
    loss_ep = (1,) if args.smoke else LOSS_EPOCHS
    gen_ep = (1,) if args.smoke else GEN_EPOCHS
    at = epoch_steps(len(enc), accum, loss_ep)
    total_steps = math.ceil(len(enc) * epochs / accum)
    order = lb.micro_order(len(enc), epochs, SEED)
    print(f"{len(enc)} train examples, {len(d['dev_ex'])} dev; {total_steps} optimizer steps "
          f"({steps_per_epoch(len(enc), accum):g} per epoch); evaluation at epochs {dict(at)}")
    write_meta(run.path, {**s, "model": cfg["model"], "lora_modules": model.lora_modules,
                          "trainable_parameters": trainable, "total_parameters": total, "dtype": str(model.dtype),
                          "effective_batch_size": accum * tr["per_device_train_batch_size"],
                          "total_optimizer_steps": total_steps, "evaluation_steps": at, **data_meta(d),
                          "prompt_sha256": rz.prompt_sha256(d["prompt"].template),
                          "generation": cfg["generation"], "chrf": cfg["chrf"],
                          "git_sha": rz._git_sha(), "versions": rz._versions()})

    params = [p for p in model.base.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim >= 2], "weight_decay": tr["weight_decay"]},
                             {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}],
                            lr=tr["learning_rate"])
    sched = get_constant_schedule_with_warmup(opt, WARMUP_STEPS)
    if tr["gradient_checkpointing"]:
        model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def save_state(dst: Path, step: int, t_start: float) -> None:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.peft.save_pretrained(str(tmp))
        torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "python_rng": random.getstate(), "elapsed_seconds": time.time() - t_start}, tmp / "trainer_state.pt")
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)

    def load(src: Path) -> dict:
        set_peft_model_state_dict(model.peft, load_file(str(src / "adapter_model.safetensors"), device=model.device))
        return torch.load(src / "trainer_state.pt", map_location="cpu", weights_only=False)

    meta = {"run_id": run.path.name, "language": LANG, "scope": args.scope, "shots": SHOTS}
    done = evaluated_epochs(out)
    # a session that died during an evaluation: evaluate the saved checkpoint first
    for e, st in at.items():
        if e not in done and st in run.checkpoints():
            print(f"Evaluating checkpoint of epoch {e} (step {st}), saved before a disconnect")
            load(run.ckpt(st))
            evaluate(model, d, out, args.scope, e, e in gen_ep, cfg["generation"], cfg["chrf"], meta)
    step, elapsed0 = 0, 0.0
    sources = [(st, run.ckpt(st)) for st in run.checkpoints()]
    if run.resume_step() is not None:
        sources.append((run.resume_step(), run.resume_dir))
    if sources:
        step, src = max(sources, key=lambda x: x[0])
        state = load(src)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        elapsed0 = state.get("elapsed_seconds", 0.0)
        run.trim_log(step)
        print(f"Resumed from step {step}; learning rate {sched.get_last_lr()[0]:.2e}")
    by_step = {st: e for e, st in at.items()}
    t_start = time.time() - elapsed0
    while step < total_steps:
        model.base.train()
        group = order[step * accum:(step + 1) * accum]
        n_tok = sum(enc[i]["n_target"] for i in group)
        loss_total = 0.0
        for i in group:
            loss_sum, _ = model.example_loss(enc[i])
            (loss_sum / n_tok).backward()
            loss_total += loss_sum.item()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, tr["max_grad_norm"]).item()
        lr_used = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        epoch = min(step * accum, len(order)) / len(enc)
        run.log_step({"step": step, "epoch": round(epoch, 4), "train_loss": round(loss_total / n_tok, 6),
                      "learning_rate": lr_used, "grad_norm": round(grad_norm, 4),
                      "elapsed_seconds": round(time.time() - t_start, 1)})
        if step % 10 == 0 or step == 1:
            print(f"  step {step}/{total_steps}  epoch {epoch:.2f}  loss {loss_total / n_tok:.4f}  lr {lr_used:.2e}  "
                  f"({time.time() - t_start:.0f}s)", flush=True)
        if step in by_step:
            e = by_step[step]
            save_state(run.ckpt(step), step, t_start)
            if e not in evaluated_epochs(out):
                evaluate(model, d, out, args.scope, e, e in gen_ep, cfg["generation"], cfg["chrf"], meta)
        elif step % RESUME_EVERY == 0:
            save_state(run.resume_dir, step, t_start)
    print(f"Training done: {run.path}")
    return zip_outputs(run.path, run.path.name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "base"])
    ap.add_argument("--scope", choices=list(ALL_SCOPES), help="train: LoRA scope")
    ap.add_argument("--out-root", default=None, help="default: <Drive>/igt-lora/capacity on Colab, else outputs/capacity")
    ap.add_argument("--smoke", action="store_true", help="pipeline check: 8 rows, 4 dev rows, 2 steps; not a result")
    args = ap.parse_args(argv)
    if args.command == "train" and not args.scope:
        raise SystemExit(f"train needs --scope ({', '.join(ALL_SCOPES)})")
    return cmd_train(args) if args.command == "train" else cmd_base(args)


if __name__ == "__main__":
    main()
