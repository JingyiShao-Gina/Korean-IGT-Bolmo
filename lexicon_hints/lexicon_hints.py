"""Does giving the model the lexicon fix the bottleneck? Monolingual 3-shot LoRA with word hints (4 Dec).

The diagnostics (multilingual/README.md, evaluation/lexical_analysis.py, capacity/README.md) show that the model
has not learned which gloss goes with which word (Tsez: 24% on seen words vs a dictionary's 83%) and that LoRA on
q/v is too small to fit its training data. Two runs per language, everything else equal:
    E1  --scope all-linear              LoRA on every linear layer of the global transformer, no hints
    E2  --scope all-linear --hints      the same, and the prompt lists each input word with up to 3 analyses
                                        (transliteration = gloss, count) seen for it in training
E2 vs E1 = the effect of the lexicon in the prompt; E1 vs A (the existing q/v run,
results/lora/<lang>/bolmo-1b_<lang>_all_in_one_r16_lr2e-4_train3shotret_s42) = the effect of the LoRA scope.
`--scope qv --hints` is also possible (hints on A's adapter).

Further options (5 Dec), each changing ONE thing against the run without it:
    --seed 43 / 44      the same run with another training seed (run id ends with _s43 / _s44)
    --input latin       the input field holds the gold Latin transcription instead of the original script
                        (diagnostic only: the task gives the original script). Same prompt, same 3 example rows
                        (retrieved on the original script, as A), shown in Latin; hints keyed by the Latin words.
    --input jamo        Hangul syllables decomposed into jamo (Unicode NFD of the Hangul syllable block only), so
                        that stem and suffix boundaries inside a syllable are visible to a byte-level model.
                        Same example rows; hints keyed by the jamo words. Jejueo only.
    --lang ainu         allowed for E1 (all-linear); hints are not meaningful for Ainu (only ~12% of its
                        sentences have as many input words as gloss words) and are refused.
    --answer words      E4 (5 Dec): the answer has one 'N. transliteration = gloss' line per input word
                        (multilingual/aligned_format.py, as lora_multilingual.py --aligned), so the gloss cannot
                        lose or add a word. Why: in E2's Tsez test output 82 of 445 sentences have a different
                        number of gloss words than the gold, and one missing word shifts every later morpheme;
                        scored word by word, the same predictions reach 74.6 instead of 60.5. Training rows whose
                        input, transcription and gloss do not have the same number of words keep the line format
                        (lora_multilingual.language_data); every test row is answered word by word. Original
                        script only. Run id tag '_aligned-<lang>' (evaluation/rescore_loop_stop.py recognises it).
                        Meant for Tsez (435 of 445 test sentences have as many input as gloss words; Jejueo 412 of
                        712).
    --similar           E5 (5 Dec, needs --hints): a word with no analysis in the training data is shown with up to
                        two similar training words instead of only "(not in the training data)": the word with the
                        longest common beginning (likely the same stem) and the one with the longest common ending
                        (likely the same suffixes), each with its most frequent analysis, e.g.
                            4. жедалъхортов: (not in the training data) similar: жедалъ (žedał =
                               DEM1.IIPL.OBL-CONT.ESS); телъхортов (tełxortow = inside-AD.LAT-EMPH)
                        (a Tsez test sentence)
                        Why: with hints, unseen Tsez words drop from 20.2 (E1) to 11.2 (E2), the model seems to give
                        up on words listed as unseen, while a rule built from the same two neighbours glosses 29.1%
                        of them correctly (lexicon_hints/headroom.py). Compared on Hangul decomposed into jamo (a
                        stem-suffix boundary can fall inside a syllable); a common beginning must have at least 2
                        characters (3 jamo for Hangul), a common ending at least 2. Leave-out as for the hints: a
                        training row never sees its own group's words as neighbours. Run id tag '_similar'.
Every option is recorded in run_meta.json and the run id.

Equal to A (configs/lora.json '3shot'): training rows (train minus rows whose text is in dev or test, minus rows
with an empty field), seed and order, the 3 retrieved examples of every row (lb.RetrievedPrompt), the answer
format (' <transliteration>\\nGloss: <gloss>'), r16 / alpha 32 / dropout 0.05, lr 2e-4, 3 epochs, linear decay
with 3% warmup, effective batch 16, checkpoints every 0.5 epoch, greedy generation, test split, output columns.
Different: the LoRA scope (all-linear: q, k, v, o, gate, up, down of the 16 global layers, 12.1M parameters vs
2.1M), and with --hints the words block of multilingual/aligned_format.py (af.Hints; a training row never sees its
own analyses: its group is left out). max_seq_bytes is 6656 for every run here (the hints block adds up to
~2.6 KB; the longest Tsez example with hints has 6,475 bytes), so no row is left out and E1, E2 and A train on
the same rows (checked by the tests).
Cheaper evaluation than A: validation loss at each checkpoint, generation once with the checkpoint of lowest
validation loss (A's rule; A's loss-selected checkpoint was its last), on test (and dev with --with-dev).

Usage (Colab, repository root; lexicon_hints/lexicon_hints.ipynb):
    python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear            # E1
    python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints    # E2
    python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints --seed 43
    python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints --input latin
    python lexicon_hints/lexicon_hints.py --lang jejueo --scope all-linear --hints --input jamo
    python lexicon_hints/lexicon_hints.py --lang ainu --scope all-linear
    python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints --answer words   # E4
    python lexicon_hints/lexicon_hints.py --lang jejueo --scope all-linear --hints --similar      # E5
    ... --smoke                                                                     # pipeline check, not a result
Resumable (run the same command again). Outputs: <Drive>/igt-lora/lexicon_hints/<lang>/<run_id>/ and a zip of the
small files (no adapters).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import shutil
import sys
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "multilingual"))
import lora_multilingual as ml  # noqa: E402  (language_prompt: the 3-shot prompt with or without word hints)

lb, af, rz = ml.lb, ml.af, ml.lb.rz
STRATEGY, FMT, RUN = "all_in_one", "line", "3shot"
LANGS = ("tsez", "jejueo", "ainu")
HINT_LANGS = ("tsez", "jejueo")  # word-aligned enough for hints
INPUTS = ("native", "latin", "jamo")
ANSWERS = ("line", "words")  # words: one line per input word (af.KIND, E4)
SCOPES = {
    "qv": r"model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",  # = configs/lora.json (A)
    "all-linear": r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
}
MAX_SEQ_BYTES = 6656  # longest Tsez example with hints: 6,475 bytes (6144 would leave it out)
WORDS_MAX_SEQ_BYTES = 7168  # --answer words: longest Tsez example with hints 6,820 bytes (6656 would leave it out)


SIMILAR_MAX_SEQ_BYTES = 9728  # --similar: one Tsez training example (row 1978, many unseen words) has 9,591 bytes
#                               (E2: 6,475); the next longest 6,451. Jejueo's longest: 4,306.


# --answer words, generation (fix of 5 Dec). The word-by-word answer starts with a newline right after
# 'Transliteration:'. In the first E4 run (Tsez, seed 42) the trained model produced that newline and stopped at
# once for all 445 test and dev rows (raw output '\n'), although training and validation loss were normal. Every
# format that generates well starts its answer after a space. So generation now puts the start of the answer,
# '\n1.', into the prompt; the model continues with ' <transliteration> = <gloss>' as after any other '.' in
# its training answers, and the prefix is put back before parsing. Training is unchanged.
WORDS_PREFIX = "\n1."
WORDS_KIND = "aligned_prefixed"
_is_complete_before = rz.is_complete


def _is_complete(kind: str, completion: str) -> bool:
    if kind == WORDS_KIND:  # the generated text continues WORDS_PREFIX
        return af.aligned_complete(WORDS_PREFIX + completion)
    return _is_complete_before(kind, completion)


rz.is_complete = _is_complete  # lora_bolmo's stopping rule and truncation flag look it up here


def predict_words(model, rows: list[dict], make_prompt, gen_cfg: dict) -> list[dict]:
    """Generation for --answer words: prompt + WORDS_PREFIX, then the answer parsed with the prefix put back
    (raw_output keeps the full answer, so evaluation/rescore_loop_stop.py re-parses it as before)."""
    outs = model.generate([make_prompt(r) + WORDS_PREFIX for r in rows], WORDS_KIND, gen_cfg["max_new_bytes_word"],
                          gen_cfg["batch_size"])
    recs = []
    for r, (raw, n_new, trunc) in zip(rows, outs):
        full = WORDS_PREFIX + raw
        translit, gloss, status = af.parse_aligned(full)
        recs.append({**rz._gold(r), "pred_transliteration": translit, "pred_gloss": gloss, "parse_status": status,
                     "truncated": trunc, "raw_output": full, "n_new_tokens": n_new})
    return recs


def max_bytes(answer: str, similar: bool) -> int:
    """E1/E2 keep 6656, --answer words 7168, --similar 9728, so that no training row is left out (tests)."""
    return SIMILAR_MAX_SEQ_BYTES if similar else WORDS_MAX_SEQ_BYTES if answer == "words" else MAX_SEQ_BYTES


def settings(lang: str, scope: str, hints: bool, seed: int | None = None, form: str = "native",
             answer: str = "line", similar: bool = False) -> dict:
    """A's settings with this run's scope, hints, seed, input form, answer format and max_seq_bytes."""
    if lang not in LANGS:
        raise SystemExit(f"--lang: choose from {LANGS}")
    if scope not in SCOPES:
        raise SystemExit(f"--scope: choose from {list(SCOPES)}")
    if form not in INPUTS:
        raise SystemExit(f"--input: choose from {INPUTS}")
    if hints and lang not in HINT_LANGS:
        raise SystemExit(f"--hints is not meaningful for {lang} (few sentences have as many input as gloss words)")
    if form == "jamo" and lang != "jejueo":
        raise SystemExit("--input jamo is for Jejueo (Hangul) only")
    if answer not in ANSWERS:
        raise SystemExit(f"--answer: choose from {ANSWERS}")
    if answer == "words" and (lang not in HINT_LANGS or form != "native"):
        raise SystemExit("--answer words: Tsez or Jejueo, original-script input only")
    if similar and (not hints or form != "native"):
        raise SystemExit("--similar needs --hints and the original-script input")
    a = lb.run_settings(lb.load_config(), RUN, STRATEGY, lang, None, FMT)  # A, seed 42
    s = lb.run_settings(lb.load_config(), RUN, STRATEGY, lang, seed, FMT)
    if s["adapter"]["target_modules_regex"] != SCOPES["qv"]:
        raise AssertionError("A's scope must be q/v")
    s["adapter"]["target_modules_regex"] = SCOPES[scope]
    s["training"]["max_seq_bytes"] = max_bytes(answer, similar)
    tag = (("_alllinear" if scope == "all-linear" else "") + ("_hints" if hints else "") + ("_similar" if similar else "")
           + ("" if form == "native" else f"_{form}") + (f"_aligned-{lang}" if answer == "words" else ""))
    if not tag:
        raise SystemExit("this is A (q/v, no hints, original script); it exists already")
    sd = s["training"]["seed"]
    s.update({"scope": scope, "hints": hints, "input_form": form, "answer": answer, "similar": similar,
              "baseline_run_id": a["run_id"],
              "run_id": s["run_id"].replace(f"_s{sd}", f"{tag}_s{sd}")})
    return s


def hangul_jamo(text: str) -> str:
    """Decompose precomposed Hangul syllables (U+AC00-U+D7A3) into conjoining jamo; everything else unchanged."""
    return "".join(unicodedata.normalize("NFD", ch) if "\uac00" <= ch <= "\ud7a3" else ch for ch in text or "")


def transform(r: dict, form: str) -> dict:
    """The row as the model sees it: the input field ('text') in the chosen form. Gold fields are unchanged."""
    if form == "native":
        return r
    if form == "latin":
        return {**r, "text": r.get("transcription") or ""}
    if form == "jamo":
        return {**r, "text": hangul_jamo(r.get("text"))}
    raise ValueError(form)


class FormPrompt:
    """A's 3-shot prompt with the input in another form. The 3 examples of a row are retrieved on the ORIGINAL
    script exactly as A (lb.RetrievedPrompt), so only how the row and its examples are shown changes. With hints,
    the words block lists the words of the transformed input, with analyses counted on the transformed training
    rows (a training row never sees its own; af.Hints). Rows passed in are the original rows."""

    def __init__(self, lang: str, hints: bool, form: str):
        self.form, self.name = form, lb.lang_info(lang)["language_name"]
        self.native = ml.language_prompt(lang, 3, False, False)  # lb.RetrievedPrompt on the original script
        self.template = self.native.template
        self.hints = (af.Hints([transform(r, form) for r in lb.without_dev_test_texts(lb._rows(lang, "train", None), lang)],
                               lb.join_affixes(lang)) if hints else None)

    def examples(self, r: dict) -> list[dict]:
        return self.native.examples(r)

    def __call__(self, r: dict) -> str:
        rt = transform(r, self.form)
        block = rz.examples_block([transform(e, self.form) for e in self.examples(r)], self.name)
        p = rz.render(rz.add_examples(self.template, block, self.name), original_script=rt["text"] or "",
                      translation=rt["translation"] or "")
        if self.hints is None:
            return p
        tail = "Transliteration:"
        return p[: -len(tail)] + self.hints.block(rt) + "\n" + tail


def _lcp(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class SimilarHints(af.Hints):
    """af.Hints, and for a word without analyses (after the leave-out) up to two similar training words with their
    most frequent analysis: the longest common beginning and the longest common ending, compared on jamo for
    Hangul. Only words that still have analyses for this row count as neighbours, so a training row never sees its
    own group's words (the leave-out of af.Hints)."""

    WINDOW = 30  # neighbours in sorted order searched on each side; the longest common prefix is among them
    MIN_END = 2

    def __init__(self, train_rows: list[dict], join_affixes: bool):
        super().__init__(train_rows, join_affixes)
        self._fwd = sorted((hangul_jamo(k), k) for k in self.total)
        self._rev = sorted((hangul_jamo(k)[::-1], k) for k in self.total)

    def _nearest(self, table: list, f: str, row: dict, minimum: int):
        i = bisect.bisect_left(table, (f, ""))
        near = [(_lcp(f, g), k) for g, k in table[max(0, i - self.WINDOW): i + self.WINDOW]]
        for n, k in sorted(near, key=lambda x: (-x[0], x[1])):
            if n < minimum:
                return None
            c = self.candidates(k, row)
            if c:
                return k, c[0]
        return None

    def similar(self, word: str, row: dict) -> list[tuple[str, str, str]]:
        """[(training word, transliteration, gloss)]: the beginning neighbour, then the ending neighbour."""
        k = af.key(word)
        f = hangul_jamo(k)
        out = []
        for hit in (self._nearest(self._fwd, f, row, 3 if f != k else 2),
                    self._nearest(self._rev, f[::-1], row, self.MIN_END)):
            if hit and hit[0] != k and hit[0] not in [o[0] for o in out]:
                out.append((hit[0], hit[1][0], hit[1][1]))
        return out

    def block(self, r: dict) -> str:
        lines = [af.HINTS_HEADER]
        for i, w in enumerate(af.input_words(r.get("text")), 1):
            cands = self.candidates(w, r)
            if cands:
                seen = "; ".join(f"{t}{af.SEP}{g} ({n}x)" for t, g, n in cands)
            else:
                sim = self.similar(w, r)
                seen = af.NOT_SEEN + (" similar: " + "; ".join(f"{k} ({t}{af.SEP}{g})" for k, t, g in sim)
                                      if sim else "")
            lines.append(f"{i}. {w}: {seen}")
        return "\n".join(lines)


@contextmanager
def hints_class(similar: bool):
    """While building prompts, af.Hints is SimilarHints (--similar), so lora_multilingual builds E2's prompt
    with the similar-word hints and nothing else changes."""
    orig = af.Hints
    af.Hints = SimilarHints if similar else orig
    try:
        yield
    finally:
        af.Hints = orig


def prompt(lang: str, hints: bool, form: str = "native"):
    """A's 3-shot retrieved prompt; with hints, the words block before the final 'Transliteration:'.
    form != native: the same prompt with the input field in another form (FormPrompt)."""
    return ml.language_prompt(lang, 3, False, hints) if form == "native" else FormPrompt(lang, hints, form)


def data(lang: str, hints: bool, smoke: bool = False, form: str = "native", answer: str = "line",
         similar: bool = False) -> dict:
    with hints_class(similar):
        return _data(lang, hints, smoke, form, answer, max_bytes(answer, similar))


def _data(lang: str, hints: bool, smoke: bool, form: str, answer: str, mb: int) -> dict:
    all_rows = lb._rows(lang, "train", 32 if smoke else None)
    rows = lb.without_dev_test_texts(all_rows, lang)
    dev_rows = lb._rows(lang, "dev", 4 if smoke else None)
    if answer == "words":  # E4: the word-by-word answer of lora_multilingual.py --aligned, same rows and hints
        ld = ml.language_data(lang, mb, smoke, False, 3, True, aligned=True, hints=hints)
        return {"prompt": ld["prompt"], "fmt": ld["fmt"], "all_rows": all_rows, "rows": rows, "dev_rows": dev_rows,
                "train_ex": ld["train_ex"], "dev_ex": ld["dev_ex"], "train_report": ld["train_rep"],
                "dev_report": ld["dev_rep"], "aligned_report": ld["aligned_report"]}
    make_prompt = prompt(lang, hints, form)
    train_ex, train_rep = lb.prepare_examples(rows, STRATEGY, make_prompt, mb, FMT)
    dev_ex, dev_rep = lb.prepare_examples(dev_rows, STRATEGY, make_prompt, mb, FMT)
    return {"prompt": make_prompt, "fmt": FMT, "all_rows": all_rows, "rows": rows, "dev_rows": dev_rows,
            "train_ex": train_ex, "dev_ex": dev_ex, "train_report": train_rep, "dev_report": dev_rep,
            "aligned_report": {}}


def out_root(args) -> Path:
    if args.out_root:
        return Path(args.out_root)
    cfg = lb.load_config()
    return lb.default_out_root(cfg) / "lexicon_hints" if lb.COLAB_DRIVE.is_dir() else ROOT / "outputs" / "lexicon_hints"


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


def run(args) -> Path:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_linear_schedule_with_warmup

    cfg = lb.load_config()
    s = settings(args.lang, args.scope, args.hints, args.seed, args.input, args.answer, args.similar)
    tr = s["training"]
    rd = lb.RunDir(out_root(args) / args.lang / (s["run_id"] + ("_smoke" if args.smoke else "")))
    print(f"Run {rd.path.name} -> {rd.path}")
    seed = tr["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    d = data(args.lang, args.hints, args.smoke, args.input, args.answer, args.similar)
    if d["aligned_report"]:
        print(f"Answer word by word; aligned examples {d['aligned_report']}")
    print(f"Left out {len(d['all_rows']) - len(d['rows'])} train rows whose text also occurs in dev or test")
    lb._print_report("train", d["train_report"])
    lb._print_report("dev (validation loss)", d["dev_report"])

    model = lb.Bolmo(cfg, s, trainable=True)
    trainable, total = model.trainable_parameters()
    print(f"LoRA {args.scope} on {len(model.lora_modules)} modules; trainable {trainable:,} / {total:,}; "
          f"dtype {model.dtype}; hints {args.hints}; similar {args.similar}; input {args.input}; answer {args.answer}; "
          f"seed {seed}")
    model.check_encoding(d["train_ex"][0]["prompt"], d["train_ex"][0]["target"])
    train_enc, dev_enc = lb._encode_all(model, d["train_ex"]), lb._encode_all(model, d["dev_ex"])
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
            **s, "smoke": args.smoke, "model": cfg["model"], "language_name": lb.lang_info(args.lang)["language_name"],
            "prompt_version": lb.load_zs_config()["prompt_version"], "answer_format": d["fmt"],
            "aligned_examples": d["aligned_report"] or None,
            "train_shots": 3, "train_example_selection": "retrieved (as A)",
            "retrieval_pool_size": len(ml.example_pool_of(d["prompt"].native if isinstance(d["prompt"], FormPrompt)
                                                          else d["prompt"])),
            "input_form": args.input,
            "similar_words": "SimilarHints: up to 2 similar training words for unseen words" if args.similar else None,
            "word_hints": "multilingual/aligned_format.py Hints (up to 3 analyses per input word; a training row's own "
                          "group left out)" if args.hints else None,
            "train_rows_left_out_dev_test_text": sorted({r["id"] for r in d["all_rows"]} - {r["id"] for r in d["rows"]},
                                                        key=str),
            "lora_modules": model.lora_modules, "trainable_parameters": trainable, "total_parameters": total,
            "dtype": str(model.dtype), "n_train_examples": len(train_enc), "n_dev_examples": len(dev_enc),
            "train_data": d["train_report"], "dev_data": d["dev_report"],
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

    # ---- selection (min validation loss, as A) and generation with the selected checkpoint
    best = min(rd.metrics(), key=lambda m: (float(m["val_loss"]), int(m["step"])))
    (rd.path / "selection.json").write_text(json.dumps(
        {"loss": {k: best[k] for k in ("step", "epoch", "val_loss")}, "rule": "min validation loss"}, indent=2),
        encoding="utf-8")
    sel_step = int(best["step"])
    print(f"Selected step {sel_step} (validation loss {best['val_loss']})")
    load_adapter(rd.ckpt(sel_step))
    model.base.eval()
    for split in ["test"] + (["dev"] if args.with_dev else []):
        out_csv = rd.pred / lb.prediction_name(rd.path.name, "loss-selected", sel_step, 3, split)
        if out_csv.exists() and args.repredict:  # keep the old files next to the run, outside predictions/
            old = rd.path / "old_predictions"
            old.mkdir(exist_ok=True)
            for f in (out_csv, out_csv.with_suffix(".meta.json")):
                if f.exists():
                    f.rename(old / f.name)
            print("Moved old predictions to", old)
        if out_csv.exists():
            print("Already predicted:", out_csv.name)
            continue
        split_rows = lb._rows(args.lang, split, 4 if args.smoke else None)
        t0 = time.time()
        recs = (predict_words(model, split_rows, d["prompt"], cfg["generation"]) if args.answer == "words"
                else ml.predict_rows(model, split_rows, d["prompt"], cfg["generation"], d["fmt"]))
        for rec, r in zip(recs, split_rows):
            rec["icl_example_ids"] = " ".join(str(e["id"]) for e in d["prompt"].examples(r))
        rz.write_outputs(recs, out_csv, {
            "run_id": rd.path.name, "language": args.lang, "strategy": STRATEGY, "answer_format": d["fmt"],
            "scope": args.scope, "hints": args.hints, "similar": args.similar, "input_form": args.input, "seed": seed, "baseline_run_id": s["baseline_run_id"],
            "selection": "loss-selected", "step": sel_step, "split": split, "shots": 3,
            "example_selection": "retrieved (as A)", "adapter": s["adapter"], "training": s["training"],
            "generation": cfg["generation"], "dtype": str(model.dtype), **lb.chrf_scores(recs, cfg["chrf"]),
            "git_sha": rz._git_sha(), "runtime_seconds": round(time.time() - t0, 1), "versions": rz._versions()})
        print(f"Wrote {out_csv.name} ({len(recs)} rows, {time.time() - t0:.0f}s)", flush=True)
    return zip_outputs(rd.path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=LANGS)
    ap.add_argument("--scope", required=True, choices=list(SCOPES), help="LoRA scope (A: qv)")
    ap.add_argument("--hints", action="store_true", help="word hints in the prompt (E2)")
    ap.add_argument("--seed", type=int, default=None, help="training seed (default: the config's, 42)")
    ap.add_argument("--input", default="native", choices=INPUTS,
                    help="input field: original script (default), gold Latin transcription (diagnostic), Hangul jamo")
    ap.add_argument("--answer", default="line", choices=ANSWERS,
                    help="line (default): transliteration and gloss lines; words: one line per input word (E4)")
    ap.add_argument("--similar", action="store_true",
                    help="with --hints: similar training words for words not in the training data (E5)")
    ap.add_argument("--repredict", action="store_true",
                    help="generate again with the selected checkpoint (old prediction files are kept in old_predictions/)")
    ap.add_argument("--with-dev", action="store_true", help="also generate dev predictions (selected checkpoint)")
    ap.add_argument("--out-root", default=None,
                    help="default: <Drive>/igt-lora/lexicon_hints on Colab, else outputs/lexicon_hints")
    ap.add_argument("--smoke", action="store_true", help="pipeline check: 2 steps, 4 dev and 4 test rows; not a result")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
