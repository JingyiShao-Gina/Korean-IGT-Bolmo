# LoRA experiments (Bolmo 1B, low-resource languages)

One code for the whole team: each person fine-tunes Bolmo 1B on their own language with `--lang`.
Agenda 24 Nov / 01 Dec: LoRA in the **all-in-one** and **step-by-step** setups, for Ainu (ain), Tsez (ddo) and Jejueo (jje); no hyperparameter tuning for now. The earlier Korean two-stage (two-call) LoRA runs are removed (they are still in the Git history).

| Language | `--lang` | train / dev / test rows | Who |
|---|---|---|---|
| Ainu | `ainu` | 6726 / 218 / 750 | Gina |
| Tsez | `tsez` | 3558 / 445 / 445 | Theo |
| Jejueo | `jejueo` | 704 / 211 / 712 | Soyeong |

Languages come from `configs/zero_shot.json` (`languages`); adding a language there (name + dataset manifest) makes it available here too.

## Runs (per language)

| Order | `--strategy` | `--run` | Settings |
|---|---|---|---|
| 1 | `step_by_step` | `baseline` | r16, alpha 32, lr 2e-4, seed 42 |
| 2 | `all_in_one` | `baseline` | same |

`r8`, `r32` and `lr1e-4` are still in `configs/lora.json` (one factor at a time) but not planned now. Fixed for all runs: dropout 0.05, 3 epochs, effective batch size 16 (1 x 16 gradient accumulation), AdamW, weight decay 0.01, linear schedule with 3% warmup, gradient clipping 1.0, gradient checkpointing.

Rough time per run on a T4 (scales with the number of train rows; the earlier Korean run took about 2 h for 2079 rows): Jejueo about 45 min, Tsez about 3.5 h, Ainu about 6-7 h. Ainu: use an L4 / A100 if you can, otherwise let it resume over several sessions.

## How to run

Use `lora/lora_bolmo.ipynb` on Colab: set `LANG` and `STRATEGY` in section 3 and run the cells in order. Or from the repository root:

```bash
python lora/check_data.py --lang ainu --shots 3                                   # data check, no GPU
python lora/lora_bolmo.py train   --lang ainu --strategy step_by_step --smoke     # pipeline check, not a result
python lora/lora_bolmo.py train   --lang ainu --strategy step_by_step             # resumable
python lora/lora_bolmo.py select  --lang ainu --strategy step_by_step
python lora/lora_bolmo.py predict --lang ainu --strategy step_by_step --split test             # zero-shot prompt (main result)
python lora/lora_bolmo.py predict --lang ainu --strategy step_by_step --split test --shots 3   # few-shot prompt (extra)
python lora/lora_bolmo.py export  --lang ainu --strategy step_by_step
```

## Setup and why

- **Same prompts as zero-shot and few-shot.** Training and the main test predictions use the zero-shot prompt files `zero_shot/prompts/all_in_one.txt` and `zero_shot/prompts/step_by_step.txt`, with `{language}` filled in by the same function as the zero-shot runner. Both strategies are **one call** and end at `Transliteration:`; they differ only in the instructions ("Work step by step. Step 1 ... Step 2 ..."). So zero-shot, few-shot and LoRA differ only in the examples and the weights.
- **Target.** ` <transliteration>\nGloss: <gloss>` + `<eos>`, exactly what the zero-shot parsers read back (`parse_all_in_one` / `parse_step_by_step`). Loss only on the answer; prompt bytes are not trained on. The `<eos>` teaches the model to stop. Gold fields are put on one line each (some upstream rows contain line breaks).
- **Few-shot prompt at test time (`--shots K`).** The adapter is trained without examples. `predict --shots K` builds the few-shot prompt with the zero-shot runner's own functions (`select_examples`, `add_examples`; same seed and filters), so the examples are the ones of the few-shot experiment (checked: the Ainu 3-shot step-by-step prompt has the same SHA-256 as in `results/few_shot/ainu/`). This is a train/test prompt mismatch, so it is an extra comparison, not the main result. Per-row example selection (e.g. word overlap, agenda 01 Dec) can plug into `prompt_fn` once it exists in the zero-shot runner.
- **Data that is left out (never truncated).** Rows with an empty script, translation, transliteration or gloss, and examples longer than `max_seq_bytes` (2048) are left out of training and validation loss; their ids are in `run_meta.json`. Generation (chrF++, test) uses every dev/test row. `check_data.py` (26 Nov): 2 of 6726 Ainu and 2 of 3558 Tsez train rows are too long; 1 Tsez train row and 1 dev row have an empty field.
- **Where LoRA goes.** Bolmo-1B is byte-level: a 1-layer xLSTM byte encoder, a 16-layer global transformer over patches, and a 4-layer xLSTM byte decoder. LoRA is on `q_proj` / `v_proj` of the 16 global layers (32 modules, regex in the config). The runner fails if nothing matches and writes the matched names and trainable-parameter count to `run_meta.json`.
- **Byte-level loss.** Bolmo predicts 520 classes: each byte twice, once as "byte" and once as "byte, then patch boundary". The training target is the next byte, in its boundary form wherever Bolmo's own boundary predictor places a boundary - the patching it uses at inference.
- **Padding for xLSTM.** In training mode the xLSTM kernels need a sequence length divisible by 64, so each sequence is right-padded. All layers are causal, so this does not change any scored position.
- **Validation** every 0.5 epoch (six checkpoints): teacher-forced loss over the dev answers, and SacreBLEU chrF++ (char order 6, word order 2, beta 2) of the generated **gloss and transliteration** on all dev rows (agenda 24 Nov: evaluate both). Checkpoint selection: lowest validation loss and highest validation gloss chrF++ (ties -> earlier step).
- **Generation** is greedy, batched (8, halved automatically on out-of-memory), budget 1024 bytes, stopping at `<eos>` or once the gloss line is finished. The longest gold answer is 819 bytes (Ainu test).
- **Precision.** float32 on T4 (no native bf16), bf16 on L4 / A100. Recorded in `run_meta.json`.
- **Resume.** A quick resume save (`resume/`, overwritten every 20 optimizer steps) limits what a Colab disconnect costs. On restart, `train` first evaluates any checkpoint whose evaluation was cut off, then continues from the newest save.

## Word-by-word answer format (`--format word`, 28 Nov)

The ICL pilot showed that most of the gloss accuracy is lost to misalignment (an added or dropped word shifts every later gloss). With one `word = gloss` line per transliteration word, Tsez ICL-21 all-in-one went from 7.2% to 11.1% morpheme accuracy and from 6.9% to 13.9% word accuracy. `--format word` trains and predicts LoRA in exactly that format, reusing `icl/word_format.py` (prompt instruction, answer layout, stop rule and parser), so LoRA and ICL word runs are directly comparable.

```bash
python lora/check_data.py --lang tsez --format word
python lora/lora_bolmo.py train   --lang tsez --strategy all_in_one --format word --smoke
python lora/lora_bolmo.py train   --lang tsez --strategy all_in_one --format word
python lora/lora_bolmo.py select  --lang tsez --strategy all_in_one --format word
python lora/lora_bolmo.py predict --lang tsez --strategy all_in_one --format word --split test
python lora/lora_bolmo.py export  --lang tsez --strategy all_in_one --format word
```

- Target: ` <transliteration words>\nGloss:\n<word> = <gloss>\n...` + `<eos>`, byte-identical to a solved ICL example after `Transliteration:` (tested). Only word-aligned training rows can be written this way; the others are left out and listed in `run_meta.json` (`dropped_not_word_aligned`). Tsez: all 3,557 usable train rows are aligned; 13 (0.4%) exceed `max_seq_bytes` 2048 because the answers are about twice as long.
- Generation budget `max_new_bytes_word` = 1536 (longest Tsez dev/test word-format answer: 978 bytes). For scoring, the word glosses are joined back into one gloss line, so all metrics and scripts stay the same.
- Run id: `bolmo-1b_<lang>_<strategy>_word_r16_lr2e-4_s42`; `evaluation/rescore_loop_stop.py` and `evaluation/evaluate.py` recognise it (rescored with the word stop rule).
- Everything else (adapter, optimiser, schedule, evaluation every 0.5 epoch, checkpoint selection) is unchanged. Use an A100 or L4 (bf16), not a T4. `--shots` is not supported with `--format word`.

## Training with a 3-shot prompt (`--run 3shot`, 1 Dec)

Question: **do in-context examples help LoRA?** The adapters above are trained with the zero-shot prompt, so adding examples only at test time (`predict --shots 3`) is a prompt the model never saw, and it collapses (Tsez 7.8% → 0.5%, Ainu 31.8% → 0.0%, Jejueo 4.9% → 3.5% morpheme accuracy). `--run 3shot` puts 3 examples into every training, dev and test prompt, retrieved per sentence exactly as in the ICL runs.

```bash
python lora/check_data.py --lang tsez --run 3shot                                   # every row fits 4096 bytes
python lora/lora_bolmo.py train   --lang tsez --strategy all_in_one --run 3shot --smoke
python lora/lora_bolmo.py train   --lang tsez --strategy all_in_one --run 3shot
python lora/lora_bolmo.py select  --lang tsez --strategy all_in_one --run 3shot
python lora/lora_bolmo.py predict --lang tsez --strategy all_in_one --run 3shot --split test             # 3 retrieved examples (main result)
python lora/lora_bolmo.py predict --lang tsez --strategy all_in_one --run 3shot --split test --shots 0   # same adapter, no examples
python lora/lora_bolmo.py export  --lang tsez --strategy all_in_one --run 3shot
```

- **Examples (`3shot`).** For every sentence, the 3 train sentences with the largest word overlap (`icl/run_icl.py`: same pool, `Retriever`, example format and order, most similar last; the test prompts are byte-identical to an ICL-3 run). Pool: train rows with the few-shot filters and no dev or test text (Tsez 1,177, Ainu 5,388, Jejueo 316 rows). A training row never gets itself, or a row with the same text, as an example. Near-duplicates stay allowed, exactly as for the ICL test rows (Ainu: rows that differ only in final punctuation), so report Ainu by similarity band as for ICL. Test files get a column `icl_example_ids`.
- **No dev/test sentence is trained on.** Train rows whose text also occurs in dev or test are left out (Jejueo 18, Tsez 11, Ainu 34 rows; `run_meta.json`: `train_rows_left_out_dev_test_text`). The earlier runs (`baseline`, `ep6`) keep them, so their results and resumed runs do not change.
- **Settings.** The baseline (r16, lr 2e-4, 3 epochs, a checkpoint every 0.5 epoch = 6 checkpoints, both selection rules; selection uses the 3-shot dev prompt) with `train_shots` 3 and `max_seq_bytes` 4096. With 4096 no row is too long (longest: Tsez 3,842, Ainu 3,782, Jejueo 2,210 bytes). Training rows: Tsez 3,546, Ainu 6,692, Jejueo 686.
- **`3shot_fixed`** is the same with the 3 fixed examples of the 3-shot baseline in every prompt (those 3 rows are left out of training). It only shows whether matching the training and test prompt is enough; fixed examples carry no information about the sentence.
- **Line format only.** Both runs stop with an error for `--format word`.
- **Run ids** `..._r16_lr2e-4_train3shotret_s42` (`3shot`) and `..._train3shot_s42` (`3shot_fixed`), so neither resumes from another run's Drive folder. `predict` uses the run's 3-shot prompt by default (files `..._3shot_test.csv`); `--shots 0` writes `..._test.csv`. `evaluation/rescore_loop_stop.py` labels them e.g. "LoRA r16 lr2e-4, trained with 3 retrieved examples + 3 retrieved examples".
- Retrieval for all training rows takes about 1 minute for Ainu (pool of 5,388), seconds for Tsez and Jejueo. Sequences are about twice as long, so training and dev evaluation take about twice as long. Use an A100 or L4.

## Outputs

Each run writes to `MyDrive/igt-lora/<lang>/<run_id>/`, for example `ainu/bolmo-1b_ainu_step_by_step_r16_lr2e-4_s42/`:

| File | Content |
|---|---|
| `run_meta.json` | All settings, language, prompt file + hash, matched LoRA modules, parameter counts, rows left out, dataset manifest, git commit, package versions, GPU. |
| `train_log.csv` | Per optimizer step: train loss, learning rate, gradient norm, elapsed time. |
| `metrics.csv` | Per checkpoint: `val_loss`, `val_gloss_chrfpp`, `val_transliteration_chrfpp`, parse-failure and truncation rates. |
| `dev_predictions/step-NNNNNN.csv` | Dev predictions behind each chrF++ value. |
| `checkpoints/step-NNNNNN/` | LoRA adapter + optimizer state (resume point). Not committed. |
| `selection.json` | Checkpoint selected by min validation loss and by max validation gloss chrF++. |
| `predictions/*_test.csv` | Test predictions of both selected checkpoints, same columns as the zero-shot CSVs; `*_3shot_test.csv` = with the 3-shot prompt. |

`export` copies everything except checkpoints and dev predictions into `results/lora/<lang>/<run_id>/`. `evaluation/evaluate.py --lora-dir <MyDrive/igt-lora>` scores all languages, zero-shot and LoRA, into one table.

## Files

| File | Purpose |
|---|---|
| `lora/lora_bolmo.py` | Runner: `train` (resumable), `eval`, `select`, `predict` (`--shots K`), `export`. |
| `lora/lora_bolmo.ipynb` | Colab notebook. |
| `lora/check_data.py` | Data check per language (rows left out, longest example / answer / few-shot prompt). |
| `lora/test_lora.py` | CPU checks of prompts, targets, parsing, few-shot prompt, run ids (`python lora/test_lora.py`). |
| `lora/smoke_tiny_bolmo.py` | Optional end-to-end check on a tiny random Bolmo (needs torch, transformers 4.57.3, xlstm, peft). |
| `configs/lora.json` | Model revision, LoRA / training settings, runs, chrF++ settings, generation budget. |

## Open points

- 20+ few-shot examples (agenda 01 Dec) give prompts of 5-7 KB (`check_data.py --shots 20`); check that Bolmo handles that length before using it with `--shots`.
