# Multilingual LoRA (one adapter for Ainu, Tsez and Jejueo)

Question (2 Dec): does one LoRA adapter trained on all three languages beat the monolingual adapters, in
particular for Jejueo, which has only 704 training rows?

Setup: zero-shot prompt, **all-in-one only**, line format. Everything else is the monolingual baseline of
`configs/lora.json` (r16, alpha 32, lr 2e-4, 3 epochs, effective batch 16, max_seq_bytes 2048, seed 42).
`lora/lora_bolmo.py` is **not changed**: `multilingual/lora_multilingual.py` imports it and reuses its prompts,
data filters, model wrapper, checkpoint schedule, selection rules and output format.

| | monolingual (`lora/lora_bolmo.py`) | multilingual (this folder) |
|---|---|---|
| adapters | one per language | one for all languages |
| training rows | that language | union of the languages (optionally upsampled) |
| prompt of a row | `Language: <that language>` | the same: every row keeps its own language's prompt |
| dev evaluation | that language | every language, separately |
| checkpoint selection | dev loss / dev gloss chrF++ | **macro average** over the languages (each language counts equally) |
| dev evaluation every | 0.5 epoch | 1.0 epoch by default (`--eval-every`), see the time estimate |

## Training data

| Language | train rows | share |
|---|---|---|
| Ainu | 6,724 | 61% |
| Tsez | 3,555 | 32% |
| Jejueo | 704 | 6% |
| total | 10,983 | |

`--upsample jejueo=5` repeats Jejueo's rows 5 times per epoch (3,520 rows, about 25% of the training set).
Default: no upsampling (natural proportions).

`--train-only korean` adds Korean (`Soyyeongg/Korean_igt_cleaned`, 2,079 train rows) to the training set only:
Korean has no dev evaluation, is not part of checkpoint selection and gets no test predictions, so the run
(`bolmo-1b_multi-ainu-tsez-jejueo+korean_...`) compares directly with the three-language run. Question: does a
related language (Korean for Jejueo) help?

## Run

Colab notebook `multilingual/lora_multilingual.ipynb` (L4 or A100), or from the repository root:

```bash
python multilingual/test_multilingual.py                       # CPU-only checks, no download
python multilingual/lora_multilingual.py train --smoke         # pipeline check, not a result
python multilingual/lora_multilingual.py train                 # resumable
python multilingual/lora_multilingual.py select
python multilingual/lora_multilingual.py predict               # test, both rules, all languages
python multilingual/lora_multilingual.py export                # -> results/multilingual/<run_id>/
python multilingual/score_multilingual.py results/multilingual/<run_id>
```

Run id: `bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_s42` (`_upjejueo5` with upsampling).
Outputs: `metrics.csv` (macro and per-language dev scores), `selection.json`, `train_log.csv`, `run_meta.json`,
`predictions/<lang>/*_test.csv` (same columns as the monolingual prediction files).

`score_multilingual.py` scores every prediction file with `evaluation/rescore_loop_stop.py` (both rules) and
compares it with the monolingual baseline LoRA of the same language and selection rule
(`results/evaluation/unified_test_scores.csv`), with a paired bootstrap CI on morpheme accuracy
(`evaluation/bootstrap_ci.py`). Both evaluation scripts are used unchanged.

## Expected time (L4, estimated from the monolingual runs, not measured)

| part | `--eval-every 1.0` | `--eval-every 0.5` |
|---|---|---|
| training, about 2,060 steps x 3.5 s | about 2 h | about 2 h |
| dev evaluation (874 rows per evaluation, about 40 min each) | 3 x = about 2 h | 6 x = about 4 h |
| test prediction (1,907 rows) | about 1-1.5 h | about 1-1.5 h |
| **total** | **about 5-5.5 h** | **about 7-7.5 h** |

Dev evaluation dominates because Tsez has 445 dev rows and Jejueo outputs often loop until the byte budget.
