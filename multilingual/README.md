# Multilingual LoRA (one adapter for Ainu, Tsez and Jejueo)

Question (2 Dec): does one LoRA adapter trained on all three languages beat the monolingual adapters, in
particular for Jejueo, which has only 704 training rows?

Setup: zero-shot prompt (default) or 3-shot prompt (`--shots 3`, see below), **all-in-one only**, line format. Everything else is the monolingual baseline of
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

## 3-shot prompt (`--shots 3`, 3 Dec)

`--shots 3` is the multilingual version of the monolingual `lora_bolmo.py --run 3shot`: it takes that run's settings
from `configs/lora.json`, so the only difference from the monolingual 3-shot runs is the shared adapter.

- Every row's prompt (training, dev, test) gets the 3 most similar train rows **of its own language**, retrieved by
  word overlap exactly as `icl/run_icl.py` (same pool, order: most similar last). A row never sees itself.
- Train rows whose text also occurs in that language's dev or test split are left out (Ainu 34, Tsez 11, Jejueo 18).
- `max_seq_bytes` 4096 (3-shot prompts are longer).
- Test predictions use the same 3-shot prompt; files end in `_3shot_test.csv` and have an `icl_example_ids` column.
- Run id: `bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_s42`.
- `score_multilingual.py` compares 3-shot files with the monolingual 3-shot LoRA of each language
  (`LoRA r16 lr2e-4, trained with 3 retrieved examples + 3 retrieved examples`), zero-shot files with `LoRA r16 lr2e-4`.

`--shots 0` (the default) is the zero-shot run above, unchanged: same settings, run id, prompts and file names.
Training is slower with `--shots 3` (prompts 3-4 times longer); an A100 is recommended.

## Results (test, 3 Dec)

All-in-one, line format, loss-selected checkpoint, loop-stopped (`score_multilingual.py`). Each multilingual run
is compared with the monolingual run that uses the same prompt. Morpheme accuracy (word accuracy, gloss chrF++):

| Language | mono, 0-shot | **multi, 0-shot** | mono, 3-shot | **multi, 3-shot** |
|---|---|---|---|---|
| Ainu | 31.8% (35.2%, 46.1) | 30.9% (32.4%, 44.2) | 45.3% (49.8%, 60.2) | 45.6% (49.0%, 59.1) |
| Tsez | 7.8% (6.6%, 33.1) | 8.9% (7.9%, 34.4) | 12.1% (12.4%, 39.2) | **18.8%** (21.0%, 45.5) |
| Jejueo | 4.9% (1.0%, 12.1) | 6.2% (2.5%, 14.6) | 8.8% (5.9%, 16.5) | **11.0%** (9.4%, 19.4) |

Multi minus mono, morpheme accuracy, paired bootstrap 95% CI (`comparison.csv` in each run folder):

| Language | 0-shot | 3-shot |
|---|---|---|
| Ainu | -0.9 [-2.7, +1.0] | +0.3 [-1.6, +2.1] |
| Tsez | +1.1 [+0.2, +2.0] | **+6.7 [+5.3, +8.1]** |
| Jejueo | +1.4 [+0.7, +2.1] | **+2.2 [+1.4, +3.1]** |

- **Sharing one adapter helps the two smaller languages and does not hurt Ainu**, with both prompts. With the
  3-shot prompt the gain is larger: Tsez +6.7 points, Jejueo +2.2.
- **The 3-shot multilingual run is the best result so far for Tsez and Jejueo** (line format). Jejueo: 11.0%
  morpheme accuracy, 9.4% word accuracy (ICL-21: 5.7%, 4.7%).
- Both selection rules pick the last checkpoint (step 2049, epoch 3); dev scores were still rising.
  Loop rate on test: Ainu 4.5%, Tsez 3.4%, Jejueo 24.3%.
- One seed each; the intervals cover sentence sampling only.

## Input-aligned answers with word hints (`--aligned tsez jejueo`, 3 Dec)

**Why.** Our models write the whole transliteration and gloss line and choose the word boundaries themselves. One
missing or extra word shifts every later gloss, so positional accuracy collapses: on Tsez, 44% of the gold
morphemes are in the multilingual 3-shot output, but only 7.8% are in the right position, and a plain dictionary
that follows the input words scores 41.6% against the model's 18.8% (`evaluation/README.md`). Systems that do well
on this task gloss each given input word: SIGMORPHON 2023 (Tsez winner 74.0% morpheme accuracy, with Latin input)
and Elsner and Liu (2025, GPT-4o word by word with each word's training analyses; 57.6%).

**What** (`multilingual/aligned_format.py`). For the languages given to `--aligned`:
- **Words block.** The prompt lists the input words, numbered, each with up to 3 analyses seen for it in training
  (`transliteration = gloss (count)`, case and edge punctuation merged).
- **Answer.** One line per listed word: `N. transliteration = gloss`. Parsing joins the lines back into one
  transliteration line and one gloss line, so all scoring scripts work unchanged; `rescore_loop_stop.py`
  recognises the files by the `_aligned-<langs>` tag.
- **No leakage.** Hints come from train rows whose text is not in dev/test. A training row's hints leave out its
  own row; for Jejueo (DoReCo) they leave out its whole recording, because test recordings never occur in
  training and words repeat within a recording. With that, hint coverage and accuracy match between training and
  test (Tsez: 86.5% vs 87.1% of words have a hint; the top hint is right for 81.8% vs 83.1%).
- **Line format for the other rows.** Only rows whose input, transcription and gloss have the same number of
  words can be written this way: Tsez 3,472 of 3,545 training examples, Jejueo 360 of 686. The other rows keep
  the line format with the plain prompt.
- **Ainu stays unchanged** (only 33% of its rows align), so it doubles as a check that nothing else changed.
- **Settings.** Everything else is `--shots 3`, plus `max_seq_bytes` 6144 (longest Tsez example 6,820 bytes;
  1 row left out) and the word-format byte budget (1,536) for generation.
- Run id: `bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_aligned-tsez-jejueo_s42`.
- Tests: `python multilingual/test_aligned.py` (CPU). On the real data every aligned target parses back to its
  gold transliteration and gloss (Tsez 3,472, Jejueo 360).
- **Time.** Aligned examples are longer (Tsez median 2.6 KB), so expect about 1.3–1.5× the `--shots 3` run.

## Run

Colab notebook `multilingual/lora_multilingual.ipynb` (L4 or A100), or from the repository root:

```bash
python multilingual/test_multilingual.py                       # CPU-only checks, no download
python multilingual/lora_multilingual.py train --smoke         # pipeline check, not a result
python multilingual/lora_multilingual.py train                 # resumable; add --shots 3 to every command for 3-shot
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
