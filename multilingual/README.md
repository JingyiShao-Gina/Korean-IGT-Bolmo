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

## Word hints and input-aligned answers (`--hints`, `--aligned`, 3 Dec)

**Why.** The models are below a plain dictionary on Tsez (18.8% vs 41.6% morpheme accuracy) and Ainu. The word
diagnosis (`evaluation/word_diagnosis.py`, test, diagnostic) shows two problems.
- **Vocabulary.** On words seen in training, the model is far below the dictionary even after its output is
  aligned to the gold words: Tsez 33% vs 83% word accuracy, Jejueo 35% vs 77%, Ainu 68% vs 83%.
- **Structure.** One missing or extra word, or a wrong number of morphemes in a word (35% of Tsez words), shifts
  every later morpheme.

Systems that do well on Tsez gloss each given input word: SIGMORPHON 2023, and Elsner and Liu (2025), who also
show each word's training analyses. So there are two independent switches (`multilingual/aligned_format.py`),
each taking a list of languages. We use `tsez jejueo`; Ainu keeps A's prompt and answer format.

| Run | `--hints` | `--aligned` | Run id ends with |
|---|---|---|---|
| A (multilingual 3-shot, done) | – | – | `_train3shotret_s42` |
| B | – | ✓ | `_train3shotret_aligned-tsez-jejueo_s42` |
| C | ✓ | – | `_train3shotret_hints-tsez-jejueo_s42` |
| D | ✓ | ✓ | `_train3shotret_hints-tsez-jejueo_aligned-tsez-jejueo_s42` |

- **`--hints`.** Before `Transliteration:`, the prompt lists the input words, each with up to 3 analyses seen
  in training: `2. ди: di = me (30x); di = I.ERG (2x)`. Transliterations are case-folded and stripped of edge
  punctuation; ties are broken alphabetically. The answer format is unchanged.
- **`--aligned`.** The answer has one `N. transliteration = gloss` line per input word. Parsing joins the lines
  back into one transliteration and one gloss line, so all scoring scripts work unchanged
  (`rescore_loop_stop.py` recognises the files by the run-id tag). Without `--hints`, the words block lists the
  numbered words only. Rows that cannot be aligned (input, transcription and gloss word counts differ) keep the
  line format, with the hints block in D.
- **Everything else as A.** Same data split, seed, 3 retrieved examples, epochs, learning rate, checkpoint rule.
  Only `max_seq_bytes` changes (4096 → 6144), for the longer prompts.

**Training data, A vs B/C/D** (`multilingual/check_hints_data.py` → `results/multilingual/hints_data_check.json`):

| | A | B | C | D |
|---|---|---|---|---|
| Train examples (Ainu / Tsez / Jejueo) | 6,692 / 3,546 / 686 | 6,692 / 3,546 / 686 | 6,692 / 3,545 / 686 | 6,692 / 3,545 / 686 |
| Of which aligned format (Tsez / Jejueo) | – | 3,473 / 360 | – | 3,472 / 360 |
| Left out as too long | 0 | 0 | 1 (Tsez) | 1 (Tsez) |
| Longest example (Tsez) | 3,842 B | 5,154 B | 6,475 B | 6,820 B |
| Optimizer steps (checkpoints) | 2,049 (683, 1366, 2049) | same | same | same |

**No leakage** (same script; every check recomputes the hints from scratch):
- **Training rows.** Hints come only from the other training rows, never from rows whose text is in dev/test.
  A training row never sees its own analyses: for Tsez its own row is left out, for Jejueo its whole DoReCo
  recording (test recordings never occur in training, and words repeat within a recording). Checked on
  150 rows per language: 0 mismatches.
- **Dev/test rows.** Hints come from the training rows only: 0 mismatches on 3,196 Tsez and 1,578 Jejueo words.
- **Retrieved examples.** The 3 examples of a training row are never the row itself or a row with the same
  text: 0.
- **Row identity.** It is (id, text), because Tsez reuses ids across splits: 890 dev/test rows share an id with
  a training row. This does not change any retrieved example of the existing runs (checked: 0 of 890).
- **Tie-breaking.** Tied analyses are ordered alphabetically, not by first occurrence, so a training row's own
  position in the data cannot change its hints.

**Ainu is not an independent control.** It shares the adapter, so changing the Tsez and Jejueo prompts and
answers in B/C/D can change Ainu through the shared parameters. Ainu's scores in B/C/D therefore measure
cross-language interference (or transfer): compare them with A by paired bootstrap. If they stay within noise,
say only that there is no evidence of interference; do not call Ainu a control.

**Decisions on dev.** From now on, methods (A vs B/C/D) and settings are chosen on dev. `export --with-dev` also
copies the dev predictions of the selected checkpoints, renamed to the prediction-file pattern
(`..._<rule>-selected_step<N>_3shot_dev.csv`), so all scoring scripts read them. The test split was analysed
several times before (dictionary variants, error analyses); the paper must say so.

## Diagnostics of a trained adapter (`diagnose`, 3 Dec)

`python multilingual/lora_multilingual.py diagnose <run options> --rule loss --sample 200` (notebook section 8)
loads the selected checkpoint once and writes, to `<run>/diagnostics/<rule>-selected_step<N>/` plus a zip
(`multilingual/diagnostics.py`):

| File | What | Why |
|---|---|---|
| `*_train200.csv` | Normal generation on a seeded sample of 200 rows per language that the run trained on, with their training prompts | Did the model learn its training data? |
| `*_dev.csv` | The dev predictions written during training at this checkpoint (copied, no GPU) | The normal reference for the oracle |
| `*_dev_goldtranslit.csv` | **Oracle diagnostic.** The same prompt, then the gold transliteration line and `Gloss:` forced; the model writes only the gloss | How much gloss accuracy is lost through transliteration errors |
| `region_losses.csv` | Teacher-forced loss per byte, train sample and dev, split by region | Does the model fail on transliteration or gloss bytes? |

- **The oracle measures error propagation from transliteration, not the effect of native-script input.** The
  input is still the original script, and the model always saw the gold transliteration before `Gloss:` in
  training (teacher forcing), so it is not a train/test mismatch. It uses the gold answer, so it is never a
  result. Line-format languages only.
- **Region losses.** Each region's summed cross-entropy is divided by its own byte count: transliteration,
  gloss, header (format bytes: ` `, `\nGloss: `, `N. `, ` = `, newlines) and `<eos>`. The per-byte losses are
  the ones training sums (checked at run time against `example_loss` on the first example).
- **Scoring (CPU).** `python multilingual/score_diagnostics.py <unzipped folder>` writes the unified scores of
  every file, oracle vs normal on the same dev rows (paired bootstrap), and the word diagnosis
  (`evaluation/word_diagnosis.py`, which now reads train, dev and oracle files).
- **Precision (T4).** The dev predictions from training are reused only if the session runs in the training
  precision (`run_meta.json` `dtype`). On a T4 (float32) for a run trained in bf16, they are generated again, so
  the oracle and its reference come from the same precision. Every file and `region_losses.csv` record the
  precision.
- **Split sessions (T4).** Run `--parts loss,train` first, then `--parts dev,oracle` (notebook section 8). Files
  accumulate on Drive, each zip holds everything so far, and `diagnostics_meta.json` lists every session.
- **Options.** `--parts train,dev,oracle,loss` chooses the diagnostics. `--limit N` is a quick check on N dev rows
  (written to a separate `_quickcheck` folder). `predict --split train --sample N` still writes the train
  sample alone.
- Tests: `python multilingual/test_diagnostics.py` (CPU, 8, including a fake-model check that the region losses
  add up to `example_loss`).

### Diagnostic results, run A (3-shot, loss-selected step 2049), session 1 (`loss,train`, T4, 3 Dec)

Files: `results/multilingual/bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_s42/diagnostics/loss-selected_step2049/`
(predictions, `region_losses.csv`, `diagnostics_meta.json`, and the outputs of `score_diagnostics.py`).
Generated in float32 on a T4 (the run was trained in bf16). Diagnostic numbers, not results.

| | Train sample (200 rows the run trained on) | Test (reported) |
|---|---|---|
| Ainu morpheme accuracy | 47.7 | 45.6 |
| Tsez morpheme accuracy | 19.5 | 18.8 |
| Jejueo morpheme accuracy | 18.0 | 11.0 |

| Train sample, words seen elsewhere in training | Dictionary word acc. | Model word acc. |
|---|---|---|
| Ainu | 81.5 | 59.1 |
| Tsez | 82.3 | 23.3 |
| Jejueo | 81.4 | 44.1 |

Teacher-forced loss per byte (train sample / dev): Tsez gloss 0.442 / 0.461, transliteration 0.161 / 0.186;
Ainu gloss 0.332 / 0.574; Jejueo gloss 0.786 / 0.975, transliteration 0.793 / 0.986. The dev loss was still
falling at the last checkpoint (macro 0.662, 0.576, 0.550 after epochs 1, 2, 3).

Reading: the adapter does not reproduce its own training data (Tsez almost not at all), so the low scores are
not only a generalisation problem; the model is under-trained on this data. Whether the cause is the number of
epochs, the LoRA scope (q/v only) or something else is not separated by this diagnostic; see
`capacity/README.md` (small-data capacity test). Jejueo also has a train/test gap and a high transliteration
loss even on training rows.

Session 2 (`dev,oracle`, T4, 3 Dec): dev predictions generated again in float32 (Tsez dev 18.4; the oracle's
reference), then the gold transliteration forced before `Gloss:` (`oracle_vs_normal.csv`, paired bootstrap, same
dev rows):

| Dev morpheme accuracy | Normal | Gold transliteration forced (oracle) | Difference [95% CI] |
|---|---|---|---|
| Ainu (218 rows) | 44.9 | 45.3 | +0.4 [−1.2, +2.1] |
| Tsez (445) | 18.4 | 18.3 | −0.1 [−0.9, +0.7] |
| Jejueo (211) | 7.4 | 9.7 | +2.3 [+1.0, +3.6] |

Reading: errors in the generated transliteration cost almost nothing in Ainu and Tsez and about 2 points in
Jejueo (its transliteration chrF++ is only 24). Even with the correct transliteration in front of it, the model
glosses about as badly, so the bottleneck is the gloss mapping itself, not error propagation from the
transliteration. This does not test the effect of native-script INPUT (the input is still the original script).

Tests: `python multilingual/test_aligned.py` (CPU, 11). Expect each of B/C/D to take about 1.3–1.5× the A run.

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
