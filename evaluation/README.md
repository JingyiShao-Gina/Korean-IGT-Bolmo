# Evaluation protocol

## Implementation (16 Nov 2026)

- `metrics.py`: word / morpheme accuracy, WER / MER, chrF++. `test_metrics.py`: hand-checked cases (`python evaluation/test_metrics.py`).
- `evaluate.py`: scores the zero-shot and LoRA prediction files and writes `results/evaluation/` and `results/summary.csv`. Run it with `python evaluation/evaluate.py --lora-dir "<korean-igt-lora Drive folder>"`.
- **Decision:** reported word and morpheme accuracy follow Ginn et al. (2024), using **positional** comparison (the i-th predicted token against the i-th gold token, with extra tokens ignored). This replaces the hierarchical edit-distance alignment proposed below. Edit distance is still used for WER / MER, computed over the flattened token sequence. Accuracy and MER compare tokens case-insensitively, following the dataset cleaning summary; chrF++ stays case-sensitive. Results and discussion: `results/evaluation/NOTES.md`.

## One table for all test results, with the loop stop (27 Nov 2026)

**For the paper, take every test number from `results/evaluation/unified_test_scores.csv` (`loop_stop` rows).** `evaluate.py` is only used for checkpoint selection on dev.

`rescore_loop_stop.py` puts every method (zero-shot, 3-shot, segmentation, ICL, LoRA) of Ainu, Tsez and Jejueo in one table, `results/evaluation/unified_test_scores.csv`, under the same stop rule and the same preprocessing. New result files are picked up automatically: push them and run the script again. LoRA test files are read from `results/lora/<lang>/<run>/predictions/` (they come with `theo/lora`). No GPU; about 20 s for all files. Tests: `python evaluation/test_rescore.py`.

```
python evaluation/rescore_loop_stop.py               # all languages
python evaluation/rescore_loop_stop.py --lang jejueo
```

- **Why.** The ICL runs use `--fast` (`fast_run/`), which stops generation when the output starts looping or reaches 1,000 bytes. The earlier runs generated to the end of their budget, so a looping tail inflates MER and chrF++ there. The script cuts every saved `raw_output` where the fast runner would have stopped (`fast_run/replay_loop_stop.py`, with a three-line completion check for segmentation), parses it again and scores it. Greedy decoding makes this the output a fast run would give.
- **Rows.** Each file has an `original` row (as generated; equal to the folder's `scores.csv`, which the script checks) and a `loop_stop` row. Extra columns: `stopped_by_loop`, `stopped_by_byte_cap`, `answer_changed`. All test rows are scored; Jejueo and Ainu affixes are re-attached as in `score_zero_shot.py` (the manifests set `gloss_affixes_detached`; Ainu since 27 Nov).
- **What changes.** Accuracy does not change for any prompting file: loops come after the answer's first words. For LoRA it changes by at most 0.2 points (a few loops start inside the gloss). MER and chrF++ change a lot where loops are frequent. Jejueo 3-shot all-in-one: MER 14.02 → 1.38, gloss chrF++ 2.83 → 7.83, transliteration chrF++ 3.29 → 9.43 (53% of rows cut by the loop stop). Ainu 3-shot: MER 2.95 → 1.12, gloss chrF++ 9.79 → 12.55. Zero-shot changes little. The ICL rows are identical under both rules, since they were already generated with the stop. LoRA loops too, less often: Tsez all-in-one 4.5% of rows, MER 0.95 → 0.83, gloss chrF++ 32.6 → 33.1 (with the 3-shot prompt 31–39% of rows).
- **Use the `loop_stop` rows when comparing methods** and report `stopped_by_loop` as the loop rate; it is a model failure in its own right (Jejueo 3-shot 53%, zero-shot 2–6%).

## Paired bootstrap confidence intervals (27 Nov 2026)

`python evaluation/bootstrap_ci.py` → `results/evaluation/bootstrap_ci.csv`. For each comparison we report, the test sentences are resampled 10,000 times (seed 42), both systems are scored on the same draw (loop-stopped, affixes re-joined, as in the unified table), and the 2.5th–97.5th percentiles of the difference give a 95% interval, for morpheme accuracy and morpheme bag F1. This covers sentence sampling only, not training-seed variance.

- Clearly real: Ainu ICL-21 vs 3-shot (+22.9 points, 95% CI +20.6 to +25.4); Tsez LoRA vs zero-shot (+6.2, +5.4 to +7.1).
- Real but small: 3-shot vs zero-shot (Ainu +0.6, Jejueo +1.3).
- Not distinguishable from 0: segmentation vs 3-shot step-by-step (Ainu), LoRA checkpoint 555 vs 667, and step-by-step vs all-in-one in 6 of 7 comparisons (the exception, Ainu zero-shot, is +0.09 points).

## Checkpoint selection, Tsez LoRA (dev, 27 Nov 2026)

`results/evaluation/lora_dev_checkpoints.csv`: the six dev checkpoints of each Tsez LoRA run (Theo's `dev_predictions/`, shared on Drive; not in Git), scored with the loop stop, plus Theo's dev loss. `evaluate.py --lora-dir <folder>` reproduces Theo's dev gloss chrF++ exactly on all 12 checkpoints (max difference 0.0000).

- Dev scores rise fast until epoch 2 and then flatten: steps 555 and 667 differ by at most 0.3 points on morpheme accuracy, bag F1 and gloss chrF++ (all-in-one: 7.6% / 42.2% / 32.6 vs 7.8% / 42.1% / 32.2). Dev loss still falls a little (0.455 → 0.446).
- Every rule (lowest loss, highest chrF++, highest accuracy, highest bag F1, lowest MER) picks step 555 or 667, which are also within noise on test. Without the loop stop, lowest MER picks step 333 for step-by-step, because loops inflate MER at some checkpoints.

## Why the models are below the dictionary: word diagnosis (test, diagnostic, 3 Dec 2026)

`python evaluation/word_diagnosis.py` → `results/evaluation/word_diagnosis.csv`, `word_diagnosis_errors.csv`.
Multilingual 3-shot, loss-selected. The test split was already analysed several times, so these numbers only
guide the next experiments and are not results. "Aligned" scores align the model's output to the gold words or
morphemes by edit distance, so they use the gold answer: diagnostic only.

Word accuracy on gold words whose input word was **seen** in training (rows with as many input words as gold
words):

| | Dictionary | Model | Model, aligned to gold |
|---|---|---|---|
| Tsez (85% of words) | 83.1% | 23.7% | 33.2% |
| Ainu (26%) | 83.1% | 54.9% | 68.2% |
| Jejueo (16%) | 76.9% | 29.4% | 34.6% |

On **unseen** words the model gets 3–20% (Tsez 3.4%, Ainu 19.9%, Jejueo 3.6%).

- **The gap is mainly vocabulary, not alignment.** Aligning the output to the gold words adds only 5–14 points
  on seen words, and the model stays far below the dictionary for Tsez and Jejueo.
- **Tsez errors** after word alignment: correct 28%; wrong gloss with a different number of morphemes 35%;
  wrong gloss with the same number but a wrong stem 19%; stem right, affixes wrong 7%; missing word 6%; extra
  word 4%. Wrong morpheme counts also shift every later morpheme under positional scoring (sentence-level
  morpheme accuracy 18.8%, aligned 42.3%).
- **Jejueo** has both problems: 31% of gold words are missing from the output, and 26% of words are unseen.
- Open question: is this under-training or poor generalisation? The training-set sample of
  `lora_multilingual.py diagnose` will tell (multilingual/README.md, "Diagnostics of a trained adapter"). The
  script also reads dev, oracle (`*_dev_goldtranslit.csv`) and train files.

## Data properties per language (3 Dec 2026)

`python evaluation/gloss_consistency.py` → `results/evaluation/gloss_consistency.csv` (training split; word
statistics on rows with as many input words as gloss words).

| | Ainu | Tsez | Jejueo |
|---|---|---|---|
| Training rows (aligned to input) | 6,726 (2,247) | 3,558 (3,485) | 704 (403) |
| Morphemes per word | 1.21 | 1.99 | 1.78 |
| Word types / type-token ratio | 1,429 / 0.10 | 8,411 / 0.23 | 666 / 0.56 |
| Repeated word tokens with their majority gloss | 85% | 85% | 95% |
| Test words seen in training | 86% | 87% | 37% |

- **Gloss consistency does not explain why Ainu is easier.** Ainu and Tsez words keep their majority gloss
  equally often (85%).
- **Ainu words are simpler and repeat more.** Ainu has 1.2 morphemes per word and 1,429 word types; Tsez has
  2.0 morphemes per word and 8,411 types. So the model sees each Ainu word much more often.
- **Jejueo has little data.** Most of its word types occur once, and only 37% of test words occur in training.
- Script, pretraining coverage and transliteration difficulty are not measured here.

## Dictionary baseline, and dictionary + model (test and dev, 3 Dec 2026)

`python evaluation/lexicon_baseline.py` → `results/evaluation/lexicon_test_scores.csv`, `lexicon_bootstrap.csv` (no GPU; tests: `python evaluation/test_lexicon.py`).

- **Dictionary.** From the training rows whose input text has as many words as the gloss, each input word is paired with the gloss word at the same position; the dictionary keeps the most frequent gloss per word. A test sentence is glossed word by word from its input text ("?" for unknown words). Only train data and the test input are used.
- **Dictionary + model.** Known words take the dictionary gloss; unknown words take the model's gloss word at the same position. No parameters. Applied to every saved result file (loop-stopped, scored as in the unified table; the `model` rows equal its `loop_stop` rows).

Morpheme accuracy, test (all rows; dev in brackets for the dictionary):

| | Tsez | Ainu | Jejueo |
|---|---|---|---|
| Multilingual LoRA, 3-shot (best model) | 18.8% | 45.6% | 11.0% |
| Dictionary | **41.6%** (dev 40.1%) | **48.8%** (dev 52.0%) | 8.4% (dev 8.2%) |
| Dictionary + multilingual LoRA 3-shot | **54.0%** | **50.4%** | **14.3%** |
| Test input words found in the dictionary | 87% | 87% | 33% |

Paired bootstrap (morpheme accuracy, 95% CI), against multilingual LoRA 3-shot:

- Dictionary: Tsez +22.8 [19.6, 26.2], Ainu +3.2 [0.2, 6.2], Jejueo −2.7 [−3.8, −1.5].
- Dictionary + model: Tsez +35.2 [32.1, 38.3], Ainu +4.8 [1.9, 7.7], Jejueo +3.3 [2.4, 4.1]; it also beats the dictionary alone in all three languages.

Notes:
- **A dictionary beats every model result in the repository on Tsez and Ainu** (also Theo's Tsez LoRA word-by-word 6 epochs, 32.2%, and 3-shot word-by-word, 23.6%, not merged yet). Most test words occur in training (87%), and the dictionary follows the input word order, so it never shifts. The models often get known words wrong through transliteration and word-boundary errors, and one error shifts every later gloss.
- **Dictionary + model is the best system in all three languages**, and it improves every one of the 73 result files (zero-shot, few-shot, segmentation, ICL, LoRA, multilingual; by 3 to 49 points). Best per language: Tsez 56.9% (with LoRA word-by-word), Ainu 50.5%, Jejueo 14.3%.
- **Jejueo gains least** because its Hangul spacing does not follow the gold word boundaries (only 403 of 704 training rows have as many input words as gloss words; 33% of test words are in the dictionary).
- **Ainu**: only 2,247 of 6,726 training rows have as many input words as gloss words (the data is not cleaned), so the dictionary uses a third of the training data.
- Not leakage: on the test rows whose text does not occur in train (Tsez 442, Ainu 634, Jejueo 673), the numbers barely change (`subset` = unseen_text).
- The rule was fixed before scoring here, but variants (e.g. using the dictionary only for frequent words, which was worse) were tried on test during exploration. The dictionary's dev scores match its test scores.

## Jejueo LoRA: 6 epochs, and training with 3 retrieved examples (test, 2 Dec 2026)

All-in-one, line format, r16, lr 2e-4, loss-selected, loop-stopped, 712 test sentences. The 3-shot run is trained **and** tested with 3 retrieved examples (word overlap, as ICL); train rows whose text is in dev/test are left out (18 rows).

| Run | Morpheme acc. | Word acc. | Gloss chrF++ | Translit. chrF++ |
|---|---|---|---|---|
| ICL-21 (no training) | 5.7% | 4.7% | 13.8 | 17.1 |
| LoRA, 0-shot training, 3 epochs | 4.9% | 1.0% | 12.1 | 19.7 |
| LoRA, 0-shot training, 6 epochs | 6.7% | 2.8% | 16.8 | 25.9 |
| **LoRA, 3-shot training, 3 epochs** | **8.8%** | **5.9%** | 16.5 | 25.1 |

- **Examples in training help.** With the same 3 epochs, 3-shot training beats 0-shot training by +4.0 points of morpheme accuracy (95% CI [3.1, 4.9]). It is the best Jejueo result so far, also above LoRA 6 epochs (+2.1 [1.2, 3.1]) and ICL-21 (+3.2 [2.3, 4.0]).
- **More epochs help too.** 6 epochs beats 3 epochs (+1.9 [1.2, 2.5]); dev gloss chrF++ rises every epoch (3.6, 5.7, 7.2, 9.4, 13.1, 13.5) but barely from epoch 5 to 6.
- **The prompt must match training.** The 3-shot adapter tested without examples drops to 0.9%; the 0-shot adapter tested with examples drops to 2.8% (6 epochs) and 3.5% (3 epochs).
- One seed each; the intervals cover sentence sampling only (`results/evaluation/bootstrap_ci.csv`).

## LoRA on all three languages, line and word-by-word (test, 30 Nov 2026)

All-in-one, loop-stopped, loss-selected checkpoint. Morpheme accuracy (word accuracy, morpheme bag F1):

| Language | LoRA, one gloss line | LoRA, word-by-word | ICL-21, line | ICL-21, word-by-word |
|---|---|---|---|---|
| Ainu | **31.8%** (35.2%, 56.1%) | 5.6% (9.3%, 20.2%) | 24.4% | 15.4% |
| Tsez | 7.8% (6.6%, 43.9%) | **18.5%** (26.0%, 54.2%) | 7.2% | 11.1% |
| Jejueo | 4.9% (1.0%, 12.8%) | 5.6% (3.2%, 17.1%) | 5.7% | **6.9%** |

Paired bootstrap (morpheme accuracy, 95% CI; `results/evaluation/bootstrap_ci.csv`):

- Ainu: LoRA vs ICL-21 +7.4 (+4.5 to +10.2). Without near-duplicate examples (similarity < 0.8, 601 rows), LoRA 29.6% vs ICL 13.6%; with them (149 rows), ICL 72.5% vs LoRA 41.7%.
- Ainu word-by-word hurts: ICL -9.0 (-11.5 to -6.6), LoRA -26.2 (-28.3 to -24.2). Only word-aligned rows can be written in that format (LoRA: 786 training rows instead of 6,724), so it is not a fair Ainu setting.
- Tsez: LoRA word vs line +10.7 (+9.1 to +12.3); LoRA word vs ICL word +7.4 (+5.7 to +9.2). 371 of 445 word-by-word glosses have the gold word count (line 102).
- Jejueo: LoRA word vs line +0.7 (+0.1 to +1.4); LoRA word vs ICL word -1.3 (-2.2 to -0.5). 258 of 712 glosses have the gold word count (line 181). 643 training rows give only 121 steps, and dev loss is still falling at the last one.

## Jejueo ICL, line and word-by-word (test, 29 Nov 2026)

Soyeong's runs (`results/icl/jejueo/`; `icl/word_pilot_bolmo.ipynb`, `MODE = "test_both"`; K = 21 word-overlap retrieval, all-in-one, T4 float32, loop stop). The line-format pool has 316 train rows, the word-format pool the 282 of them that are word-aligned. Test, 712 rows, affixes re-joined:

| | Morph acc | Word acc | Bag F1 | Gloss chrF++ | Translit chrF++ | Loop rate |
|---|---|---|---|---|---|---|
| 3-shot | 2.4% | 1.4% | 8.1% | 7.8 | 9.4 | 52.8% |
| LoRA | 4.9% | 1.0% | 12.8% | 12.1 | 19.7 | 46.1% |
| ICL-21, line | 5.7% | 4.7% | 16.5% | 13.8 | 17.1 | 40.7% |
| ICL-21, word-by-word | 6.9% | 7.6% | 19.7% | 14.7 | 16.4 | 21.6% |

- Word-by-word beats the line format (+1.2 points morpheme accuracy, 95% CI [+0.5, +2.0]) and LoRA (+2.1, [+1.2, +3.0]); line-format ICL is just above LoRA (+0.8, [+0.0, +1.7]). Same direction as Tsez, smaller gain.
- Word accuracy rises most (4.7% → 7.6%) and loops halve (41% → 22%).
- No test sentence has a near-identical example (`icl_overlap_jejueo.csv`: best character similarity < 0.8 for all 712, no gold gloss among the examples), so unlike Ainu the gain is not copying.
- `bootstrap_ci.py` now parses word-format files with their own stop rule and parser; comparisons whose files are not in the repository yet are skipped.

## Jejueo LoRA (test and dev, 28 Nov 2026)

Soyeong's runs (`results/lora/jejueo/`; r16, lr 2e-4, 3 epochs = 132 steps, bf16, seed 42). Both selection rules pick step 132, the last checkpoint. Test, 712 rows, loop-stopped, affixes re-joined:

| | Morph acc | Word acc | Bag F1 | Gloss chrF++ | Translit chrF++ | Loop rate |
|---|---|---|---|---|---|---|
| Zero-shot, all-in-one | 1.1% | 1.2% | 6.4% | 8.7 | 0.4 | 6.0% |
| 3-shot, all-in-one | 2.4% | 1.4% | 8.1% | 7.8 | 9.4 | 52.8% |
| LoRA, all-in-one | 4.9% | 1.0% | 12.8% | 12.1 | 19.7 | 46.1% |
| LoRA, step-by-step | 5.1% | 0.8% | 12.9% | 12.5 | 20.4 | 43.3% |
| LoRA + 3-shot prompt, all-in-one | 3.5% | 1.1% | 8.4% | 8.7 | 16.6 | 84.1% |

- LoRA beats zero-shot (+3.8 points morpheme accuracy, 95% CI [+3.2, +4.4]) and 3-shot (+2.4, [+1.8, +3.1]); step-by-step vs all-in-one is within noise (+0.25, [−0.28, +0.75]). See `bootstrap_ci.csv`.
- Word accuracy does not improve: the gains are single morphemes (mostly suffixes), not whole words.
- 25 test texts also appear in train. Dropping them changes LoRA all-in-one from 4.85% to 4.73%.
- Dev (`lora_dev_checkpoints.csv`, all-in-one only; step-by-step dev predictions were not exported): every metric still rises at step 132 (morpheme accuracy 0.6% → 3.3%, gloss chrF++ 1.4 → 8.1, val loss 1.54 → 1.06), and 60% of dev outputs still loop. Unlike Tsez, which plateaus after epoch 2, Jejueo LoRA is undertrained: 704 training rows give only 132 steps.

## Order-free morpheme F1, and how our accuracy compares with the shared task's (27 Nov 2026)

**Morpheme bag F1** (`gloss_morpheme_bag_f1`, with `_precision` and `_recall`; in every `scores.csv` and in `unified_test_scores.csv`). Positional accuracy counts a morpheme only at its own index, so one missing word early in a sentence makes every later morpheme wrong: the gold gloss minus its first word scores 0.7–2.2% morpheme accuracy (chrF++ 85–92). The bag F1 counts the gold morphemes the prediction contains anywhere (multiset overlap, case-insensitive), so it shows how much content is right regardless of order. Tsez LoRA: accuracy 7.8%, bag F1 43.9%; Ainu ICL: 24.4% and 54.5%; zero-shot: 6–15%. Report it next to accuracy, not instead of it.

**Our accuracy vs the SIGMORPHON 2023 shared task's** (`python evaluation/check_official_accuracy.py`; [shared task eval](https://github.com/sigmorphon/2023glossingST/blob/main/baseline/src/eval.py), re-implemented). Both compare token i with token i over the whole sentence. The shared task splits morphemes on whitespace and `-` only, keeps empty pieces, and is case-sensitive; we also split on `=`, drop empty pieces, re-join detached affixes (Ainu, Jejueo) and fold case. All-in-one, loop-stopped:

| | Ours | Ours, case-sensitive | Shared task |
|---|---|---|---|
| Tsez LoRA | 7.79% | 7.76% | 7.73% |
| Tsez zero-shot | 1.56% | 1.27% | 1.26% |
| Ainu ICL-21 | 24.40% | 24.40% | 9.27% |
| Jejueo 3-shot | 2.43% | 2.31% | 5.84% |

- **Tsez** (no detached affixes, no `=`): the two agree up to case (7.76% vs 7.73%). So our metric is the shared task's metric.
- **Ainu and Jejueo**: the shared-task split breaks on these datasets' detached affixes. `APASS- do` becomes `APASS`, `""`, `do`, so a prediction `APASS-do` is shifted by one token from there on (Ainu ICL: 9.3% instead of 24.4%), and `4.A= COP` is not split at `=`. Empty pieces also count as matches: 375 of the 502 "correct" Jejueo 3-shot morphemes are empty strings (29% of the gold tokens are empty), which is why that score goes up. Our handling avoids both.
- Case: folding case changes accuracy by at most 0.5 points (Jejueo zero-shot 1.08% vs 0.54% case-sensitive; elsewhere less). For the paper we can report either; the case-sensitive columns are in every table.

## How close are the ICL examples to the test sentences? (27 Nov 2026)

`icl_overlap.py --lang <lang>` looks up the 21 retrieved examples of every ICL test row and measures the character similarity (difflib ratio, NFKC) between the test text and its closest example, whether an example has exactly the gold gloss, and whether the prediction copies an example's gloss. It scores each band separately. Output: `results/evaluation/icl_overlap_summary.csv`, per row `icl_overlap_<lang>.csv`.

Ainu, all-in-one (step-by-step is almost the same):

| Closest example | Rows | Morpheme acc | Gloss chrF++ | Prediction = an example's gloss |
|---|---|---|---|---|
| identical text | 0 (0%) | – | – | – |
| similarity 0.9–1 | 99 (13%) | 87.3% | 94.8 | 90% |
| similarity 0.8–0.9 | 50 (7%) | 40.4% | 70.8 | 46% |
| similarity < 0.8 | 601 (80%) | 13.7% | 38.2 | 7% |
| all | 750 | 24.4% | 47.0 | 21% |

- No test text appears in the pool, but 13% of the test sentences have a near-identical example (spoken corpora repeat phrases), and on those the model mostly copies the example's gloss. 9 test rows (1.2%) have an example with exactly the gold gloss.
- Without the near-duplicates (similarity < 0.8, 80% of rows), ICL still reaches 13.7% morpheme accuracy and 38.2 gloss chrF++, against 1.5% and 12.6 for 3 fixed examples (loop-stopped). So retrieval helps beyond copying, but much of the overall score comes from the 20% of rows with a close example: overall morpheme accuracy is 24.4%, 13.7% on the other rows. Report both numbers.

The original protocol follows.

Freeze these conventions before the main runs. They are project definitions, not a claim of exact reproduction of any published implementation. Align with the team's chosen Ginn et al. (2024) implementation only after checking its precise definitions.

## Normalization and alignment
Use Unicode NFC and collapse whitespace. Preserve case and morphological delimiters; do not strip grammatical labels or punctuation silently. A word is whitespace-delimited; morphemes split within words on hyphen or equals. Document ambiguous annotation cases before freezing the evaluator.

Compute deterministic minimum-edit-distance alignments of words, then morphemes within aligned words. Fix ties in the order match/substitute, delete, insert. Missing/extra words contribute missing/extra morphemes. Use corpus-level summed counts, not an average of sentence percentages.

- Word accuracy: 1 - (substitutions + deletions + insertions) / reference word count.
- Morpheme accuracy: 1 - (substitutions + deletions + insertions) / reference morpheme count under the hierarchical alignment above.
- Morpheme error rate (MER): the corresponding morpheme error count / reference morpheme count.
- These edit-based accuracies can be negative when insertions are numerous; do not clamp them. Report counts and denominators.
- chrF++: SacreBLEU CHRF with char_order=6, word_order=2, beta=2, lowercase=false, whitespace=false. Record package version and metric signature. Score gloss and transliteration separately.
- Exact sentence match is optional, not the primary measure.

An invalid response counts as an empty prediction for accuracy/MER; chrF++ also receives an empty string. Retain every test example and report parse-failure and truncation rates. Report empty reference cases separately; never divide by zero.

## Checkpoint comparison
For a fixed training run, select one checkpoint with minimum validation loss and another with maximum validation gloss chrF++. Break ties by earlier epoch. Generate end-to-end two-stage predictions for chrF++; do not condition generation on reference transliteration. Evaluate both selected checkpoints on the held-out test split once the analysis protocol is frozen.

## Verification before use
Test identity, substitution, insertion, deletion, empty output, malformed JSON, Unicode normalization, and hyphen/equals boundaries using hand-checked examples. Training loss gradients must never be enabled during evaluation.
