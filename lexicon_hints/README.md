# Lexicon hints (Tsez; 4 Dec)

**Question.** The diagnostics show that the model has not learned which gloss goes with which word (Tsez: 24%
on seen words vs a dictionary's 83%; `evaluation/lexical_analysis.py`) and that LoRA on q/v cannot fit its
training data (`capacity/README.md`). Does giving the model the lexicon fix this?

| Run | LoRA scope | Word hints in the prompt | Run id ends with |
|---|---|---|---|
| A (existing, `results/lora/tsez/`) | q/v (2.1M) | no | `_train3shotret_s42` |
| E1 | all linear layers (12.1M) | no | `_train3shotret_alllinear_s42` |
| E2 | all linear layers (12.1M) | yes | `_train3shotret_alllinear_hints_s42` |

E2 vs E1 = effect of the lexicon in the prompt; E1 vs A = effect of the LoRA scope. The answer format is A's
(transliteration line, gloss line), so every scorer works unchanged.

**Word hints** (`multilingual/aligned_format.py`, `af.Hints`): the prompt lists the input words, each with up to
3 analyses (transliteration = gloss, count) seen for it in the training rows whose text is not in dev or test.
A training row never sees its own analyses (its row is left out of the counts), so it cannot copy its answer.

**Equal to A:** training rows (Tsez 3,546), seed and order, the 3 retrieved examples of each row, r16 / alpha 32
/ dropout 0.05, lr 2e-4, 3 epochs, linear decay with 3% warmup, effective batch 16, checkpoints every 0.5 epoch,
selection by minimum validation loss, greedy generation, test split. **Different:** the LoRA scope, the hints, and
max_seq_bytes 6656 (A: 4096; the longest example with hints has 6,475 bytes; no row is left out). Evaluation is
cheaper than A's: validation loss at the checkpoints, generation once (test; dev with `--with-dev`).

**Run.** Colab `lexicon_hints/lexicon_hints.ipynb` (Drive required), or
`python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear [--hints]`. `--lang jejueo` works the same.
Time on an L4 (estimated from A's log, not measured): E1 about 5–6 h, E2 about 6.5–8 h.

**Score** (CPU): unified scores with `evaluation/rescore_loop_stop.py` conventions, then
`python evaluation/lexical_analysis.py <A test csv> <E1 test csv> <E2 test csv>` and the dictionary + model
combination.

**Limits.** One seed, one language (Tsez, where the model–dictionary gap is largest and nearly all rows are
word-aligned, which hints need). Hints help only words seen in training; unseen words get "(not in the training
data)".

Tests (CPU): `python lexicon_hints/test_lexicon_hints.py` (6).

## Results so far (Tsez, test, L4, seed 42)

| Run | Morpheme acc. | Word acc. | + dictionary | Seen words | Unseen words |
|---|---|---|---|---|---|
| A: q/v | 12.1 | 12.4 | 49.6 | 13.8 | 3.1 |
| E1: all-linear | 39.9 | 45.7 | 61.6 | 49.2 | 20.2 |
| E2: all-linear + hints | **60.5** | 70.2 | 61.2 | 78.8 | 11.2 |
| Dictionary | 41.6 | 71.4 | – | 83.1 | 0.0 |

E2 − E1 +20.6 [+16.8, +24.3]; E2 − dictionary +18.8 [+15.7, +22.0] (paired bootstrap). Seen words whose gloss
the model invents (a gloss the word never has in training): 19.9% (E1) → 1.7% (E2). Unseen words drop with hints
(20.2 → 11.2). Files: `results/lexicon_hints/tsez/` (run folders with test predictions; lexical analysis of E1 and E2).

## Jejueo (test, L4, seed 42)

| Run | Morpheme acc. | Word acc. | + dictionary | Seen words | Unseen words |
|---|---|---|---|---|---|
| A: q/v | 8.8 | 5.9 | 12.9 | 20.4 | 2.4 |
| E1: all-linear | 13.0 | 10.5 | 16.5 | 29.4 | 5.1 |
| E2: all-linear + hints | **15.2** | 13.6 | 16.8 | 40.7 | 5.2 |
| Dictionary | 8.4 | 18.5 | – | 76.9 | 0.0 |

E1 − A +4.2 [+3.2, +5.2]; E2 − E1 +2.2 [+1.1, +3.3]; E2 − dictionary +6.8 [+5.6, +8.0] (paired bootstrap).
Invented glosses on seen words: 37.1% (E1) → 24.7% (E2). Smaller effects than Tsez, as expected: only 37% of
Jejueo test words occur in training. Files: `results/lexicon_hints/jejueo/`.

**Jamo input (E2, `--input jamo`).** Morpheme accuracy 12.7 (word 11.8; + dictionary 14.9; seen words 38.7,
unseen 2.6). Jamo − E2 −2.5 [−3.6, −1.5]; jamo − E1 −0.3 [−1.5, +0.9] (not significant). Transliteration word
accuracy rises (23.7 → 30.7, +6.9 [+5.0, +8.9]); invented glosses on seen words rise too (24.7% → 29.7%).
Decomposing Hangul helps the transcription, not the gloss. Files: the `_jamo_` run folder and
`lexical_*_E2_jamo.csv`.

## More runs (5 Dec; `lexicon_hints/runs_5dec.ipynb`)

| Option | Question | Runs |
|---|---|---|
| `--seed 43/44` | Is E2 stable across training seeds? | Tsez E2 × 2 |
| `--lang ainu` | Does all-linear help the largest language too? | Ainu E1 |
| `--input latin` | Is the original script a handicap once the bottleneck is fixed? (diagnostic: gold Latin input) | Tsez E2 |
| `--input jamo` | Does decomposing Hangul syllables into jamo help a byte-level model? | Jejueo E2 |

Each changes one thing; the 3 examples of a row are always retrieved on the original script as in A, so only
how the input is shown changes. Tests: `python lexicon_hints/test_lexicon_hints.py` (9).

## Where E2 still loses accuracy, and E4 (5 Dec)

`python lexicon_hints/headroom.py` → `results/lexicon_hints/headroom.txt` (CPU, E2's test predictions).

- **Word count.** Morpheme accuracy compares morphemes by position, so one missing or extra gloss word shifts every
  later morpheme. In 82 of 445 Tsez test sentences E2's gloss has a different number of words than the gold.
  Scored word by word, the same predictions reach 74.6 instead of 60.5. Where the word count is right, E2 glosses
  88.6% of seen words correctly, above the dictionary (83.1%): the model knows the words, the answer format loses
  them.
- **Unseen words.** A rule that takes the stem from the training word with the longest common prefix and the rest
  of the gloss from the one with the longest common suffix (on jamo for Hangul) glosses 29.1% of unseen Tsez words
  correctly (E2: 11.3%; stem 78.6 vs 52.5%), and 18.3% of Jejueo unseen words that have a prefix match (E2: 5.6%).
- **Post-processing E2** with the dictionary (seen words) and the rule (unseen words): Tsez 60.5 → 62.9, Jejueo
  15.2 → 19.1. **Constrained** post-editing keeps the model's gloss of a seen word when it is one of the word's
  training analyses (dictionary only otherwise): Tsez 63.6, +2.4 [+1.3, +3.5] over always taking the dictionary, so
  the model's choice among a word's analyses beats the most frequent one. Constrained + rule: Tsez 65.2 (+4.8
  [+1.2, +8.2] over E2), Jejueo 19.2 (+3.9 [+2.7, +5.2]).
- **Jejueo ignores its hints.** In sentences with the right word count, the gold gloss of a seen word is among its
  hints 80% of the time, but E2 outputs one of the hints only about half the time (Tsez: nearly always).

**E4 = E2 + `--answer words`**: one `N. transliteration = gloss` line per input word, so the gloss cannot lose or
add a word (the format of `lora_multilingual.py --aligned`, which raised q/v Tsez by +10.7). Same training rows,
prompts and hints as E2; the 3,472 Tsez training rows whose input, transcription and gloss have the same number of
words are answered word by word (the instruction line says so), the other 74 keep E2's example exactly.
`max_seq_bytes` 7168 (longest example 6,820 bytes).

```
python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints --answer words --smoke   # check, ~5 min
python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints --answer words           # E4, ~2-2.5 h on L4
```

Output: `bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_aligned-tsez_s42.zip`.

## E5: similar words for unseen words (5 Dec)

With hints, unseen Tsez words drop from 20.2% (E1) to 11.2% (E2): a word listed as "(not in the training data)"
seems to make the model give up, while a rule built from similar training words glosses 29.1% of them (above).
**E5 = E2 + `--similar`**: such a word is shown with up to two similar training words and their most frequent
analysis, the one with the longest common beginning (stem) and the one with the longest common ending (suffixes),
compared on jamo for Hangul. Everything else is E2 (same rows, targets and prompts; only the lines of unseen words
change, checked by the tests); a training row never sees its own group's words as neighbours. Example (Jejueo test):

    3. 먹엇우다.: (not in the training data) similar: 먹어 (məkə = eat-CVB); 엇우다 (əsʰuta = NEG.EXIST-POL-DECL)

`max_seq_bytes` 9728 (one Tsez training example grows to 9,591 bytes; Jejueo's longest is 4,306).
Jejueo first (63% of its test words are unseen; ~30 min on an L4), Tsez if it helps.

```
python lexicon_hints/lexicon_hints.py --lang jejueo --scope all-linear --hints --similar --with-dev --smoke
python lexicon_hints/lexicon_hints.py --lang jejueo --scope all-linear --hints --similar --with-dev
```

Tests: `python lexicon_hints/test_lexicon_hints.py` (13).

## Run names in the paper

The paper names each run by what it adds to the previous one:

| Paper | Code / README | Run id tag |
|---|---|---|
| Standard | A (monolingual 3-shot, q/v) | `_train3shotret_s42` |
| +Capacity | E1 (`--scope all-linear`) | `_alllinear` |
| +Hints | E2 (`--hints`) | `_alllinear_hints` |
| +Word-by-word | E4 (`--answer words`) | `_aligned-<lang>` |
| +Similar | E5 (`--similar`) | `_similar` |

## E4 generation fix (5 Dec)

The first E4 run (Tsez, seed 42) trained normally (validation loss 0.098) but generated only a newline for all
445 test and 445 dev rows: the word-by-word answer starts with a newline right after `Transliteration:`, and the
model stopped after it. Every format that generates well starts its answer after a space. Generation now puts
`\n1.` into the prompt and the model continues with ` <transliteration> = <gloss>`; the prefix is put back before
parsing (`raw_output` holds the full answer). Training is unchanged, so the same checkpoint is used:

```
python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --hints --answer words --with-dev --repredict
```

`--repredict` keeps the old prediction files in `old_predictions/`. Tests: 14.

## Results of E4, E5 and the seeds (5 Dec, L4)

Scored with `lexicon_baseline.stopped` / `score` and the paired bootstrap (10,000, seed 42); seen/unseen words and
post-editing with `headroom.py` on each run's predictions → `results/lexicon_hints/headroom_words_similar.txt`
(test and dev). Run folders in `results/lexicon_hints/<lang>/`.

| Test (dev) | Morpheme acc. | Word acc. | chrF++ | vs E2 |
|---|---|---|---|---|
| Tsez E2 (seed 42) | 60.5 | 70.2 | 79.1 | |
| Tsez **E4** (`--answer words`, after the generation fix) | **66.1** (65.2) | 79.0 | 82.2 | +5.7 [+2.4, +9.0] |
| Jejueo E2 (seed 42) | 15.2 | 13.6 | 28.4 | |
| Jejueo **E5** (`--similar`) | **18.9** (15.8) | 16.2 | 32.7 | +3.7 [+2.3, +5.0] |

- **E4 (Tsez).** The gloss has the gold number of words in 434 of 445 sentences (E2: 363). Seen words 88.7%
  (E2 78.8, dictionary 83.1); unseen words 22.2% (E2 11.3, E1 20.2). E4 − dictionary +24.5 [+21.4, +27.5]
  (dev +25.1 [+22.1, +28.0]). Post-editing no longer helps: constrained + rule 65.0 (−1.1 [−4.5, +2.2]); 98.3% of
  E4's seen-word glosses are already one of the word's training analyses.
- **E5 (Jejueo).** Dev: +4.3 [+2.1, +6.5] and +4.0 [+1.9, +6.3] over E2 seeds 43 and 44 (seed 42 has no dev
  predictions). Unseen words with a prefix match 5.6 → 9.3%, others 4.6 → 6.3%; the stem of unseen words is right
  more often (28.7 → 36.6%); seen words 40.7 → 42.3%; word count unchanged (302 → 299 of 712 right). The gain is
  mostly partial credit on unseen words. Constrained post-editing + rule: 20.8 (+1.9 [+0.6, +3.3]); on dev +1.0
  [−1.1, +3.1]: only the seen-word step holds (+1.4 [+0.0, +2.8]), the unseen-word rule does not (−0.8).
- **Seeds (Jejueo, test, seeds 42/43/44).** E1 13.0 / 13.1 / 13.2 (13.1 ± 0.1); E2 15.2 / 15.1 / 15.1
  (15.1 ± 0.1); jamo 12.7 / 12.4 / 12.3 (12.5 ± 0.2). E2 − E1: +2.2, +2.0, +1.9, all significant; dev (43/44)
  +2.4 [+0.7, +4.1], +2.0 [+0.5, +3.6]. Dev: E1 9.2 / 9.8, E2 11.5 / 11.8, dictionary 8.2.
- **Jamo across seeds.** Test: jamo − E2 −2.5, −2.7, −2.8 (all significant). Dev: −0.1 [−1.7, +1.4], −0.2
  [−2.0, +1.6], no difference. Transliteration word accuracy: test 23.3 → 30.6 (seed means), dev +5 to +7. So
  jamo helps the transcription but not the gloss; the test loss does not replicate on dev.
- Not run: E5 on Tsez, E4 on Jejueo (58% of test sentences align).

## Planned before running: Tsez +Capacity with Latin input (6 Dec)

**Why.** The Latin-vs-Cyrillic comparison in the paper (§8) was run on +Hints (E2), whose prompt already shows the
Latin transliteration of every seen word (`махшел: maxšel = skill`), i.e. of 87% of Tsez test words. So "reading
Cyrillic costs nothing" could be due to the hints. +Capacity (E1) has no hints, so it tests the script itself.

**Run.** `python lexicon_hints/lexicon_hints.py --lang tsez --scope all-linear --input latin` (seed 42; run id
`..._train3shotret_alllinear_latin_s42`). Only the input field changes: split, LoRA (all-linear, r16, 12.1M),
3 epochs, lr 2e-4, the 3 examples retrieved on the original script (shown in Latin), the English translation and
the scoring are those of E1 Cyrillic (39.9).

**Comparison.** Morpheme accuracy, Latin minus Cyrillic, paired bootstrap (10,000, seed 42) on the 445 test
sentences; also split into seen and unseen words (no hints, so no floor effect on unseen words this time).

**What we will write, fixed before seeing the result:**

| Result (Latin - Cyrillic, +Capacity) | Paper |
|---|---|
| interval includes 0 | Without hints, too, no cost of the original script is measurable: the strongest support for the title. |
| Latin significantly higher | Without hints the script has a cost, and the lexical hints remove it (E2: +0.7 n.s.). Title kept; §8 says the lexicon removes the script cost. |
| Cyrillic significantly higher | The original script is not a handicap here, with the caveat that Tsez Cyrillic is derived from the Latin by rule. |

**Result (7 Dec, L4, code `65307a9` = the commit that recorded the plan above).** Tsez +Capacity, test morpheme
accuracy: Cyrillic 39.9, Latin **41.2**; Latin - Cyrillic **+1.3 [-1.4, +4.0]** (paired bootstrap, 10,000, seed 42).
Seen words +2.4 [-0.5, +5.3], unseen words +2.9 [-0.5, +6.3]; word accuracy 45.7 -> 48.1; transliteration word
accuracy 92.6 -> 97.3. The interval includes 0, so the first row of the table applies: without hints, too, no cost
of the original script is measurable (gains above about 4 points are ruled out). Dev predictions added afterwards with `--with-dev --repredict`: Latin dev morpheme accuracy
39.1 (word 46.6). E1 Cyrillic has no dev predictions, so there is no paired dev comparison.
