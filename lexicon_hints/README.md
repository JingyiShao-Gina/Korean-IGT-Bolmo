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
