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
