# Capacity test: Tsez, 256 training sentences (diagnostic, 3 Dec)

**Question.** The multilingual 3-shot adapter does not reproduce its own training data: on 200 rows it trained
on, Tsez morpheme accuracy is 19.5 (test 18.8), and words seen in training are right 23% of the time where a
dictionary gets 82% (`multilingual/README.md`, diagnostic results). Is the model under-trained because of
**too few epochs**, or because **LoRA on q/v only** cannot hold what it needs? Or can Bolmo 1B not learn this
mapping at all with this setup?

This is a diagnostic of trainability on a small set, not a result and not a hyperparameter search.

## Design

Two training runs give four conditions (scope × amount of training); the base model gives epoch 0.

| | Run 1 | Run 2 |
|---|---|---|
| Model | Bolmo 1B (revision of `configs/lora.json`) | same |
| Data | 256 Tsez training rows (seed 42) | same rows |
| LoRA scope | `q_proj`, `v_proj` of the 16 global layers (the existing runs) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` of the 16 global layers |
| Modules / trainable parameters | 32 / 2,097,152 | 112 / 12,058,624 |
| Rank, alpha, dropout | 16, 32, 0.05 | same |
| Learning rate, schedule | 2e-4, constant after 10 warmup steps | same |
| Effective batch | 16 (1 × 16 accumulation) | same |
| Epochs, optimizer steps | 20, 320 (16 per epoch) | same |
| Seed | 42 | same |
| Prompt and objective | 3-shot all-in-one prompt; loss on the answer bytes and `<eos>` (as the existing runs) | same |
| Retrieval pool | the 256 training rows only | same |
| Dev | 100 dev rows (seed 42) | same |

- **Constant learning rate.** With the linear decay of the existing runs, the epoch-3 checkpoint of a 20-epoch
  run would not be a 3-epoch model (its learning rate would still be high). With a constant rate after warmup
  it is, so each run gives both the 3-epoch and the 20-epoch condition. A test checks that the schedule
  resumes exactly from a saved state.
- **Evaluation.** Teacher-forced loss per byte by region (transliteration, gloss, header, `<eos>`, and all;
  `multilingual/diagnostics.py`) on the 256 training rows and the 100 dev rows at epochs **3, 5, 10, 15, 20**.
  Generation (greedy, as everywhere) on both at epochs **3 and 20**, and at **epoch 0** with the base model
  without LoRA (`base`, once for both runs).
- **Retrieval pool control.** The 3 in-context examples come only from the 256 rows (the word-overlap retriever
  of `icl/run_icl.py`). A training row never sees itself or a row with the same text. Dev rows see the 256 rows
  (none has dev or test text; dev rows are not excluded by id, because Tsez reuses ids across splits). So no
  Tsez data outside the 256 rows reaches the model.
- **Which 256 rows.** A seeded sample of the Tsez ICL pool (`lb.example_pool`: train rows with all fields, a
  gloss tag, 3+ words, text ≤ 60 characters, gloss ≤ 100, no dev/test text; 1,177 rows), so every training row
  can also be an in-context example, as in the existing runs. The 100 dev rows are a seeded sample of all dev
  rows (not filtered). All 356 examples fit 4,096 bytes; average prompt about 1.4–1.6 KB.
- **Recorded** in `run_meta.json`: every setting, the matched LoRA module names, trainable and total parameters,
  the precision, the 256 training and 100 dev row ids, the data reports, git commit and versions.
- **Resume.** Adapter, optimizer, scheduler and RNG state are saved every 20 steps and at each evaluation epoch
  (on Drive). After a disconnect, running the same command continues from the newest save; an epoch counts as
  evaluated only when its losses and generations are all written, so a cut-off evaluation is redone.

## How to read it

| Outcome | Reading |
|---|---|
| q/v reaches high train accuracy at epoch 20 | The existing runs were short of training (epochs) |
| q/v fails, all-linear succeeds | The LoRA scope is a bottleneck |
| Both succeed | IGT is learnable on small data with this setup |
| Both fail | Check the training setup, the model and the objective further |
| Train rises, dev does not | The model memorises but does not generalise |

Train accuracy is compared with the dictionary built from the 256 rows (`score_capacity.py`: word diagnosis,
`seen` = in the 256 rows, for a training row in another of them), the reference for memorisation.

## Results (4 Dec, L4, bf16 for all three parts)

Files: `results/capacity/` (`python capacity/score_capacity.py <base> <qv> <all-linear> --out results/capacity`).
Diagnostic numbers, not results.

| Morpheme accuracy (%) | Base model (epoch 0) | q/v, epoch 3 | q/v, epoch 20 | all-linear, epoch 3 | all-linear, epoch 20 |
|---|---|---|---|---|---|
| 256 training sentences | 12.0 | 16.1 | 54.6 | 20.6 | **97.5** |
| 100 dev sentences | 3.1 | 5.5 | 5.9 | 5.7 | 8.4 |
| Seen words in dev sentences (word acc.; dictionary 76.3) | 5.4 | 7.4 | 9.4 | 10.8 | 16.3 |

- **q/v is a bottleneck.** At epoch 20, all-linear fits the training sentences (97.5; transliteration 99.9%),
  q/v only 54.6 (all-linear − q/v +42.9 [+38.8, +47.0]); q/v's training loss is still falling, all-linear's has
  converged (0.004 per byte). Training time is similar (48 vs 44 min on an L4).
- **Fitting is not learning words.** All-linear glosses 98.9% of seen words inside its training sentences but
  16.3% of seen words in new sentences, where the dictionary of the same 256 rows gets 76.3%.
- **Dev:** all-linear epoch 20 is above q/v (+2.5 [+0.9, +4.2]) and the base model (+5.3 [+3.8, +6.9]); both
  dev losses are lowest at epoch 5-10 and then rise (overfitting 256 sentences).
- Transliteration is learned much faster than the gloss (q/v epoch 20: transliteration 92.8%, gloss 54.6%).

## Limits (state them with any number from this test)

- **Not a controlled comparison with the existing runs.** They used a linear decay schedule, all Tsez rows, the
  full retrieval pool and three languages (multilingual); this test is Tsez only.
- **One seed.**
- **Scope and parameter count change together** in the first test (2.1M vs 12.1M trainable parameters); the
  follow-up below separates them: the number of parameters decides the fit.
- **Small data is easier.** Learning 256 rows does not show that the full data (3,547 Tsez rows, 8,411 word
  types) fits; failing on 256 rows is the stronger evidence.
- **20 epochs is not shown to be enough.** If the loss still falls at epoch 20 (`convergence.csv`), the model has
  not converged, and low scores at epoch 20 do not show that Bolmo cannot learn IGT.
- **Weaker examples.** A 255-row pool gives less similar in-context examples than the full pool.
- **Short training rows.** The 256 rows are drawn from the ICL pool (text ≤ 60 characters); the dev rows are not
  filtered, so train/dev differences also include length.
- The dev subset has 100 rows: differences of a few points are within noise (see the bootstrap CIs).

## Run

Colab notebook `capacity/capacity_test.ipynb`: setup, optional quick check, then three independent parts (run 1,
run 2, epoch 0; separate sessions or accounts are fine). **Use the same GPU type for all three** (bf16 on L4 or
A100, float32 on a T4). From the repository root:

```
python capacity/capacity_test.py train --scope qv           # run 1
python capacity/capacity_test.py train --scope all-linear   # run 2
python capacity/capacity_test.py base                       # epoch 0
python capacity/capacity_test.py train --scope qv --smoke   # pipeline check (8 rows, 2 steps), not a result
```

Outputs: `MyDrive/igt-lora/capacity/<run>/` (checkpoints, `train_log.csv`, `run_meta.json`, `eval/`:
`losses.csv` and the prediction files `capacity_tsez_<scope>_ep<NN>_<train256|dev>.csv`) and a zip of the small
files (in `/content` and next to the run on Drive).

Scoring (CPU): unzip each zip into its own folder, then
`python capacity/score_capacity.py <base folder> <qv folder> <all-linear folder>` → `results/capacity/`:
`scores.csv`, `word_diagnosis.csv`, `losses.csv`, `comparisons.csv` (paired bootstrap 95% CIs: epoch 20 vs 3,
all-linear vs qv, each vs the base model), `trainable.csv`, `convergence.csv`.

## Expected cost (estimated from run A's L4 log, not measured)

Run A trained at about 2.7 s per optimizer step and generated about 3 s per dev row on an L4.

| Part | L4 | A100 | T4 |
|---|---|---|---|
| Run 1 (320 steps; losses at 5 epochs; generation on 356 rows at 2 epochs) | ~1 h | ~0.5 h | ~2.5–3 h |
| Run 2 (more trainable parameters, a little slower) | ~1–1.2 h | ~0.6 h | ~3 h |
| Epoch 0 (generation on 356 rows once) | ~20 min | ~10 min | ~50 min |
| Total | ~2.5 h | ~1.2 h | ~6–7 h |

In compute units (Colab rates vary; roughly L4 4.8/h, A100 11.8/h, T4 1.8/h): about 11–13 for all three parts on
any of them. Disconnect the runtime when done (notebook section 7): a connected idle runtime still uses units.

## Tests

`python capacity/test_capacity.py` (CPU, 9): the two scopes match only the global transformer's linear layers
(and the q/v scope is the existing regex); the settings differ only in scope; the same 256 + 100 rows every
time, all fitting; retrieval only from the 256 rows, never the row itself or its text, and the same prompt as
the existing 3-shot runs; the constant schedule resumes exactly; an evaluation cut off during generation is
redone; the scorer reads every file and computes the comparisons. Also checked once on a tiny random Bolmo (CPU,
not in the repository): both scopes train and evaluate end to end, the all-linear regex matches 7 modules per
layer of the real architecture, resume after a cut-off evaluation works, and the zips score.

## Follow-up: where the parameters are, or how many? (5 Dec)

The q/v vs all-linear result changes scope and parameter count together (2.1M vs 12.1M). Same test, four more
scopes; alpha = 2r everywhere, so alpha/r = 2 as in every other run (with alpha fixed at 32, r92 would train with
a sixth of the update scale).

| Scope | Modules | r / alpha | Trainable parameters | Question |
|---|---|---|---|---|
| `qv-r92` | q, v | 92 / 184 | 12,058,624 (= all-linear) | Is it only the number of parameters? |
| `attn-r46` | q, k, v, o | 46 / 92 | 12,058,624 (= all-linear) | Can attention alone store the lexicon? |
| `ffn` | gate, up, down | 16 / 32 | 7,864,320 (fewer) | Are the feed-forward layers what matters? |
| `ffn-r24` | gate, up, down | 24 / 48 | 11,796,480 (about the same) | The same at almost equal size |

Report the training-sentence fit and the seen-word accuracy in dev sentences (memorising vs learning words) for
every scope. Tests: `python capacity/test_capacity.py` (10).

```
python capacity/capacity_test.py train --scope qv-r92
python capacity/capacity_test.py train --scope attn-r46
python capacity/capacity_test.py train --scope ffn
python capacity/capacity_test.py train --scope ffn-r24
```

### Follow-up results (5 Dec, L4, bf16, seed 42)

Files: `results/capacity/` (scored together with the first three parts:
`python capacity/score_capacity.py <base> <qv> <all-linear> <qv-r92> <attn-r46> <ffn-r24> <ffn>`) and the run files in
`results/capacity/followup/`. The scorer now accepts digits in scope names and compares each follow-up scope with
all-linear at the same epoch.

| Epoch 20, morpheme acc. (%) | q/v r16 (2.1M) | q/v r92 (12.1M) | attention r46 (12.1M) | FFN r16 (7.9M) | FFN r24 (11.8M) | all-linear r16 (12.1M) |
|---|---|---|---|---|---|---|
| 256 training sentences | 54.6 | 96.6 | 93.9 | **100.0** | 96.5 | 97.5 |
| 100 dev sentences | 5.9 | 6.8 | 8.3 | 8.6 | **9.2** | 8.4 |
| Seen words in dev sentences (word acc.; dictionary 76.3) | 9.4 | 12.9 | 14.1 | 14.7 | 14.9 | **16.3** |
| Training loss per byte, epoch 20 | 0.086 | 0.011 | 0.007 | 0.002 | 0.006 | 0.004 |

- **It is the number of parameters, not where they are.** At the same size every scope fits its training
  sentences (94–98%); q/v with r16 does not (54.6). q/v r92 − all-linear: train −0.9 [−3.6, +1.7], not
  significant. FFN r16 fits all 256 sentences with fewer parameters (7.9M; FFN r16 − all-linear +2.5 [+1.0, +4.3]):
  per parameter, the feed-forward layers fit best.
- **Generalisation differs a little.** On dev, q/v r92 is below all-linear (−1.6 [−3.1, −0.1]); attention-only
  (−0.1 [−1.9, +1.8]), FFN r16 (+0.2 [−1.2, +1.6]) and FFN r24 (+0.8 [−0.6, +2.2]) are not distinguishable from all-linear. 100 dev rows,
  one seed: weak evidence that adapting only q/v generalises worse.
- **All scopes memorise.** Seen words in new sentences stay at 13–16% against the dictionary's 76.3%, and every
  dev loss rises after epoch 5–10.
