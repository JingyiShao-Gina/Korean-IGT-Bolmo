# Input-script ablation (diagnostic)

**Question:** does glossing from the native script hold Bolmo 1B + LoRA back, and does writing the
transliteration first help or hurt the gloss?

**B and C are diagnostics, not systems for our task.** The task is original script → transliteration + gloss
(condition A). C uses the dataset's gold transliteration as input at test time: it is an oracle-style
condition, like the gold-transliteration oracle in `multilingual/README.md` (diagnostics, session 2). B does not
output a transliteration. Main results stay A; B and C belong to the diagnosis and are labelled as such.

| | Input | Output | Run |
|---|---|---|---|
| A | native script + translation | transliteration + gloss | existing: `results/lora/<lang>/bolmo-1b_<lang>_all_in_one_r16_lr2e-4_train3shotret_s42` |
| B | native script + translation | gloss | `--cond B` (`gloss-from-native`) |
| C | gold Latin transliteration + translation | gloss | `--cond C` (`gloss-from-translit`) |

Reading: **B vs A** = effect of also writing the transliteration. **C vs B** = effect of the input script when
the output is the same (an upper bound: C's transliteration is gold). C is also the input of prior glossing
work (e.g. SIGMORPHON 2023), so it is the closest condition to their numbers, but their models and data
splits differ.

## Equal to A
- Training rows (train minus rows whose text is in dev or test, minus rows with an empty field): Tsez 3,546,
  Jejueo 686 (checked by `test_input_ablation.py`).
- The same 3 in-context examples for every row: retrieved by word overlap on the native-script text with A's
  retriever and pool (`lb.RetrievedPrompt`); only how they are shown differs.
- LoRA r16 / alpha 32 / dropout 0.05 on q/v of the 16 global layers, lr 2e-4, 3 epochs, linear decay with 3%
  warmup, effective batch 16, seed 42, max 4096 bytes, checkpoints every 0.5 epoch, selection by minimum
  validation loss (A's loss-selected checkpoint), greedy generation, test split, output columns.

## Different, by design
- Prompt: `prompts/gloss_from_native.txt` / `gloss_from_translit.txt` = A's prompt
  (`zero_shot/prompts/all_in_one.txt`) with the transliteration step removed; for C the native-script line is
  replaced by `Transliteration: ...`. Examples are shown in the same format as the sentence.
- Target: ` <gloss>` (A: ` <transliteration>\nGloss: <gloss>`); generation stops after one line.
- Cheaper evaluation: validation loss only at the checkpoints, generation once (test; dev with `--with-dev`).
  Validation losses are not comparable with A's (different targets); compare the generated glosses.

## Limits
One seed; A was trained earlier (its own session), B/C now, with the same code path for data, prompt
examples, optimisation and generation but a separate training script. Tsez and Jejueo only. All three
conditions share A's training budget (3 epochs), which the diagnostics and the capacity test suggest is too
short; the comparison is between equally (under)trained models.

## Run
Colab: `input_ablation/input_ablation.ipynb` (set `LANG` and `COND`; Google Drive required).
```
python input_ablation/input_ablation.py --lang tsez --cond B
python input_ablation/input_ablation.py --lang tsez --cond B --smoke   # pipeline check
```
Time on an L4 (estimated from A's runs, not measured): Tsez about 3.5–5 h, Jejueo about 2–3 h per condition.

Tests (CPU, no weights): `python input_ablation/test_input_ablation.py`.
