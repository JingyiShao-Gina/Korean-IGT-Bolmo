# Paper Outline: FINAL version (3 Dec 2026)

**Venue:** Field Matters 2027 (EACL workshop). **Short archival paper:** 4 pages plus unlimited appendix; Limitations and References do not count toward the 4 pages.
**Deadlines:** internal draft Fri 11 Dec; submission Tue 15 Dec (AoE, OpenReview, anonymized, ACL template).

**Status legend:** ✅ done · ⏳ running · ❌ to do · ✗ not doing
All numbers are test morpheme accuracy (%), all-in-one, loop-stopped, with the checkpoint selected by dev loss, unless stated otherwise.
**Rule for training length:** every comparison uses **3 epochs** (already done). Only the final "best system" is also trained for 6 epochs.

---

## Working title

**Learning from Neighbours: Multilingual Fine-Tuning for Glossing Low-Resource Languages from the Original Script**

(Alternative: *Small Data, Original Script: Multilingual LoRA for Interlinear Glossing of Ainu, Tsez and Jejueo*)

## Core claim (one sentence)

> For low-resource languages written in their original script, a small byte-level LM (Bolmo 1B) learns interlinear glossing best when it is **fine-tuned on several languages at once with retrieved in-context examples**. This helps the smaller languages most (Tsez +6.7, Jejueo +2.2 points) without hurting the largest (Ainu). The remaining errors come largely from the **transliteration step**.

## Roles of the results

| Role | Finding |
|---|---|
| **Main** | Multilingual LoRA + retrieved examples gives the biggest gains for the smaller languages; Ainu is not harmed. |
| Background | Prompting alone fails; LoRA > ICL with enough data; retrieved examples during training help. |
| Explanation of the remaining errors | Transliteration is the bottleneck: when it is correct, gloss accuracy is much higher. |
| Smaller findings | Word-by-word output only helps word-aligned data; mismatched prompts collapse. |

---

## Abstract (~150 words)

1. **Problem:** many documentation corpora are small and written in the original script. Existing glossing systems assume a Latin transcription.
2. **Setup:** Bolmo 1B with LoRA. The input is the original script (Katakana, Cyrillic, Hangul) plus the English translation; the output is the predicted transliteration plus the gloss. Three languages: Ainu, Tsez, Jejueo.
3. **Main result:** one adapter trained on all three languages with retrieved examples improves Tsez (+6.7) and Jejueo (+2.2) over monolingual training, with Ainu unchanged. [TBD: Korean, 6 epochs.]
4. **Analysis:** the transliteration step is the main remaining bottleneck.
5. **Takeaway:** pool small corpora across languages, train with retrieved examples, and invest in transliteration.

---

## 1 Introduction (≈0.5 page) — no experiments

- **Paragraph 1.** IGT is central to documentation, and manual glossing is slow. Prior systems (SIGMORPHON 2023, GlossLM, PolyGloss) take a Latin transcription as input and are large-scale specialized models.
- **Paragraph 2.** Real projects often have **a few hundred to a few thousand sentences in the original script**. The question: how can a small open model make the most of such data?
- **Paragraph 3.** Our answer: share training across languages and add retrieved examples to the prompt. A byte-level model handles any script directly.
- **Paragraph 4. Contributions:**
  1. Multilingual LoRA with retrieved examples, which strongly helps the smaller languages.
  2. A controlled study of what else matters: ICL vs. LoRA, examples during training, output format, training length.
  3. Evidence that transliteration is the main bottleneck when glossing from the original script.
  4. Practical recommendations for documentation projects.

## 2 Related Work (≈0.3 page) — no experiments

- **Glossing models:** SIGMORPHON 2023 (Ginn et al., 2023), GlossLM (Ginn et al., 2024) and PolyGloss (Ginn et al., 2026) are multilingual models **pretrained on large IGT corpora** with transcribed input.
- **LLM prompting for glossing:** retrieval-based ICL; *Prompt and circumstance* (2025), word-by-word prompting with GPT-4o.
- **Our difference:** no IGT pretraining; just **3 small corpora pooled together**; original-script input; a small open model fine-tuned with LoRA.

## 3 Data and Task (≈0.4 page) — ✅ done

**Table 1:**

| Language | Input script | Transliteration target | Train / Dev / Test | Share of the multilingual training set | Word-aligned |
|---|---|---|---|---|---|
| Ainu | Katakana | Latin | 6,726 / 218 / 750 | 61% | ~12% |
| Tsez | Cyrillic | Latin | 3,558 / 445 / 445 | 32% | high |
| Jejueo | Hangul | IPA | 704 / 211 / 712 | 6% | high |
| Korean (training only) | Hangul | — | 2,079 / – / – | — | — |

(Fill in the exact word-aligned %. The Tsez split equals GlossLM's.)

- **Task** (team protocol): input is the original script plus the English translation; output is the transliteration plus the morpheme gloss. The gold transliteration is never given at inference.

## 4 Methods (≈0.6 page) — ✅ done

- **4.1 Model:** Bolmo 1B (byte-level), greedy decoding, loop stop.
- **4.2 Baselines:** zero-shot and 3-shot prompting; ICL with 21 examples retrieved by word overlap.
- **4.3 Monolingual LoRA:** r16, α32, q/v of the 16 global layers (2.1M parameters), lr 2e-4, effective batch 16, 3 epochs, loss on the answer only. 0-shot training vs. 3-shot training (3 retrieved examples per sentence in training, dev and test; dev/test texts removed from training).
- **4.4 Multilingual LoRA:** one adapter trained on the union of the languages (natural proportions). Each sentence keeps its own language's prompt, and its examples come from its own language. Checkpoint selection uses the macro dev average. Optional: Korean added for training only.
- **4.5 Output formats:** line vs. word-by-word.
- **4.6 Evaluation:** morpheme accuracy (positional; matches the shared-task metric on Tsez), word accuracy, MER, gloss chrF++; paired bootstrap 95% CIs.

## 5 Results (≈1.7 pages)

### Table 2 (main table, two columns wide)

| Row | Ainu | Tsez | Jejueo | Status |
|---|---|---|---|---|
| Zero-shot / 3-shot prompting | 0.9 / 1.5 | 1.6 / 2.9 | 1.1 / 2.4 | ✅ |
| ICL-21 | 24.4 | 7.2 | 5.7 | ✅ |
| Mono LoRA, 0-shot | 31.8 | 7.8 | 4.9 | ✅ |
| Mono LoRA, 3-shot | 45.3 | 12.1 | 8.8 | ✅ |
| Multi LoRA, 0-shot | 30.9 | 8.9 | 6.2 | ✅ |
| **Multi LoRA, 3-shot** | **45.6** | **18.8** | **11.0** | ✅ (Soyeong) |
| Multi LoRA, 3-shot + Korean | — | — | — | ⏳ **Exp. 1** |
| Multi LoRA, 3-shot, 6 epochs (best system) | — | — | — | ❌ **Exp. 2** |
| *Reference (gold-transcription input, not comparable): PolyGloss, MER* | 0.095 | 0.072 | — | cited |

(Also report MER, and word accuracy where space allows. Jejueo word accuracy for multi 3-shot is 9.4, against 5.9 for mono.)

### 5.1 Baselines: prompting fails, adaptation is needed — ✅

- Prompting stays below 3% in every language.
- ICL is strong on Ainu (24.4), partly from near-duplicate examples (appendix).
- LoRA beats ICL when thousands of sentences are available.

### 5.2 Examples during training help — ✅

- Mono 3-shot vs. 0-shot: Ainu +13.5, Tsez +4.3, Jejueo +3.9 [3.1, 4.9].
- The prompt must match training: mismatched prompts collapse (Ainu 0.0; Tsez 1.0; Jejueo 0.9).

### 5.3 MAIN: multilingual training helps the smaller languages — mostly done

- **0-shot:** small but significant gains (Tsez +1.1 [0.2, 2.0], Jejueo +1.4 [0.7, 2.1]); Ainu −0.9, not significant. ✅
- **3-shot:** much larger gains: **Tsez +6.7 [5.3, 8.1], Jejueo +2.2 [1.4, 3.1]**; Ainu +0.3 [−1.6, 2.1], not significant. **Examples and multilingual training combine.** ✅
- **The pattern follows data size:** the smallest shares of the training set gain the most, and the largest (Ainu, 61%) is unaffected.
- **Control for training steps:** the multi run has ~2,060 optimizer steps (mono Jejueo 129, Tsez 665).
  - Tsez: mono 0-shot at 6 epochs reaches only 9.7, so steps alone do not explain +6.7. ✅
  - Jejueo: mono 3-shot at 6 epochs. ❌ **Exp. 3**. If it stays clearly below 11.0, the gain is transfer rather than extra steps.
- **Related language:** + Korean (training only). ⏳ **Exp. 1**.
- **Possible mechanism (discussion):** shared gloss conventions. Ainu and Jejueo both write affixes as separate tokens, so Jejueo may learn the gloss format from Ainu.
- **Best system:** multi 3-shot, 6 epochs. ❌ **Exp. 2**. Dev scores were still rising at epoch 3.

### 5.4 Output format — ✅ (Exp. 4 optional)

- Word-by-word output helps word-aligned data (Tsez +10.7 [9.1, 12.3]) and hurts Ainu (−26.2; only 12% of sentences align).
- Tsez word-by-word at 6 epochs: 32.2 (vs. 18.5 at 3 epochs). Report it in the appendix together with the training-length curves.
- 3-shot + word-by-word (Tsez, Jejueo): ○ **Exp. 4**, only if time allows.

## 6 Analysis: the transliteration bottleneck (≈0.4 page) — mostly done

- Exact transliteration accuracy is low: Ainu 23%, Tsez 16%, Jejueo 4.5% (IPA target). ✅
- **Gloss accuracy by transliteration correctness:** ✅ (redo on the multi 3-shot predictions)

  | Run | Transliteration correct | Transliteration wrong |
  |---|---|---|
  | Ainu, mono 3-shot | 59.6% (174 sents) | 41.9% (576) |
  | Tsez, mono 3-shot | 20.9% (85) | 10.8% (360) |
  | Jejueo, mono 3-shot | 68.2% (32) | 8.4% (680) |

  ❌ **To do (no GPU):** control for sentence length, and recompute on the multi 3-shot outputs.
- **Misalignment:** for Tsez, 44% of gold morphemes appear in the output, but only 7.8% are in the right position. ✅

## 7 Conclusion (≈0.3 page)

1. Small low-resource corpora in their original script can be glossed by a 1B byte-level LM, but only with adaptation. Prompting alone fails.
2. **Pooling languages works:** one adapter trained on Ainu, Tsez and Jejueo with retrieved examples gives the best results for the two smaller languages (Tsez 12.1 → 18.8, Jejueo 8.8 → 11.0) and does not hurt the largest. [TBD: Korean; 6 epochs; step control.]
3. Retrieved examples during training help in every setting, but the prompt at test time must match training.
4. Word-by-word output helps only when the corpus is word-aligned.
5. The transliteration step is the main remaining bottleneck.

**Recommendations for documentation projects:**
- Pool small corpora across languages.
- Train with retrieved examples.
- Use word-by-word output for word-aligned data.
- Invest in transliteration.

## Limitations (does not count toward the page limit)

- One training seed. The CIs cover test-sentence sampling, not training variance.
- One model size (1B); LoRA only on q/v; 3 epochs for the comparisons.
- Multilingual runs have more optimizer steps (controlled only partly, by Exp. 3).
- Not comparable to systems with gold-transcription input (PolyGloss/GlossLM), which are cited as a reference only.
- 0-shot runs did not remove training sentences that also occur in dev/test (<1% of the data).
- Ainu annotation noise; different Ainu test split from PolyGloss.

## Appendix (unlimited)

- A. Prompt templates.
- B. Hyperparameters, run times, hardware.
- C. Step-by-step vs. all-in-one (no difference).
- D. Checkpoint selection and dev curves; Tsez and Jejueo at 6 epochs.
- E. ICL example overlap (Ainu near-duplicates).
- F. Ainu segmentation experiment.
- G. Example outputs per language.

---

## FINAL experiment list (only these)

Owners follow the language each person manages: Gina = Ainu (and the multilingual runs), Theo = Tsez, Soyeong = Jejueo (and Korean).

| Priority | # | Experiment | Why | Who | Status |
|---|---|---|---|---|---|
| 1 | 3 | Jejueo mono 3-shot, 6 epochs | Control: are the multi gains more than extra steps? Reviewers will ask. | Soyeong | ❌ ~3 h; add a `3shot` + 6-epoch run in configs/lora.json |
| 1 | 2 | Multi 3-shot, 6 epochs | Best system (dev still rising at epoch 3) | Gina | ❌ start by Fri (~20 h on L4) |
| 2 | 1 | Multi 3-shot + Korean (training only) | Does a related language help Jejueo? | Theo | ❌ branch `soyeong/multilingual-3shot`; smoke-test `--shots 3 --train-only korean` first |
| 2 | — | Merge `theo/tsez-lora-line-ep6` and `theo/tsez-lora-word-ep6` into main; rerun `rescore_loop_stop.py` and `bootstrap_ci.py` | The Tsez 6-epoch numbers in the paper | Theo | ❌ no GPU |
| 2 | — | Transliteration analysis: length control, and on the multi 3-shot outputs | Section 6 | Gina | ❌ no GPU |
| 3 | 4 | 3-shot + word-by-word (Tsez, optionally Jejueo) | Optional table cell | Theo (Soyeong for Jejueo) | ○ needs new code (lora_bolmo.py blocks this combination); drop if short of time |

**Not doing (state in Limitations):** ✗ 10 epochs · ✗ Latin/oracle transliteration input (violates the task protocol) · ✗ extra seeds · ✗ Ainu 6 epochs.

**Why no more epochs:**
- All comparisons in Table 2 use the same 3 epochs, so they are fair.
- Only the best system (Exp. 2) and its control (Exp. 3) get 6 epochs. This matches the existing 6-epoch runs (Tsez line/word, Jejueo line).
- 10 epochs would take 15–25 h per Ainu/Tsez run (dev evaluation dominates) and would not finish before the Mon 7 Dec cut-off.
- The gains are already flattening: Jejueo dev chrF++ rises only 13.1 → 13.5 from epoch 5 to 6.
- Dev-based checkpoint selection already stops each run at its best epoch.

## Timeline

| Date | Experiments | Writing |
|---|---|---|
| Thu 3 Dec | start Exp. 3; Soyeong smoke-tests Exp. 1 | OpenReview accounts; merge Theo's Tsez ep6 branches |
| Fri 4 Dec | start Exp. 1 and Exp. 2 | Introduction, Data, Methods |
| Sat 5–Sun 6 Dec | collect results | Table 2; Analysis section |
| **Mon 7 Dec** | **last results; no new experiments after this** | |
| 8–10 Dec | scoring, bootstrap CIs | Results, Conclusion, Limitations, Appendix |
| **Fri 11 Dec** | | **full draft** |
| 12–14 Dec | | revise, cut to 4 pages, anonymize |
| **Tue 15 Dec** | | **submit** |
