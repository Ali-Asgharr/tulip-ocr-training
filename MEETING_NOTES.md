# Tulip OCR — Meeting Notes

Plain-language notes for presenting this project. Read top to bottom, in order — that's the story.

---

## 1. The one-line summary

We built a model that reads handwritten patient Name / DOB / Exam Type off scanned MRI log sheets automatically. First version is trained and tested: **93.7% character-level accuracy, 74–76% of fields read perfectly correct.** We found the two biggest sources of error, fixed one already (a data-prep bug), and are re-training with a better-suited base model to fix the other. Both training runs happen on Kaggle's free GPU — nothing runs on our own machines.

---

## 2. Round 1: trained on a "printed text" model

**What we did:** Took `microsoft/trocr-base-printed` — a general-purpose OCR model Microsoft trained on printed/typed text — and fine-tuned it on 816 hand-labeled examples we cropped from our own MRI logs (653 for training, 83 to validate against during training, 83 held back to test on afterward).

**Result:**

| Metric | Score | What it means |
|---|---|---|
| Character Error Rate (CER) | **6.27%** | 93.7% of individual characters are read correctly |
| Whole-field exact match | **74–76%** | 3 out of 4 Name/DOB/Exam fields come out perfectly correct, with zero edits needed |

**Broken down by field:**

| Field | Exact-match | Why |
|---|---|---|
| Exam type | 83% | Small, fixed vocabulary ("RT Shoulder", "L-Spine") — easiest for a model |
| DOB | 83% | Structured (digits + slashes), but see risk note below |
| Name | 63% | Hardest — free-form cursive handwriting, no two examples alike |

---

## 3. What's actually causing the errors

We pulled every wrong prediction from the test set and looked at each one individually. Four distinct causes, not one:

**A) Genuine cursive misreads** (the real problem to solve)
Example: `Gideon` read as `Giden`, `Adolfo` read as `Adorro`. This is the model failing to disentangle similar-looking cursive letterforms — the core hard problem of handwriting OCR.

**B) A cropping bug — letters were being cut off (FIXED, see section 4)**
We visually inspected the actual training images and found the Name column crop had **zero margin on the right edge** — long names got their last letters sliced clean off mid-stroke. Confirmed on multiple examples before fixing it.

**C) Mislabeled ground truth, not model error**
Several "wrong" predictions were actually *more correct* than the label we trained against — e.g. the model read `Guevara`, our label said `Gvevara`; model read `Yolanda`, label said `Yokenda`. These happened during manual labeling (typing out unfamiliar names by hand into Excel) and quietly count against the model's score even though the model was right.

**D) DOB digit substitution — the dangerous category**
`12/14/1973` read as `12/16/1973`. `7/28/2004` read as `7/28/1994`. These are the errors that matter most: they don't look wrong, so a fast glance won't catch them, and a wrong DOB can misidentify a patient. **Recommendation: DOB should stay human-checked, not fully automated, regardless of how good the model gets.**

---

## 4. What we fixed already (no retraining data needed, done)

**Cropping bug (cause B above):** Widened the Name column's crop boundary so trailing cursive letters aren't sliced off anymore. Re-generated all 816 training crops from the original PDFs with the fix — same labels still apply, just cleaner images. Verified: every existing label still matches its (now-corrected) image.

**Confidence scoring:** Every prediction now comes with a confidence number (0–1, how sure the model is). Low-confidence predictions can be automatically routed to a human instead of trusted blindly — this is how we make "not perfect" safe to use in production.

**Cross-check against known patients:** We had a 95-patient reference list (`unique-names.csv`) sitting unused. Every predicted name now gets fuzzy-matched against it — if a prediction doesn't resemble any known patient closely, it gets flagged.

**DOB format validation:** Any predicted DOB that isn't a real, valid date (like the `3/0/1994` example above) is now automatically flagged rather than silently accepted.

Combined, every prediction now carries a **flagged_for_review** column — the honest, deployable version of this isn't "trust the model 100%," it's "trust the model, but auto-flag the ~15-20% it's least sure about for a human to glance at."

_Correction: the first confidence-scoring pass had a bug — a required parameter (`beam_indices`) was missing from the scoring call, which silently produced a bogus 0% confidence on ~30% of predictions, **including ones that were completely correct**. Root cause found and fixed; a corrected re-scoring pass (no retraining needed, same trained model) is what section 5's numbers below are based on where noted._

---

## 5. Round 2: switching to a "handwritten text" model (in progress)

**Why:** We rendered actual pages from the source PDFs to look at them directly — **the documents are 100% cursive handwriting, not printed text.** Round 1 fine-tuned a model pretrained on *printed* text as its starting point. There's a better-matched Microsoft base model — `trocr-base-handwritten` — pretrained specifically on handwriting. Same fine-tuning recipe, better starting point.

**What changed for round 2 vs round 1:**
1. Base model: `trocr-base-handwritten` instead of `trocr-base-printed`
2. Training data: the corrected (uncut) crops from section 4
3. Everything else identical — same 816 examples, same 10 epochs, same hyperparameters — so the comparison is fair.

**Result:**

| Metric | Round 1 (printed, original crops) | Round 2 (handwritten, fixed crops) |
|---|---|---|
| CER | 6.27% | **4.73%** |
| Exact-match (overall) | 74.4% | 73.2% |

**Reading this:** character-level accuracy improved meaningfully (6.27% → 4.73% error — roughly a quarter fewer character mistakes). Whole-field exact-match came in essentially flat overall — but that flat headline number hides a real shift once you break it down by field:

| Field | Round 1 (printed) | Round 2 (handwritten) | Change |
|---|---|---|---|
| Name | 62.9% | **68.6%** | Better — the field we most wanted to improve |
| DOB | 82.8% | 79.3% | Slightly worse |
| Exam type | 83.3% | 72.2% | Worse |

**Honest read, not just the flattering number:** switching to a handwriting-specialized base model helped names (the hardest field, and the one with the most room to improve) but introduced *new* error types on Exam — e.g. `L-Spine` misread as `1/Spine`, `L/S` as `C/S`. Likely explanation: Exam entries are usually short, blocky, print-style shorthand rather than joined cursive, and a handwriting-tuned model may now be over-reading that as cursive. With only 18 Exam examples in the test set, this is a small enough sample that a couple of rows swing the percentage significantly — directional, not conclusive, but worth stating plainly rather than only citing the CER improvement. **Net assessment: a real improvement in character-level accuracy and in the hardest field (names), with a field-specific regression worth watching, not a clean win across the board.**

**Confidence + flagging, final numbers (bug fixed, re-scored):**

| Dataset | Flag rate | What it means |
|---|---|---|
| Test set (labeled, 82 rows) | **4.9%** | Only 4 rows flagged — mostly genuine errors, not noise |
| Unseen April (real-world, 951 rows) | **37.1%** | Higher, as expected — this is unfamiliar handwriting the model wasn't tuned on |

Average model confidence on the 951 real-world predictions: **0.90 mean, 0.947 median** — the model is broadly confident even on data it's never seen before, which is a good sign for how well it generalizes.

**A nuance on the patient-roster cross-check, worth stating honestly:** we have a 95-patient reference list, but April alone has ~317 name entries — most April patients simply aren't in that small list, so cross-checking against it alone would have falsely flagged 88% of all names, even when read correctly. We fixed this by no longer letting a roster mismatch *by itself* trigger a review flag — confidence score and DOB validity now do that. But the roster check isn't worthless: it did catch one real error that high confidence alone missed (`"Rereira, Eduardo"` — model was confident, but wrong; `"Pereira, Eduardo"` was correct). **Recommendation: keep the roster check as a visible "closest known match" column for a human reviewer's context, but don't auto-flag on it alone until we have a complete patient roster, not a 95-name sample** — same category of fix as "more labeled training data" below: it would work properly with more complete reference data, which we don't have today.

---

## 6. What would move the number further — and why we're not doing it today

**More labeled training data.** 816 examples is a small dataset for handwriting OCR — we only ever labeled 3 of 5 available May PDFs. More labeled examples, especially of names, is the single highest-leverage thing left to do. **We're presenting this as a known constraint today** — it costs real time (manual labeling) and isn't a quick fix, so it's future work, not something to promise for this cycle.

**A data gap worth knowing about:** the May logs (used for training) do contain some rows with ditto marks or blank fields — not every row is freshly handwritten. During labeling, those rows were manually deleted rather than kept, so **the model has literally never been trained on a ditto mark or a blank field.** If a future log has one, we don't know what the model will do with it. Worth a decision: either keep excluding those rows going forward (simplest), or deliberately label a handful so the model learns to handle them.

---

## 7. How the training actually works (for context, not to present verbatim)

- Fine-tuning, not training from scratch: we start from Microsoft's pretrained model and continue training it on our own examples.
- 10 passes over the 653 training images ("epochs"), checking accuracy against the 83 validation images after each pass.
- Automatically keeps whichever pass scored best — not necessarily the last one.
- Runs on Kaggle's free GPU (a few minutes to train, vs. the ~80 minutes it would take running inference alone on a laptop CPU).
- Everything — training and inference both — runs on Kaggle. Nothing touches local hardware.

---

## 8. Suggested talking order for the meeting

1. What the model does (one sentence, section 1)
2. Round 1 result: 93.7% char accuracy, 74% exact-match (section 2)
3. Where the errors come from — lead with the DOB risk, it's the one that matters most (section 3)
4. What we already fixed this week: cropping bug, confidence flagging, roster cross-check (section 4)
5. Round 2 in progress: handwriting-specialized model, results incoming (section 5)
6. The ask/constraint: more labeled data would help most, deferred for now (section 6)
