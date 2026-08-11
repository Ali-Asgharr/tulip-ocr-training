# Tulip Radiology OCR — Project Overview

**Goal:** Automatically extract Patient Name, Date of Birth, and Exam Performed from
scanned Tulip Radiology MRI log sheets (PDF tables), using a fine-tuned handwriting OCR
model, instead of manual data entry.

**Status as of 2026-08-11:** Two model versions trained and evaluated on Kaggle GPU.
See [MEETING_NOTES.md](MEETING_NOTES.md) for the full presentation-ready writeup
(results, error analysis, recommendations). This file is the technical map of the project.

| | v1 — printed base | v2 — handwritten base (current best) |
|---|---|---|
| Base model | `microsoft/trocr-base-printed` | `microsoft/trocr-base-handwritten` |
| Character Error Rate | 6.27% | **4.73%** |
| Results | [07_results/v1_printed/](07_results/v1_printed/) | [07_results/v2_handwritten/](07_results/v2_handwritten/) |

---

## Folder Guide

The project follows the pipeline order — lower numbers happen first:

| Folder | Contents |
|---|---|
| [01_raw_pdfs/](01_raw_pdfs/) | Original scanned PDF logs exactly as received (source of truth). `april/`, `may/`, plus the original `.rar` archive. |
| [02_prepped_pdfs/](02_prepped_pdfs/) | PDFs prepped for cropping (April copies were rotated to correct orientation; May copies didn't need it). |
| [03_cropped_cells/](03_cropped_cells/) | Individual Name/DOB/Exam cell images cropped out of each PDF page. `may_labeled/` (1416 crops, used for training) vs `april_unlabeled/` (951 crops, real unseen data, no ground truth). |
| [04_labels/](04_labels/) | All label CSVs: `train.csv`/`val.csv`/`test.csv` (the labeled split used for training), `april_crops_unlabeled.csv` (April filenames with blank text, not yet labeled), `unique-names.csv` (95-patient reference roster), `manual_label_corrections.xlsx` (the Excel file used to hand-correct labels). |
| [05_pipeline_scripts/](05_pipeline_scripts/) | The data-prep pipeline, numbered in execution order — see below. |
| [06_kaggle_notebooks/](06_kaggle_notebooks/) | Scripts meant to be pasted into a Kaggle GPU notebook — training, inference, evaluation. Also holds `data_package.zip`, the packaged data you upload to Kaggle as a dataset input — **not in git** (regenerate on demand, it's just images/ + labels/ zipped together). |
| [07_results/](07_results/) | Output CSVs from both model versions — predictions, accuracy, confidence scores. **[Tulip_OCR_CTO_Review.xlsx](07_results/Tulip_OCR_CTO_Review.xlsx)** is the presentation-ready workbook (one row per patient record, color-coded matches/flags) — built from those CSVs by `build_cto_review_workbook.py`; rerun that script any time the underlying CSVs change. |
| `models/` | **Not in git** (1.3GB each, exceeds GitHub's 100MB limit) — the two trained models, local only. |

---

## The Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1. Crop cells | [01_crop_pdf_cells.py](05_pipeline_scripts/01_crop_pdf_cells.py) | Detects table grid lines in each PDF page (OpenCV), crops out the Name/DOB/Exam cell for every row, saves each as a PNG. Set `TARGET = "april"` or `"may"` at the top depending on which prepped PDFs you're cropping. Already includes the widened Name-column fix (see below) as the default behavior. |
| 2. Pre-fill text | [02_prefill_labels_with_ocr.py](05_pipeline_scripts/02_prefill_labels_with_ocr.py) | Runs a generic pretrained model over the crops to guess the text, so a human only has to fix typos instead of typing from scratch. |
| 3. Human correction | *(manual, in Excel)* | [manual_label_corrections.xlsx](04_labels/manual_label_corrections.xlsx) — the pre-filled guesses were manually corrected against the source PDFs. This is the actual "ground truth" labeling step, kept as a record of how the labels were produced (not a backup — the only copy of this correction work). |
| 4. Clean + sync | [03_sync_images_to_labels.py](05_pipeline_scripts/03_sync_images_to_labels.py) | Removes any images that don't have a corresponding label. |
| 5. Split | [04_split_train_val_test.py](05_pipeline_scripts/04_split_train_val_test.py) | Splits labeled rows 80/10/10 into train/val/test. |
| 6. Fine-tune (v1 & v2) | [06_kaggle_notebooks/v1_printed_train.py](06_kaggle_notebooks/v1_printed_train.py), [v2_handwritten_train_and_eval.py](06_kaggle_notebooks/v2_handwritten_train_and_eval.py) | Kaggle GPU notebooks. Fine-tune the base model on `train.csv`/`val.csv`, evaluate on `test.csv`. |
| 7. Inference / re-scoring | [v1_printed_inference_eval.py](06_kaggle_notebooks/v1_printed_inference_eval.py), [v2_handwritten_rescore_fixed_confidence.py](06_kaggle_notebooks/v2_handwritten_rescore_fixed_confidence.py) | Loads a trained model and runs OCR on new images, with confidence scoring and patient-roster cross-checking. |

Two scripts that did their job and were removed rather than kept as clutter: a one-time Name-crop-truncation fix (its logic is now just the default behavior of step 1, above) and a one-time diagnostic that checked whether repeat-patient rows use ditto marks the crop pipeline might silently drop (finding: no — the tech rewrites Name/DOB by hand each time; see below).

---

## What data was actually used to train the model

The model has **only ever seen 3 of the 5 available May PDFs**:

- ✅ **Used for training/validation/test:** May 1–5, May 6–9, May 11–15 → labeled crops → `03_cropped_cells/may_labeled/`
- ⚠️ **Never labeled — genuinely unseen real-world data:**
  - May 16–20, May 21–26 (2 PDFs, cropped but never had ground truth typed in)
  - All 6 April PDFs → `03_cropped_cells/april_unlabeled/` (951 crops, `04_labels/april_crops_unlabeled.csv` has filenames but blank text)

This is why testing on the April crops matters — it's the closest thing available to how the model performs on data it wasn't tuned to.

---

## Known Issues Already Fixed

1. **`use_cache: false` in the exported model config** (leftover from gradient checkpointing during training) — silently disabled KV-caching and made inference several times slower than necessary. Fixed by explicitly re-enabling it after loading.
2. **Name column crop truncation** — the original crops had ~0 margin on the right edge, cutting off trailing cursive letters. Fixed directly in `01_crop_pdf_cells.py` (the `NAME_EXTRA_RIGHT_PX` setting), all training crops regenerated.
3. **Confidence-scoring bug** — `compute_transition_scores` was missing a required `beam_indices` argument for beam search, silently producing a bogus 0% confidence on ~30% of predictions, including correct ones. Fixed in the v2 Kaggle notebooks.
4. **Patient-roster cross-check over-flagging** — the 95-name reference roster doesn't cover most real patients, so matching against it alone falsely flagged the majority of correct names. It's now an informational column, not an automatic flag trigger.

See [MEETING_NOTES.md](MEETING_NOTES.md) for full results, error analysis, and recommendations.
