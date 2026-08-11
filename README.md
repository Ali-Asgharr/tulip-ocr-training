# Tulip Radiology OCR — Project Overview

**Goal:** Automatically extract Patient Name, Date of Birth, and Exam Performed from
scanned Tulip Radiology MRI log sheets (PDF tables), using a fine-tuned handwriting/print
OCR model, instead of manual data entry.

**Model:** [microsoft/trocr-base-printed](https://huggingface.co/microsoft/trocr-base-printed),
fine-tuned on ~816 hand-labeled cells cropped from real log sheets.

**Status as of 2026-08-10:** Model is trained and downloaded. Being validated on real,
never-before-seen data before being trusted for production use. No formal accuracy
number has been recorded yet — that's the current task (see "Next Steps").

---

## The Pipeline

Scanned PDF logs go through five stages to become a working OCR model:

| Stage | Script | What it does |
|---|---|---|
| 1. Crop cells | [data-creation.py](data-creation.py) | Detects table grid lines in each PDF page (OpenCV), crops out the Name / DOB / Exam cell for every row, saves each as a PNG. Produces `labels.csv` with filenames but blank text. |
| 2. Pre-fill text | [label-filling.py](label-filling.py) | Runs a generic pretrained model (`trocr-base-handwritten`) over the crops to guess the text, so a human only has to fix typos instead of typing from scratch. |
| 3. Human correction | *(manual, in Excel)* | [label-data-copy.xlsx](label-data-copy.xlsx) — the pre-filled guesses were manually corrected against the source PDFs. This is the actual "ground truth" labeling step. |
| 4. Clean + sync | [label-cleaning.py](label-cleaning.py) | Removes any images that don't have a corresponding label (keeps `images/` and `labels.csv` in sync). |
| 5. Split | [split-data.py](split-data.py) | Splits the 816 labeled rows 80/10/10 into `train.csv` / `val.csv` / `test.csv`. |
| 6. Fine-tune | [model-training.txt](model-training.txt) | Kaggle notebook script. Fine-tunes `trocr-base-printed` for 10 epochs on `train.csv`/`val.csv`, evaluates on `test.csv`, saves the result. **This produced `trocr-tulip-final.zip`.** |
| 7. Inference | [run_inference.py](run_inference.py) (local, slow) / [kaggle_upload/kaggle_inference_notebook.py](kaggle_upload/kaggle_inference_notebook.py) (Kaggle GPU, current approach) | Loads the fine-tuned model and runs OCR on new images. |

---

## What data was actually used to train the model

This is important context — the model has **only ever seen 3 of the 5 available May PDFs**:

- ✅ **Used for training/validation/test:** May 1–5, May 6–9, May 11–15 → 816 labeled crops → `images/`
- ⚠️ **Never used at all — genuinely unseen real data:**
  - May 16–20, May 21–26 (2 PDFs, not even cropped yet)
  - All 6 April PDFs — already cropped into 951 images (`imagess/`) via `data-creation.py`, but **no ground truth was ever typed in** for these (`labels.csv` text column is blank). This is the best available stand-in for "real world" data.

This is why testing on `imagess/` (the April crops) matters: it's the closest thing we have
to how the model performs on data it wasn't tuned to.

---

## Folder Guide

| Folder / File | Contents |
|---|---|
| `2026 Apr Logs/`, `2026 May Logs/` | Original scanned PDF logs as received (source of truth). |
| `pdfs/` | May PDFs, prepped for cropping. |
| `pdfss/` | April PDFs, rotated/prepped for cropping (note the double-s — informal naming, not a duplicate). |
| `images/` | 816 cropped cells from the **3 May PDFs used in training** (Name/DOB/Exam, one PNG per cell). |
| `imagess/` | 951 cropped cells from **all 6 April PDFs** — real, unseen, unlabeled data (double-s again, distinguishes from `images/`). |
| `labels.csv` | All cropped cells from the April run, filenames only, text blank (never labeled). |
| `train.csv` / `val.csv` / `test.csv` | The 653/83/83 labeled split actually used for training/validation/testing. |
| `unique-names.csv` | A manually curated reference list of known patient names/DOBs/exams, likely used to cross-check labels. |
| `trocr-tulip-final.zip` | **The trained model.** Kept out of git (1.3GB, exceeds GitHub's 100MB limit) — local only. |
| `predictions.csv` | Output of the (interrupted) local inference run — superseded by the Kaggle run. |
| `kaggle_upload/` | Packaged data (`tulip-inference-data.zip`) + notebook script for running evaluation/inference on Kaggle's free GPU. |
| `run_inference.py` | Local CPU inference script (kept for reference; too slow for the full 951-image set — ~5s/image on CPU vs GPU). |

---

## Next Steps (in progress)

1. **Run `kaggle_upload/kaggle_inference_notebook.py` on Kaggle (GPU)** — produces two things:
   - `test_set_evaluation.csv` — the model's accuracy (CER, exact-match rate) against the 83 labeled test images. **This is the headline number for the CTO meeting.**
   - `predictions_unseen_april.csv` — predictions on all 951 real, never-touched April images, for spot-checking against the source PDFs.
2. Spot-check a sample of the April predictions against the original PDF pages to sanity-check real-world accuracy (no ground truth exists for these, so this is manual review, not an automatic score).
3. Decide whether accuracy is good enough to trust for the 2 untouched May PDFs and future logs, or whether more labeled training data is needed.

## Known Issue Already Fixed

The model's exported `generation_config.json` had `use_cache: false` (a leftover from
gradient checkpointing during training), which silently disables KV-caching and makes
generation several times slower than it should be. Both inference scripts explicitly
re-enable it (`model.generation_config.use_cache = True`).
