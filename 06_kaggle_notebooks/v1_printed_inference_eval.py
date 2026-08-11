# ============================================================
# TULIP OCR - MODEL EVALUATION + REAL-DATA INFERENCE (RUN ON KAGGLE GPU)
# ============================================================
# Paste this into a new Kaggle Notebook. Before running:
#   1. Upload trocr-tulip-final.zip as a Kaggle Dataset (e.g. slug "tulip-trocr-model")
#   2. Upload kaggle_upload/tulip-inference-data.zip as a Kaggle Dataset
#      (e.g. slug "tulip-inference-data")
#   3. Add both datasets to this notebook (Add Input, right sidebar)
#   4. Settings -> Accelerator -> GPU (T4 x2 or P100)
#   5. Run all cells
#
# It does two things:
#   A) Evaluates the model on test.csv (83 labeled images) -> gives you a real,
#      citable accuracy number (CER) for the CTO meeting.
#   B) Runs the model on the 951 never-before-seen April images (imagess/) ->
#      shows how it performs on genuinely real, unlabeled data.
# ============================================================

# CELL 1: INSTALL + IMPORTS
!pip install transformers evaluate jiwer pillow accelerate -q

import os
import csv
import time
import zipfile
import torch
import pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import evaluate

# CELL 2: LOCATE INPUTS (auto-detect dataset folder names under /kaggle/input)
INPUT_ROOT = "/kaggle/input"
print("Available input datasets:", os.listdir(INPUT_ROOT))

def find_dir_containing(filename, root=INPUT_ROOT):
    for dirpath, _, filenames in os.walk(root):
        if filename in filenames:
            return dirpath
    return None

# Model dataset: wherever config.json + model.safetensors live
MODEL_DIR = find_dir_containing("config.json")
if MODEL_DIR is None or "model.safetensors" not in os.listdir(MODEL_DIR):
    raise FileNotFoundError(
        "Could not find the model folder under /kaggle/input. "
        "Make sure you uploaded trocr-tulip-final.zip as a dataset and added it as input."
    )
print("Model dir:", MODEL_DIR)

# Data dataset: wherever test.csv lives
DATA_DIR = find_dir_containing("test.csv")
if DATA_DIR is None:
    raise FileNotFoundError(
        "Could not find test.csv under /kaggle/input. "
        "Make sure you uploaded tulip-inference-data.zip as a dataset and added it as input."
    )
print("Data dir:", DATA_DIR)

IMAGES_DIR = os.path.join(DATA_DIR, "images")           # labeled May crops (train/val/test)
UNSEEN_DIR = os.path.join(DATA_DIR, "imagess")           # unlabeled April crops (real unseen data)
TEST_CSV = os.path.join(DATA_DIR, "test.csv")

# CELL 3: LOAD MODEL + PROCESSOR ON GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

processor = TrOCRProcessor.from_pretrained(MODEL_DIR)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
model.to(device).eval()

# use_cache was saved as False from training (gradient checkpointing artifact) -
# re-enable it for fast generation. Keep beam=4 here since we have GPU headroom.
model.generation_config.use_cache = True

# CELL 4: PART A - EVALUATE ON LABELED TEST SET (gives a real CER number)
print("\n" + "=" * 60)
print("PART A: EVALUATING ON test.csv (ground-truth labeled)")
print("=" * 60)

test_df = pd.read_csv(TEST_CSV)
cer_metric = evaluate.load("cer")

predictions, references = [], []
start = time.time()
with torch.no_grad():
    for i, row in test_df.iterrows():
        image_name = str(row["Filename"]).strip()
        true_text = str(row["Text"]).strip()
        image = Image.open(os.path.join(IMAGES_DIR, image_name)).convert("RGB")
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values)
        pred_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        predictions.append(pred_text)
        references.append(true_text)

test_cer = cer_metric.compute(predictions=predictions, references=references)
elapsed = time.time() - start
print(f"\nTest set size: {len(test_df)} images")
print(f"FINAL TEST CER (Character Error Rate): {test_cer:.4f}")
print(f"  -> {(1 - test_cer) * 100:.1f}% character-level accuracy on held-out labeled data")
print(f"Time: {elapsed:.1f}s ({elapsed/len(test_df):.2f}s/image on {device})")

# Save a side-by-side comparison for the presentation
test_results_df = pd.DataFrame({
    "filename": test_df["Filename"],
    "column_type": test_df["Column_Type"],
    "ground_truth": references,
    "predicted": predictions,
    "exact_match": [p.strip() == r.strip() for p, r in zip(predictions, references)],
})
test_results_df.to_csv("/kaggle/working/test_set_evaluation.csv", index=False)
exact_match_rate = test_results_df["exact_match"].mean()
print(f"Exact-match rate (whole field correct): {exact_match_rate * 100:.1f}%")

# CELL 5: PART B - RUN ON REAL UNSEEN DATA (April logs, no ground truth)
print("\n" + "=" * 60)
print("PART B: RUNNING INFERENCE ON UNSEEN REAL DATA (April logs)")
print("=" * 60)

filenames = sorted(f for f in os.listdir(UNSEEN_DIR) if f.lower().endswith(".png"))
print(f"Found {len(filenames)} unseen images.")

results = []
start = time.time()
with torch.no_grad():
    for i, filename in enumerate(filenames):
        image = Image.open(os.path.join(UNSEEN_DIR, filename)).convert("RGB")
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values)
        predicted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        column_type = filename.rsplit("_", 1)[-1].replace(".png", "")
        results.append([filename, predicted_text, column_type])

        if (i + 1) % 100 == 0 or (i + 1) == len(filenames):
            elapsed = time.time() - start
            print(f"  {i + 1}/{len(filenames)} done ({(i+1)/elapsed:.2f} img/s, {elapsed:.1f}s elapsed)")

with open("/kaggle/working/predictions_unseen_april.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "predicted_text", "column_type"])
    writer.writerows(results)

print("\nDone. Download these from the notebook's Output tab:")
print("  - test_set_evaluation.csv     (accuracy vs ground truth, for the CTO number)")
print("  - predictions_unseen_april.csv (real-data predictions, for spot-checking)")
