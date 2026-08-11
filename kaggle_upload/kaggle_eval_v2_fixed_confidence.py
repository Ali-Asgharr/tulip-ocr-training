# ============================================================
# TULIP OCR v2 - RE-SCORE WITH FIXED CONFIDENCE (RUN ON KAGGLE GPU)
# ============================================================
# You already trained the handwritten model and have it downloaded as
# trocr-tulip-handwritten-final.zip. This notebook does NOT retrain anything -
# it just loads that model and redoes the confidence scoring + evaluation with
# a bug fixed (the previous run's confidence scores were wrong ~30% of the time,
# including on correct predictions, because compute_transition_scores was
# called without beam_indices - required when using beam search).
#
# Before running:
#   1. Upload trocr-tulip-handwritten-final.zip as a NEW Kaggle Dataset
#      (e.g. slug "tulip-handwritten-model")
#   2. Make sure "tulip-inference-data" (your data dataset) is also attached
#   3. New Notebook -> Add Input -> attach BOTH datasets
#   4. Settings -> Accelerator -> GPU
#   5. Run all cells - this is fast (no training), a few minutes total.
# ============================================================

# CELL 1: INSTALL + IMPORTS
!pip install transformers evaluate jiwer pillow accelerate -q

import os
import time
import difflib
import torch
import pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import evaluate

# CELL 2: LOCATE INPUTS
INPUT_ROOT = "/kaggle/input"
print("Available input datasets:", os.listdir(INPUT_ROOT))

def find_dir_containing(filename, root=INPUT_ROOT):
    for dirpath, _, filenames in os.walk(root):
        if filename in filenames:
            return dirpath
    return None

MODEL_DIR = find_dir_containing("config.json")
if MODEL_DIR is None or "model.safetensors" not in os.listdir(MODEL_DIR):
    raise FileNotFoundError("Could not find the model - upload/attach tulip-handwritten-model.")
print("Model dir:", MODEL_DIR)

DATA_DIR = find_dir_containing("test.csv")
if DATA_DIR is None:
    raise FileNotFoundError("Could not find test.csv - upload/attach tulip-inference-data.")
print("Data dir:", DATA_DIR)

IMAGES_DIR = os.path.join(DATA_DIR, "images")
UNSEEN_DIR = os.path.join(DATA_DIR, "imagess")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
NAMES_CSV = os.path.join(DATA_DIR, "unique-names.csv")

# CELL 3: LOAD MODEL
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
processor = TrOCRProcessor.from_pretrained(MODEL_DIR)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
model.to(device).eval()
model.generation_config.use_cache = True
cer_metric = evaluate.load("cer")

# CELL 4: CONFIDENCE-SCORED GENERATION (bug fixed: beam_indices now passed)
def generate_with_confidence(pixel_values):
    with torch.no_grad():
        out = model.generate(pixel_values, output_scores=True, return_dict_in_generate=True)
    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    try:
        transition_scores = model.compute_transition_scores(
            out.sequences, out.scores, out.beam_indices, normalize_logits=True
        )
        valid = transition_scores[0][transition_scores[0] > -float("inf")]
        confidence = float(torch.exp(valid.mean())) if len(valid) > 0 else 0.0
    except RuntimeError:
        confidence = 0.0
    return text, confidence

# CELL 5: NAME-ROSTER CROSS-CHECK + FLAGGING (same logic as before)
known_df = pd.read_csv(NAMES_CSV)
known_names = known_df["Name(s) on Record"].dropna().astype(str).tolist()

def best_name_match(predicted_name):
    matches = difflib.get_close_matches(predicted_name, known_names, n=1, cutoff=0.0)
    if not matches:
        return "", 0.0
    match = matches[0]
    return match, round(difflib.SequenceMatcher(None, predicted_name, match).ratio(), 3)

def is_valid_date(s):
    import datetime
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            datetime.datetime.strptime(s.strip(), fmt)
            return True
        except ValueError:
            continue
    return False

def add_flags(df):
    matches, scores = [], []
    for _, r in df.iterrows():
        if r["column_type"] == "name":
            m, s = best_name_match(r["predicted"])
        else:
            m, s = "", None
        matches.append(m)
        scores.append(s)
    df["closest_known_name"] = matches
    df["name_match_score"] = scores

    def flag(r):
        if r["column_type"] == "dob" and not is_valid_date(str(r["predicted"])):
            return True
        if r["column_type"] == "name" and r["name_match_score"] is not None and r["name_match_score"] < 0.7:
            return True
        if r["confidence"] < 0.85:
            return True
        return False

    df["flagged_for_review"] = df.apply(flag, axis=1)
    return df

# CELL 6: RE-EVALUATE TEST SET
print("=" * 60)
print("EVALUATING ON test.csv (fixed confidence scoring)")
print("=" * 60)
test_df = pd.read_csv(TEST_CSV)
rows = []
for _, row in test_df.iterrows():
    image_name = str(row["Filename"]).strip()
    true_text = str(row["Text"]).strip()
    image = Image.open(os.path.join(IMAGES_DIR, image_name)).convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
    pred_text, confidence = generate_with_confidence(pixel_values)
    rows.append({
        "filename": image_name, "column_type": row["Column_Type"],
        "ground_truth": true_text, "predicted": pred_text,
        "confidence": round(confidence, 3),
        "exact_match": pred_text.strip() == true_text.strip(),
    })

test_results_df = pd.DataFrame(rows)
test_cer = cer_metric.compute(
    predictions=test_results_df["predicted"].tolist(),
    references=test_results_df["ground_truth"].tolist(),
)
print(f"TEST CER: {test_cer:.4f}")
print(f"Exact-match rate: {test_results_df['exact_match'].mean()*100:.1f}%")
print(f"Rows that hit the confidence fallback (should be near 0 now): "
      f"{(test_results_df['confidence']==0.0).sum()} / {len(test_results_df)}")

test_results_df = add_flags(test_results_df)
test_results_df.to_csv("/kaggle/working/test_set_evaluation_v2_fixed.csv", index=False)
print(f"Flagged for review: {test_results_df['flagged_for_review'].sum()} / {len(test_results_df)} "
      f"({test_results_df['flagged_for_review'].mean()*100:.1f}%)")

# CELL 7: RE-RUN ON UNSEEN APRIL DATA
print("\n" + "=" * 60)
print("RUNNING ON UNSEEN APRIL DATA (fixed confidence scoring)")
print("=" * 60)
filenames = sorted(f for f in os.listdir(UNSEEN_DIR) if f.lower().endswith(".png"))
print(f"Found {len(filenames)} images.")

results = []
start = time.time()
for i, filename in enumerate(filenames):
    image = Image.open(os.path.join(UNSEEN_DIR, filename)).convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
    pred_text, confidence = generate_with_confidence(pixel_values)
    column_type = filename.rsplit("_", 1)[-1].replace(".png", "")
    results.append({"filename": filename, "predicted_text": pred_text,
                     "column_type": column_type, "confidence": round(confidence, 3)})
    if (i + 1) % 100 == 0 or (i + 1) == len(filenames):
        print(f"  {i+1}/{len(filenames)} done ({(i+1)/(time.time()-start):.2f} img/s)")

unseen_df = pd.DataFrame(results)
print(f"Rows that hit the confidence fallback: {(unseen_df['confidence']==0.0).sum()} / {len(unseen_df)}")
unseen_df = add_flags(unseen_df.rename(columns={"predicted_text": "predicted"})).rename(columns={"predicted": "predicted_text"})
unseen_df.to_csv("/kaggle/working/predictions_unseen_april_v2_fixed.csv", index=False)
print(f"Flagged for review: {unseen_df['flagged_for_review'].sum()} / {len(unseen_df)} "
      f"({unseen_df['flagged_for_review'].mean()*100:.1f}%)")

print("\nDone. Download from Output:")
print("  - test_set_evaluation_v2_fixed.csv")
print("  - predictions_unseen_april_v2_fixed.csv")
