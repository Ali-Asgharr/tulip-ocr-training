# ============================================================
# TULIP OCR v2 - FINE-TUNE trocr-base-handwritten (RUN ON KAGGLE GPU)
# ============================================================
# This is the "v2" experiment: same training recipe as the original run
# (model-training.txt), but with two changes:
#   1. Base model: microsoft/trocr-base-handwritten instead of trocr-base-printed
#      (the source documents are 100% cursive handwriting, confirmed by
#      visually inspecting the scanned PDFs - handwritten-base should be a
#      better starting point than printed-base).
#   2. Training data: corrected crops where the Name column no longer clips
#      trailing cursive letters (confirmed visually - names like "Anabel" and
#      "Sandra" were being cut off at the exact column boundary with 0 margin).
#
# Before running:
#   1. Re-upload the NEW kaggle_upload/tulip-inference-data.zip as a new
#      VERSION of your existing "tulip-inference-data" Kaggle dataset
#      (on the dataset page: "New Version" -> upload -> the crops are fixed now).
#   2. New Notebook -> Add Input -> tulip-inference-data (and you don't need
#      the old model dataset for this one, this trains from scratch).
#   3. Settings -> Accelerator -> GPU.
#   4. Run all cells. Training ~10 epochs on 653 images, should take well
#      under an hour on a T4.
# ============================================================

# CELL 1: INSTALL + IMPORTS
!pip install transformers datasets evaluate jiwer pillow accelerate rapidfuzz -q

import os
import csv
import time
import difflib
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import evaluate

# CELL 2: LOCATE INPUT DATASET
INPUT_ROOT = "/kaggle/input"
print("Available input datasets:", os.listdir(INPUT_ROOT))

def find_dir_containing(filename, root=INPUT_ROOT):
    for dirpath, _, filenames in os.walk(root):
        if filename in filenames:
            return dirpath
    return None

DATA_DIR = find_dir_containing("train.csv")
if DATA_DIR is None:
    raise FileNotFoundError("Could not find train.csv under /kaggle/input - upload/attach tulip-inference-data.")
print("Data dir:", DATA_DIR)

IMAGES_DIR = os.path.join(DATA_DIR, "images")
UNSEEN_DIR = os.path.join(DATA_DIR, "imagess")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
VAL_CSV = os.path.join(DATA_DIR, "val.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
NAMES_CSV = os.path.join(DATA_DIR, "unique-names.csv")

# CELL 3: DATASET CLASS (same as original training script)
class TulipOCRDataset(Dataset):
    def __init__(self, csv_path, image_dir, processor, max_target_length=128):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_name = str(row["Filename"]).strip()
        text = str(row["Text"]).strip()

        image = Image.open(os.path.join(self.image_dir, image_name)).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()

        labels = self.processor.tokenizer(
            text, padding="max_length", max_length=self.max_target_length, truncation=True
        ).input_ids
        labels = [l if l != self.processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

# CELL 4: LOAD BASE MODEL (handwritten this time, not printed)
model_name = "microsoft/trocr-base-handwritten"
print(f"Loading base model: {model_name}")
processor = TrOCRProcessor.from_pretrained(model_name)
model = VisionEncoderDecoderModel.from_pretrained(model_name)

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

model.generation_config.max_length = 128
model.generation_config.early_stopping = True
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.length_penalty = 2.0
model.generation_config.num_beams = 4
model.gradient_checkpointing_enable()

# CELL 5: DATASETS
train_dataset = TulipOCRDataset(TRAIN_CSV, IMAGES_DIR, processor)
val_dataset = TulipOCRDataset(VAL_CSV, IMAGES_DIR, processor)
test_dataset = TulipOCRDataset(TEST_CSV, IMAGES_DIR, processor)
print(f"Train: {len(train_dataset)}  Val: {len(val_dataset)}  Test: {len(test_dataset)}")

# CELL 6: METRIC + TRAINING ARGS (identical recipe to the original printed run)
cer_metric = evaluate.load("cer")

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)
    return {"cer": cer_metric.compute(predictions=pred_str, references=label_str)}

training_args = Seq2SeqTrainingArguments(
    output_dir="/kaggle/working/trocr-tulip-handwritten-v2",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    predict_with_generate=True,
    fp16=True,
    learning_rate=5e-5,
    num_train_epochs=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="cer",
    greater_is_better=False,
    save_total_limit=2,
    logging_steps=10,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model,
    processing_class=processor,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

print("=" * 60)
print("TRAINING trocr-base-handwritten on corrected crops...")
print("=" * 60)
trainer.train()

# CELL 7: SAVE MODEL
final_model_path = "/kaggle/working/trocr-tulip-handwritten-final"
trainer.save_model(final_model_path)
processor.save_pretrained(final_model_path)
model.generation_config.use_cache = True  # avoid re-baking the slow-inference bug into the saved config
model.generation_config.save_pretrained(final_model_path)
print(f"Model saved to: {final_model_path} - download this folder (zip it first) from the Output tab.")

# CELL 8: EVALUATE ON TEST SET, WITH CONFIDENCE SCORES
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

def generate_with_confidence(pixel_values):
    """Returns (predicted_text, confidence) where confidence is the mean
    per-token probability of the generated sequence (0-1, higher = more sure)."""
    with torch.no_grad():
        out = model.generate(
            pixel_values, output_scores=True, return_dict_in_generate=True
        )
    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    try:
        # beam_indices is required with beam search (num_beams>1) - without it,
        # compute_transition_scores assumes beam 0 always won, which is wrong most
        # of the time and either crashes or silently returns garbage. This was
        # missing before and caused ~30% of predictions (including correct ones)
        # to get a bogus confidence=0.0 and be wrongly flagged for review.
        transition_scores = model.compute_transition_scores(
            out.sequences, out.scores, out.beam_indices, normalize_logits=True
        )
        valid = transition_scores[0][transition_scores[0] > -float("inf")]
        confidence = float(torch.exp(valid.mean())) if len(valid) > 0 else 0.0
    except RuntimeError:
        # Fallback for any remaining genuine edge case (e.g. a fully degenerate
        # near-blank crop) - treat as automatically low-confidence rather than
        # crashing the run.
        confidence = 0.0
    return text, confidence

print("\n" + "=" * 60)
print("EVALUATING ON test.csv")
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
print(f"v2 (handwritten base, fixed crops) TEST CER: {test_cer:.4f}")
print(f"v2 exact-match rate: {test_results_df['exact_match'].mean()*100:.1f}%")
print(f"Compare against v1 (printed base, original crops): CER 0.0627, exact-match 74.4%")

# CELL 9: CROSS-CHECK NAMES AGAINST unique-names.csv REFERENCE ROSTER
known_df = pd.read_csv(NAMES_CSV)
known_names = known_df["Name(s) on Record"].dropna().astype(str).tolist()

def best_name_match(predicted_name):
    matches = difflib.get_close_matches(predicted_name, known_names, n=1, cutoff=0.0)
    if not matches:
        return "", 0.0
    match = matches[0]
    score = difflib.SequenceMatcher(None, predicted_name, match).ratio()
    return match, round(score, 3)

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

test_results_df = add_flags(test_results_df)
test_results_df.to_csv("/kaggle/working/test_set_evaluation_v2.csv", index=False)
print(f"Flagged for review: {test_results_df['flagged_for_review'].sum()} / {len(test_results_df)} "
      f"({test_results_df['flagged_for_review'].mean()*100:.1f}%)")

# CELL 10: RUN ON UNSEEN REAL DATA (April) WITH CONFIDENCE + ROSTER CROSS-CHECK
print("\n" + "=" * 60)
print("RUNNING ON UNSEEN APRIL DATA")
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
    results.append({
        "filename": filename, "predicted_text": pred_text,
        "column_type": column_type, "confidence": round(confidence, 3),
    })
    if (i + 1) % 100 == 0 or (i + 1) == len(filenames):
        elapsed = time.time() - start
        print(f"  {i+1}/{len(filenames)} done ({(i+1)/elapsed:.2f} img/s)")

unseen_df = pd.DataFrame(results)
unseen_df = add_flags(unseen_df.rename(columns={"predicted_text": "predicted"})).rename(columns={"predicted": "predicted_text"})
unseen_df.to_csv("/kaggle/working/predictions_unseen_april_v2.csv", index=False)
print(f"Flagged for review: {unseen_df['flagged_for_review'].sum()} / {len(unseen_df)} "
      f"({unseen_df['flagged_for_review'].mean()*100:.1f}%)")

print("\nDone. Download from the Output tab:")
print("  - test_set_evaluation_v2.csv       (v2 accuracy vs ground truth + confidence + flags)")
print("  - predictions_unseen_april_v2.csv  (v2 real-data predictions + confidence + flags)")
print("  - trocr-tulip-handwritten-final/   (the new model folder)")
