# ============================================================
# CELL 1: INSTALL REQUIRED LIBRARIES
# ============================================================
!pip install transformers datasets evaluate jiwer pillow accelerate -q

import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor, 
    VisionEncoderDecoderModel, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments
)
import evaluate

# ============================================================
# CELL 2: SET YOUR DATASET PATH
# ============================================================
DATASET_PATH = '/kaggle/input/datasets/oaamaks/tulip-ocr-dataset'

if not os.path.exists(DATASET_PATH):
    print(f"ERROR: Path '{DATASET_PATH}' not found!")
    print("Available datasets in /kaggle/input/:")
    print(os.listdir('/kaggle/input/'))
else:
    print(f"Dataset found at: {DATASET_PATH}")
    print("Contents:", os.listdir(DATASET_PATH))

# ============================================================
# CELL 3: DEFINE THE IMAGE PATH (handle zip extraction structure)
# ============================================================
base_images_path = os.path.join(DATASET_PATH, 'images')
nested_images_path = os.path.join(DATASET_PATH, 'images', 'images')

if os.path.exists(base_images_path) and len([f for f in os.listdir(base_images_path) if f.endswith('.png')]) > 0:
    IMAGE_DIR = base_images_path
elif os.path.exists(nested_images_path):
    IMAGE_DIR = nested_images_path
else:
    IMAGE_DIR = DATASET_PATH

print(f"Images directory: {IMAGE_DIR}")
print(f"Number of images found: {len([f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')])}")

# ============================================================
# CELL 4: CUSTOM DATASET CLASS
# ============================================================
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
        image_name = str(row['Filename']).strip()
        text = str(row['Text']).strip()
        
        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")
        
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()
        
        labels = self.processor.tokenizer(
            text, 
            padding="max_length", 
            max_length=self.max_target_length,
            truncation=True
        ).input_ids
        
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

# ============================================================
# CELL 5: LOAD PROCESSOR AND MODEL
# ============================================================
model_name = "microsoft/trocr-base-printed"

print("Loading processor and model... (this may take 1-2 minutes)")
processor = TrOCRProcessor.from_pretrained(model_name)
model = VisionEncoderDecoderModel.from_pretrained(model_name)

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

# FIX: generation settings must be set on model.generation_config, not model.config
# (newer transformers versions raise a ValueError if generation params are found on model.config)
model.generation_config.max_length = 128
model.generation_config.early_stopping = True
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.length_penalty = 2.0
model.generation_config.num_beams = 4

# FIX: Enable gradient checkpointing to reduce GPU memory usage
# (trades a bit of speed for a lot of memory savings)
model.gradient_checkpointing_enable()

print("Model loaded successfully!")

# ============================================================
# CELL 6: CREATE TRAIN AND VALIDATION DATASETS
# ============================================================
train_csv = os.path.join(DATASET_PATH, 'train.csv')
val_csv = os.path.join(DATASET_PATH, 'val.csv')
test_csv = os.path.join(DATASET_PATH, 'test.csv')

if not os.path.exists(train_csv):
    train_csv = os.path.join(DATASET_PATH, 'labels', 'train.csv')
    val_csv = os.path.join(DATASET_PATH, 'labels', 'val.csv')
    test_csv = os.path.join(DATASET_PATH, 'labels', 'test.csv')

train_dataset = TulipOCRDataset(train_csv, IMAGE_DIR, processor)
val_dataset = TulipOCRDataset(val_csv, IMAGE_DIR, processor)
test_dataset = TulipOCRDataset(test_csv, IMAGE_DIR, processor)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# ============================================================
# CELL 7: EVALUATION METRIC (CER - Character Error Rate)
# ============================================================
cer_metric = evaluate.load("cer")

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}

# ============================================================
# CELL 8: TRAINING ARGUMENTS
# ============================================================
training_args = Seq2SeqTrainingArguments(
    output_dir="/kaggle/working/trocr-tulip-radiology",
    per_device_train_batch_size=4,      # FIX: reduced from 16 to avoid CUDA OOM
    per_device_eval_batch_size=4,       # FIX: reduced from 16 to avoid CUDA OOM
    gradient_accumulation_steps=4,      # FIX: added - keeps effective batch size at 4*4=16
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

# ============================================================
# CELL 9: START TRAINING
# ============================================================
trainer = Seq2SeqTrainer(
    model=model,
    processing_class=processor,         # FIX: was tokenizer=processor.feature_extractor
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

print("=" * 50)
print("STARTING TRAINING...")
print("=" * 50)

trainer.train()

print("=" * 50)
print("TRAINING COMPLETE!")
print("=" * 50)

# ============================================================
# CELL 10: EVALUATE ON TEST SET
# ============================================================
print("Evaluating on Test Set...")
test_results = trainer.evaluate(test_dataset)
print(f"\nFINAL TEST CER (Character Error Rate): {test_results['eval_cer']:.4f}")
print(f"A CER of 0.0 means PERFECT. A CER of 1.0 means completely wrong.")

# ============================================================
# CELL 11: SAVE THE FINAL MODEL
# ============================================================
final_model_path = "/kaggle/working/trocr-tulip-final"
trainer.save_model(final_model_path)
processor.save_pretrained(final_model_path)
print(f"\nModel saved to: {final_model_path}")

# ============================================================
# CELL 12: QUICK VISUAL TEST (See the model in action!)
# ============================================================
print("\n--- VISUAL TEST: PREDICTIONS VS GROUND TRUTH ---")
test_df = pd.read_csv(test_csv)

for i in range(min(10, len(test_df))):
    row = test_df.iloc[i]
    image_name = str(row['Filename']).strip()
    true_text = str(row['Text']).strip()
    
    image_path = os.path.join(IMAGE_DIR, image_name)
    image = Image.open(image_path).convert("RGB")
    
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(model.device)
    
    generated_ids = model.generate(pixel_values)
    predicted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"\nFile: {image_name}")
    print(f"  True:      {true_text}")
    print(f"  Predicted: {predicted_text}")
    match = "✅" if predicted_text.strip() == true_text.strip() else "❌"
    print(f"  Match: {match}")