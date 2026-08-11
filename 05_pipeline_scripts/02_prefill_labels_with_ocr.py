import csv
import os
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# --- CONFIGURATION ---
# Used originally to pre-fill the May labels (now already in 04_labels/train,val,test.csv).
# The natural next use is the still-unlabeled April crops below.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = PROJECT_ROOT
IMAGES_DIR = os.path.join(PROJECT_ROOT, "03_cropped_cells", "april_unlabeled")
LABELS_CSV = os.path.join(PROJECT_ROOT, "04_labels", "april_crops_unlabeled.csv")

print("Loading TrOCR model to pre-fill labels...")
device = "cpu" # CPU is fine for this, it just takes a few minutes
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
model.to(device).eval()

print("Reading labels.csv...")
rows = []
with open(LABELS_CSV, mode='r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

print(f"Found {len(rows)} images to process. This will take a few minutes...")

# Process and pre-fill
for i, row in enumerate(rows):
    if not row['text'].strip(): # If text is empty
        img_path = os.path.join(IMAGES_DIR, row['filename'])
        if os.path.exists(img_path):
            image = Image.open(img_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(inputs, max_new_tokens=50)
            raw_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            row['text'] = raw_text
            
    if (i + 1) % 100 == 0:
        print(f"  Processed {i + 1}/{len(rows)} images...")

# Save the updated CSV
print("Saving updated labels.csv...")
with open(LABELS_CSV, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['filename', 'text', 'column_type'])
    writer.writeheader()
    writer.writerows(rows)

print("Done! Open 'labels.csv' in Excel to fix the typos.")