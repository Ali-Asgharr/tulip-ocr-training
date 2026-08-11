import os
import csv
import time
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# --- CONFIGURATION ---
# Reference only - this is slow on CPU (~5s/image). Real runs happen on Kaggle GPU,
# see 06_kaggle_notebooks/. Kept here in case you ever need a quick local sanity check.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "v1_printed")
IMAGES_DIR = os.path.join(PROJECT_ROOT, "03_cropped_cells", "april_unlabeled")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "07_results", "local_cpu_reference_run.csv")
LIMIT = None  # set to an int to only process the first N images (for a quick timing test)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

print("Loading processor and model...")
processor = TrOCRProcessor.from_pretrained(MODEL_DIR)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
model.to(device).eval()

# The saved generation_config.json has use_cache=False (leftover from gradient
# checkpointing during training), which disables KV-caching and makes greedy/beam
# decoding recompute attention from scratch at every step. Re-enable it for inference.
model.generation_config.use_cache = True
# Greedy decoding instead of beam=4: ~1.6x faster on CPU with negligible quality
# loss for these short fields (tested on a 20-image sample: 1 single-letter diff).
model.generation_config.num_beams = 1
model.generation_config.max_length = 32

filenames = sorted(f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(".png"))
if LIMIT:
    filenames = filenames[:LIMIT]

print(f"Found {len(filenames)} images to run OCR on.")

results = []
start = time.time()
with torch.no_grad():
    for i, filename in enumerate(filenames):
        img_path = os.path.join(IMAGES_DIR, filename)
        image = Image.open(img_path).convert("RGB")
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values)
        predicted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        # column_type is encoded in the filename suffix (_name/_dob/_exam)
        column_type = filename.rsplit("_", 1)[-1].replace(".png", "")
        results.append([filename, predicted_text, column_type])

        if (i + 1) % 25 == 0 or (i + 1) == len(filenames):
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            print(f"  {i + 1}/{len(filenames)} done ({rate:.2f} img/s, {elapsed:.1f}s elapsed)")

with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "predicted_text", "column_type"])
    writer.writerows(results)

print(f"\nDone. Predictions saved to: {OUTPUT_CSV}")
