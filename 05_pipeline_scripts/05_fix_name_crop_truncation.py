import fitz
import cv2
import numpy as np
from PIL import Image
import os
import glob
import shutil

# --- CONFIGURATION ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_FOLDER = os.path.join(PROJECT_ROOT, "02_prepped_pdfs", "may")
DATASET_DIR = PROJECT_ROOT
IMAGES_DIR = os.path.join(PROJECT_ROOT, "03_cropped_cells", "may_labeled")
BACKUP_DIR = os.path.join(PROJECT_ROOT, "03_cropped_cells", "may_labeled_backup_pre_crop_fix")
DPI = 300

COL_NAME_START = 0.019
COL_NAME_END = 0.256
COL_DOB_START = 0.256
COL_DOB_END = 0.347
COL_EXAM_START = 0.450
COL_EXAM_END = 0.575

# FIX: cursive names were getting clipped at the exact column line with ~0 margin
# (confirmed visually - letters like the tail of "Anabel" or "Sandra" touch the
# right edge of the crop). Give the name column extra room on the right, into
# the gap before DOB, so trailing letters aren't cut off. DOB's own crop is
# unaffected - it still starts at the same place it always did.
NAME_EXTRA_RIGHT_PX = 40

# Back up the original crops before overwriting, just in case.
if os.path.exists(IMAGES_DIR) and not os.path.exists(BACKUP_DIR):
    shutil.copytree(IMAGES_DIR, BACKUP_DIR)
    print(f"Backed up original crops to: {BACKUP_DIR}")

os.makedirs(IMAGES_DIR, exist_ok=True)

pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
if not pdf_files:
    print("No PDFs found!")
    exit()

new_filenames = set()
regenerated_count = 0

for pdf_path in pdf_files:
    print(f"\nProcessing: {os.path.basename(pdf_path)}")
    doc = fitz.open(pdf_path)

    import re
    pdf_base = os.path.basename(pdf_path).replace('.pdf', '')
    pdf_base = re.sub(r'[^a-zA-Z0-9]', '_', pdf_base)

    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(DPI / 72, DPI / 72)
        pix = page.get_pixmap(matrix=mat)

        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.15), 1))
        hlines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
        y_proj = np.sum(hlines, axis=1)
        line_ys = np.where(y_proj > w * 0.10 * 255)[0]

        row_lines = []
        if len(line_ys) > 0:
            current_group = [line_ys[0]]
            for y in line_ys[1:]:
                if y - current_group[-1] <= 20:
                    current_group.append(y)
                else:
                    row_lines.append(int(np.mean(current_group)))
                    current_group = [y]
            row_lines.append(int(np.mean(current_group)))

        if len(row_lines) < 3:
            continue

        heights = [row_lines[i+1] - row_lines[i] for i in range(1, len(row_lines)-1)]
        sorted_h = sorted(heights)
        trim = max(1, int(len(sorted_h) * 0.15))
        trimmed_h = sorted_h[trim:-trim] if len(sorted_h) > 3 else sorted_h
        median_h = np.median(trimmed_h)

        cols = {
            "name": (int(w * COL_NAME_START), int(w * COL_NAME_END) + NAME_EXTRA_RIGHT_PX),
            "dob":  (int(w * COL_DOB_START),  int(w * COL_DOB_END)),
            "exam": (int(w * COL_EXAM_START), int(w * COL_EXAM_END))
        }

        for i in range(1, len(row_lines) - 1):
            y0 = row_lines[i]
            y1 = row_lines[i+1]
            row_height = y1 - y0

            if row_height < (median_h * 0.85) or row_height > (median_h * 1.40):
                continue

            inner_name_crop = img[y0+5:y1-5, int(w*COL_NAME_START)+5:int(w*COL_NAME_END)-5]
            gray_inner = cv2.cvtColor(inner_name_crop, cv2.COLOR_RGB2GRAY)
            dark_pixels = np.sum(gray_inner < 100)
            if dark_pixels < 50:
                continue

            expand_top = 2
            expand_bottom = 6
            y0_crop = max(0, y0 - expand_top)
            y1_crop = min(h, y1 + expand_bottom)

            base_name = f"{pdf_base}_p{page_num+1}_r{i}"

            for col_name, (x0, x1) in cols.items():
                # Only trim a margin on the LEFT for name (keep right edge wide-open,
                # since that's the side that was getting clipped). Other columns keep
                # symmetric margins as before.
                if col_name == "name":
                    left_margin, right_margin = 4, 0
                else:
                    left_margin, right_margin = 4, 4
                cell_crop = img[y0_crop:y1_crop, x0 + left_margin:x1 - right_margin]

                g = cv2.cvtColor(cell_crop, cv2.COLOR_RGB2GRAY)
                g = cv2.dilate(g, np.ones((2, 2), np.uint8), iterations=1)
                g = cv2.copyMakeBorder(g, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)

                img_pil = Image.fromarray(g).convert("RGB")
                filename = f"{base_name}_{col_name}.png"
                img_pil.save(os.path.join(IMAGES_DIR, filename))
                new_filenames.add(filename)
                regenerated_count += 1

    doc.close()

print(f"\nDone. Regenerated {regenerated_count} crops into: {IMAGES_DIR}")

# --- VERIFY: every filename referenced by train/val/test.csv must exist in the new set ---
import csv
missing = []
for split in ["train.csv", "val.csv", "test.csv"]:
    path = os.path.join(DATASET_DIR, "04_labels", split)
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row["Filename"].strip()
            if fn not in new_filenames:
                missing.append((split, fn))

if missing:
    print(f"\nWARNING: {len(missing)} labeled filenames are MISSING from the regenerated crops:")
    for split, fn in missing[:20]:
        print(f"  [{split}] {fn}")
    print("\nOriginal crops were backed up to images_backup_original/ - nothing is lost.")
else:
    print("\nVerified: all filenames in train.csv/val.csv/test.csv exist in the regenerated images/ folder.")
