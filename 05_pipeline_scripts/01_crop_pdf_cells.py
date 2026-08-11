import fitz
import cv2
import numpy as np
from PIL import Image
import os
import glob
import csv
import re

# --- CONFIGURATION ---
# Set to "april" or "may" depending on which prepped PDFs you're cropping.
TARGET = "april"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_FOLDER = os.path.join(PROJECT_ROOT, "02_prepped_pdfs", TARGET)
IMAGES_DIR = os.path.join(PROJECT_ROOT, "03_cropped_cells", "april_unlabeled" if TARGET == "april" else "may_labeled")
CSV_OUTPUT = os.path.join(PROJECT_ROOT, "04_labels", "april_crops_unlabeled.csv" if TARGET == "april" else "may_crops_raw.csv")
DPI = 300

# Set True only if the source PDF pages are upside down and need correcting before
# cropping. The raw April scans needed this; it was already applied when creating
# 02_prepped_pdfs/april/, so this should normally stay False here.
ROTATE_180 = False

# EXACT COLUMN PERCENTAGES
COL_NAME_START = 0.019
COL_NAME_END = 0.256
COL_DOB_START = 0.256
COL_DOB_END = 0.347
COL_EXAM_START = 0.450
COL_EXAM_END = 0.575

# Name column crop is widened into the gap before DOB - cursive names were getting
# clipped at the exact column line with ~0 margin (confirmed visually: trailing
# letters like the tail of "Anabel" or "Sandra" were cut off). DOB's own crop is
# unaffected - it still starts at the same place it always did.
NAME_EXTRA_RIGHT_PX = 40

os.makedirs(IMAGES_DIR, exist_ok=True)

all_labels = []

print(f"Starting Dataset Creation for: {TARGET}")
pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))

if not pdf_files:
    print("No PDFs found!")
    exit()

for pdf_path in pdf_files:
    print(f"\nProcessing: {os.path.basename(pdf_path)}")
    doc = fitz.open(pdf_path)

    pdf_base = os.path.basename(pdf_path).replace('.pdf', '')
    pdf_base = re.sub(r'[^a-zA-Z0-9]', '_', pdf_base)

    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(DPI / 72, DPI / 72)
        pix = page.get_pixmap(matrix=mat)

        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if ROTATE_180:
            img = cv2.rotate(img, cv2.ROTATE_180)

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Robust Line Detection
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.15), 1))
        hlines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
        y_proj = np.sum(hlines, axis=1)
        line_ys = np.where(y_proj > w * 0.10 * 255)[0]

        row_lines = []
        if len(line_ys) > 0:
            current_group = [line_ys[0]]
            for y in line_ys[1:]:
                if y - current_group[-1] <= 20: current_group.append(y)
                else: row_lines.append(int(np.mean(current_group))); current_group = [y]
            row_lines.append(int(np.mean(current_group)))

        if len(row_lines) < 3: continue

        # Adaptive Heights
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

            # 1. Skip "HISTORY" rows and merged rows
            if row_height < (median_h * 0.85) or row_height > (median_h * 1.40):
                continue

            # 2. THE ULTIMATE BLANK CHECK (Dark Pixel Counter)
            # We look strictly INSIDE the grid lines (y0+5 to y1-5) to avoid the black borders
            inner_name_crop = img[y0+5:y1-5, int(w*COL_NAME_START)+5:int(w*COL_NAME_END)-5]
            gray_inner = cv2.cvtColor(inner_name_crop, cv2.COLOR_RGB2GRAY)

            # Count pixels that are actually dark (ink)
            dark_pixels = np.sum(gray_inner < 100)

            # If there are fewer than 50 dark pixels, it's a blank row. Skip it.
            if dark_pixels < 50:
                continue

            # 3. Expansion (Only applied AFTER we know it has text)
            expand_top = 2
            expand_bottom = 6
            y0_crop = max(0, y0 - expand_top)
            y1_crop = min(h, y1 + expand_bottom)

            base_name = f"{pdf_base}_p{page_num+1}_r{i}"

            # Process in logical order: Name, DOB, Exam
            for col_name, (x0, x1) in cols.items():
                # Only trim a margin on the LEFT for name (keep the right edge wide
                # open, since that's the side that was getting clipped). Other
                # columns keep symmetric margins as before.
                if col_name == "name":
                    left_margin, right_margin = 4, 0
                else:
                    left_margin, right_margin = 4, 4
                cell_crop = img[y0_crop:y1_crop, x0 + left_margin:x1 - right_margin]

                g = cv2.cvtColor(cell_crop, cv2.COLOR_RGB2GRAY)
                g = cv2.dilate(g, np.ones((2, 2), np.uint8), iterations=1)

                # Massive White Padding (50px on all sides)
                g = cv2.copyMakeBorder(g, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)

                img_pil = Image.fromarray(g).convert("RGB")
                filename = f"{base_name}_{col_name}.png"
                img_pil.save(os.path.join(IMAGES_DIR, filename))

                all_labels.append([filename, "", col_name])

    doc.close()

with open(CSV_OUTPUT, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['filename', 'text', 'column_type'])
    writer.writerows(all_labels)

print(f"\nDone! Created {len(all_labels)} unique image crops.")
print(f"Images saved to: {IMAGES_DIR}")
print(f"Labels saved to: {CSV_OUTPUT}")
