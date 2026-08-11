import fitz
import cv2
import numpy as np
from PIL import Image
import os
import glob
import csv
import re

# --- CONFIGURATION ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_FOLDER = os.path.join(PROJECT_ROOT, "02_prepped_pdfs", "april")
DATASET_DIR = PROJECT_ROOT
IMAGES_DIR = os.path.join(PROJECT_ROOT, "03_cropped_cells", "april_unlabeled")
DPI = 300

# EXACT COLUMN PERCENTAGES
COL_NAME_START = 0.019  
COL_NAME_END = 0.256    
COL_DOB_START = 0.256   
COL_DOB_END = 0.347     
COL_EXAM_START = 0.450  
COL_EXAM_END = 0.575    

os.makedirs(IMAGES_DIR, exist_ok=True)

all_labels = []

print("Starting Dataset Creation...")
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
            "name": (int(w * COL_NAME_START), int(w * COL_NAME_END)),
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
                side_margin = 4
                cell_crop = img[y0_crop:y1_crop, x0+side_margin:x1-side_margin]
                
                g = cv2.cvtColor(cell_crop, cv2.COLOR_RGB2GRAY)
                g = cv2.dilate(g, np.ones((2,2), np.uint8), iterations=1)
                
                # Massive White Padding (50px on all sides)
                g = cv2.copyMakeBorder(g, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
                
                img_pil = Image.fromarray(g).convert("RGB")
                filename = f"{base_name}_{col_name}.png"
                img_pil.save(os.path.join(IMAGES_DIR, filename))
                
                all_labels.append([filename, "", col_name])

    doc.close()

csv_path = os.path.join(DATASET_DIR, "04_labels", "april_crops_unlabeled.csv")
with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['filename', 'text', 'column_type'])
    writer.writerows(all_labels)

print(f"\nDone! Created {len(all_labels)} unique image crops.")
print(f"Images saved to: {IMAGES_DIR}")
print(f"Labels saved to: {csv_path}")

# import fitz
# import cv2
# import numpy as np
# from PIL import Image
# import os
# import glob
# import csv
# import re

# # --- CONFIGURATION ---
# PDF_FOLDER = os.path.join(PROJECT_ROOT, "02_prepped_pdfs", "april")
# DATASET_DIR = PROJECT_ROOT
# IMAGES_DIR = os.path.join(DATASET_DIR, "imagess")
# DPI = 300

# # ROTATION CONFIGURATION
# # Use cv2.ROTATE_180 if pages are upside down.
# # Use cv2.ROTATE_90_COUNTERCLOCKWISE if pages are sideways (rotated 90 deg clockwise).
# ROTATION_TYPE = cv2.ROTATE_180 

# # EXACT COLUMN PERCENTAGES
# COL_NAME_START = 0.019  
# COL_NAME_END = 0.256    
# COL_DOB_START = 0.256   
# COL_DOB_END = 0.347     
# COL_EXAM_START = 0.450  
# COL_EXAM_END = 0.575    

# os.makedirs(IMAGES_DIR, exist_ok=True)

# all_labels = []

# print("Starting Dataset Creation...")
# pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))

# if not pdf_files:
#     print("No PDFs found!")
#     exit()

# for pdf_path in pdf_files:
#     print(f"\nProcessing: {os.path.basename(pdf_path)}")
#     doc = fitz.open(pdf_path)
    
#     pdf_base = os.path.basename(pdf_path).replace('.pdf', '')
#     pdf_base = re.sub(r'[^a-zA-Z0-9]', '_', pdf_base)
    
#     for page_num in range(len(doc)):
#         page = doc[page_num]
#         mat = fitz.Matrix(DPI / 72, DPI / 72)
#         pix = page.get_pixmap(matrix=mat)
        
#         # 1. Convert PDF page to Numpy Array
#         img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
#         if pix.n == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
#         else: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#         # 2. ROTATE THE IMAGE HERE (Before any line detection or cropping)
#         img = cv2.rotate(img, ROTATION_TYPE)

#         h, w = img.shape[:2]
#         gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

#         # 3. Robust Line Detection (Now works on correctly oriented image)
#         _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
#         kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.15), 1))
#         hlines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
#         y_proj = np.sum(hlines, axis=1)
#         line_ys = np.where(y_proj > w * 0.10 * 255)[0]

#         row_lines = []
#         if len(line_ys) > 0:
#             current_group = [line_ys[0]]
#             for y in line_ys[1:]:
#                 if y - current_group[-1] <= 20: current_group.append(y)
#                 else: row_lines.append(int(np.mean(current_group))); current_group = [y]
#             row_lines.append(int(np.mean(current_group)))

#         if len(row_lines) < 3: 
#             print(f"  Skipping page {page_num+1}: Not enough grid lines detected.")
#             continue

#         # Adaptive Heights
#         heights = [row_lines[i+1] - row_lines[i] for i in range(1, len(row_lines)-1)]
#         sorted_h = sorted(heights)
#         trim = max(1, int(len(sorted_h) * 0.15))
#         trimmed_h = sorted_h[trim:-trim] if len(sorted_h) > 3 else sorted_h
#         median_h = np.median(trimmed_h)

#         cols = {
#             "name": (int(w * COL_NAME_START), int(w * COL_NAME_END)),
#             "dob":  (int(w * COL_DOB_START),  int(w * COL_DOB_END)),
#             "exam": (int(w * COL_EXAM_START), int(w * COL_EXAM_END))
#         }

#         for i in range(1, len(row_lines) - 1):
#             y0 = row_lines[i]
#             y1 = row_lines[i+1]
#             row_height = y1 - y0
            
#             # 1. Skip "HISTORY" rows and merged rows
#             if row_height < (median_h * 0.85) or row_height > (median_h * 1.40): 
#                 continue
            
#             # 2. THE ULTIMATE BLANK CHECK (Dark Pixel Counter)
#             inner_name_crop = img[y0+5:y1-5, int(w*COL_NAME_START)+5:int(w*COL_NAME_END)-5]
#             gray_inner = cv2.cvtColor(inner_name_crop, cv2.COLOR_RGB2GRAY)
            
#             dark_pixels = np.sum(gray_inner < 100)
            
#             if dark_pixels < 50:
#                 continue
            
#             # 3. Expansion
#             expand_top = 2
#             expand_bottom = 6
#             y0_crop = max(0, y0 - expand_top)
#             y1_crop = min(h, y1 + expand_bottom)
            
#             base_name = f"{pdf_base}_p{page_num+1}_r{i}"
            
#             for col_name, (x0, x1) in cols.items():
#                 side_margin = 4
#                 cell_crop = img[y0_crop:y1_crop, x0+side_margin:x1-side_margin]
                
#                 g = cv2.cvtColor(cell_crop, cv2.COLOR_RGB2GRAY)
#                 g = cv2.dilate(g, np.ones((2,2), np.uint8), iterations=1)
                
#                 # Massive White Padding
#                 g = cv2.copyMakeBorder(g, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
                
#                 img_pil = Image.fromarray(g).convert("RGB")
#                 filename = f"{base_name}_{col_name}.png"
#                 img_pil.save(os.path.join(IMAGES_DIR, filename))
                
#                 all_labels.append([filename, "", col_name])

#     doc.close()

# csv_path = os.path.join(DATASET_DIR, "04_labels", "april_crops_unlabeled.csv")
# with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
#     writer = csv.writer(f)
#     writer.writerow(['filename', 'text', 'column_type'])
#     writer.writerows(all_labels)

# print(f"\nDone! Created {len(all_labels)} unique image crops.")
# print(f"Images saved to: {IMAGES_DIR}")
# print(f"Labels saved to: {csv_path}") 