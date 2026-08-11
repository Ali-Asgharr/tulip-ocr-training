import fitz
import cv2
import numpy as np
import glob
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_FOLDER = os.path.join(PROJECT_ROOT, "02_prepped_pdfs", "april")
DPI = 300

COL_NAME_START = 0.019
COL_NAME_END = 0.256
COL_DOB_START = 0.256
COL_DOB_END = 0.347
COL_EXAM_START = 0.450
COL_EXAM_END = 0.575

def dark_pixel_count(img, y0, y1, x0, x1):
    crop = img[y0+5:y1-5, x0+5:x1-5]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return int(np.sum(gray < 100))

suspects = []
total_rows_seen = 0
currently_dropped_rows = 0

for pdf_path in sorted(glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))):
    doc = fitz.open(pdf_path)
    pdf_base = os.path.basename(pdf_path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(DPI / 72, DPI / 72)
        pix = page.get_pixmap(matrix=mat)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB) if pix.n == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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

        name_x = (int(w * COL_NAME_START), int(w * COL_NAME_END))
        dob_x = (int(w * COL_DOB_START), int(w * COL_DOB_END))
        exam_x = (int(w * COL_EXAM_START), int(w * COL_EXAM_END))

        for i in range(1, len(row_lines) - 1):
            y0, y1 = row_lines[i], row_lines[i+1]
            row_height = y1 - y0
            if row_height < (median_h * 0.85) or row_height > (median_h * 1.40):
                continue

            total_rows_seen += 1
            name_dark = dark_pixel_count(img, y0, y1, *name_x)
            dob_dark = dark_pixel_count(img, y0, y1, *dob_x)
            exam_dark = dark_pixel_count(img, y0, y1, *exam_x)

            # This mirrors data-creation.py's current skip rule: name < 50 dark pixels -> row dropped entirely
            if name_dark < 50:
                currently_dropped_rows += 1
                # Is there real content elsewhere that's being thrown away?
                if exam_dark > 80 or dob_dark > 80:
                    suspects.append({
                        "file": pdf_base, "page": page_num + 1, "row": i,
                        "name_dark": name_dark, "dob_dark": dob_dark, "exam_dark": exam_dark,
                    })
    doc.close()

print(f"Total candidate rows scanned: {total_rows_seen}")
print(f"Rows currently dropped by the name<50 blank filter: {currently_dropped_rows}")
print(f"Of those, rows with real ink in DOB or Exam (likely ditto-mark / multi-exam rows lost): {len(suspects)}")
print()
for s in suspects[:40]:
    print(f"  {s['file']} p{s['page']} row{s['row']}  name_ink={s['name_dark']:4d}  dob_ink={s['dob_dark']:4d}  exam_ink={s['exam_dark']:4d}")
