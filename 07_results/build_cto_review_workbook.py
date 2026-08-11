"""
Builds a single, presentation-ready Excel workbook from the raw per-field result
CSVs in 07_results/. Pivots the data from one-row-per-field (Name/DOB/Exam as
separate rows) into one-row-per-patient-record, which is what's actually readable
in a meeting.

Run locally: python 07_results/build_cto_review_workbook.py
Output: 07_results/Tulip_OCR_CTO_Review.xlsx
"""
import os
import re
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "07_results")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "Tulip_OCR_CTO_Review.xlsx")

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)
MISMATCH_FILL = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
FLAG_FILL = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
MATCH_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")


def extract_record_id(filename):
    return re.sub(r"_(name|dob|exam)\.png$", "", filename)


def friendly_source(record_id):
    m = re.match(r"(.+)_p(\d+)_r(\d+)$", record_id)
    if not m:
        return record_id
    pdf_base, page, row = m.groups()
    pdf_base = pdf_base.replace("_", " ").title()
    return f"{pdf_base} - Page {page}, Row {row}"


def pivot(df, pred_col, truth_col=None, extra_cols=None):
    extra_cols = extra_cols or []
    df = df.copy()
    df["record_id"] = df["filename"].apply(extract_record_id)

    pieces = []
    for ct in ["name", "dob", "exam"]:
        cols = ["record_id", pred_col] + ([truth_col] if truth_col else []) + extra_cols
        sub = df[df["column_type"] == ct][cols].copy()
        rename = {pred_col: f"{ct}_predicted"}
        if truth_col:
            rename[truth_col] = f"{ct}_ground_truth"
        for c in extra_cols:
            rename[c] = f"{ct}_{c}"
        sub = sub.rename(columns=rename).set_index("record_id")
        pieces.append(sub)

    result = pieces[0]
    for p in pieces[1:]:
        result = result.join(p, how="outer")
    result = result.reset_index()
    result.insert(0, "Source (PDF, page, row)", result["record_id"].apply(friendly_source))
    result = result.drop(columns=["record_id"])
    return result


def style_sheet(ws, df, mismatch_cols=None, flag_cols=None):
    mismatch_cols = mismatch_cols or []
    flag_cols = flag_cols or []

    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row_idx, row in enumerate(df.itertuples(index=False), start=2):
        row_dict = dict(zip(df.columns, row))
        for col_idx, col_name in enumerate(df.columns, start=1):
            ws.cell(row=row_idx, column=col_idx, value=row_dict[col_name])

        for base in mismatch_cols:
            pred_col, truth_col = f"{base}_predicted", f"{base}_ground_truth"
            if pred_col in df.columns and truth_col in df.columns:
                pred_val = str(row_dict.get(pred_col, "")).strip()
                truth_val = str(row_dict.get(truth_col, "")).strip()
                is_match = pred_val == truth_val
                for target in (pred_col, truth_col):
                    ci = list(df.columns).index(target) + 1
                    ws.cell(row=row_idx, column=ci).fill = MATCH_FILL if is_match else MISMATCH_FILL

        for col in flag_cols:
            if col in df.columns:
                ci = list(df.columns).index(col) + 1
                if bool(row_dict.get(col)):
                    ws.cell(row=row_idx, column=ci).fill = FLAG_FILL

    for col_idx, col_name in enumerate(df.columns, start=1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].astype(str)])
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 12), 45)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        # --- Summary sheet ---
        summary_rows = [
            ["Metric", "v1 - Printed base model", "v2 - Handwritten base model (recommended)"],
            ["Character Error Rate (CER)", "6.27%", "4.73%"],
            ["Overall exact-match (whole field correct)", "74.4%", "73.2%"],
            ["Name field exact-match", "62.9%", "68.6%"],
            ["DOB field exact-match", "82.8%", "79.3%"],
            ["Exam field exact-match", "83.3%", "72.2%"],
            ["Confidence scoring available", "No", "Yes"],
            ["Flagged for human review (test set)", "n/a", "4.9%"],
            ["Flagged for human review (real unseen April data)", "n/a", "37.1%"],
        ]
        summary_df = pd.DataFrame(summary_rows[1:], columns=summary_rows[0])
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        style_sheet(writer.sheets["Summary"], summary_df)

        # --- v2 Test Set (labeled, ground truth known) ---
        # Kept as one-row-per-field (not pivoted): the original train/val/test split
        # was done per individual field crop, not per patient record, so only 2 of 72
        # test records have all 3 fields together - pivoting would mostly show blanks.
        v2_test = pd.read_csv(os.path.join(RESULTS_DIR, "v2_handwritten", "test_set_evaluation.csv"))
        v2_test = v2_test.copy()
        v2_test["Source (PDF, page, row)"] = v2_test["filename"].apply(lambda f: friendly_source(extract_record_id(f)))
        v2_test["Field"] = v2_test["column_type"].str.upper()
        v2_test["Match?"] = v2_test["exact_match"].map({True: "Yes", False: "No"})
        v2_test_display = v2_test[[
            "Source (PDF, page, row)", "Field", "ground_truth", "predicted", "confidence", "Match?"
        ]].rename(columns={"ground_truth": "Ground Truth", "predicted": "AI Predicted", "confidence": "Confidence"})
        v2_test_display.to_excel(writer, sheet_name="v2 Test Set (Known Answers)", index=False)
        ws = writer.sheets["v2 Test Set (Known Answers)"]
        style_sheet(ws, v2_test_display)
        for row_idx in range(2, ws.max_row + 1):
            match_val = ws.cell(row=row_idx, column=6).value
            fill = MATCH_FILL if match_val == "Yes" else MISMATCH_FILL
            ws.cell(row=row_idx, column=6).fill = fill

        # --- v2 Unseen April Data (real world, no ground truth) ---
        v2_unseen = pd.read_csv(os.path.join(RESULTS_DIR, "v2_handwritten", "predictions_unseen_april.csv"))
        v2_unseen_pivot = pivot(
            v2_unseen, pred_col="predicted_text",
            extra_cols=["confidence", "flagged_low_confidence_or_invalid_dob"],
        )
        v2_unseen_pivot = v2_unseen_pivot.rename(columns={
            "name_flagged_low_confidence_or_invalid_dob": "name_flagged",
            "dob_flagged_low_confidence_or_invalid_dob": "dob_flagged",
            "exam_flagged_low_confidence_or_invalid_dob": "exam_flagged",
        })
        v2_unseen_pivot.to_excel(writer, sheet_name="v2 Real Unseen Data (April)", index=False)
        style_sheet(
            writer.sheets["v2 Real Unseen Data (April)"], v2_unseen_pivot,
            flag_cols=["name_flagged", "dob_flagged", "exam_flagged"],
        )

        # --- v1 Test Set (baseline, for comparison) --- same reasoning as v2 above,
        # kept as one-row-per-field rather than pivoted.
        v1_test = pd.read_csv(os.path.join(RESULTS_DIR, "v1_printed", "test_set_evaluation.csv"))
        v1_test = v1_test.copy()
        v1_test["Source (PDF, page, row)"] = v1_test["filename"].apply(lambda f: friendly_source(extract_record_id(f)))
        v1_test["Field"] = v1_test["column_type"].str.upper()
        v1_test["Match?"] = v1_test["exact_match"].map({True: "Yes", False: "No"})
        v1_test_display = v1_test[[
            "Source (PDF, page, row)", "Field", "ground_truth", "predicted", "Match?"
        ]].rename(columns={"ground_truth": "Ground Truth", "predicted": "AI Predicted"})
        v1_test_display.to_excel(writer, sheet_name="v1 Test Set (Baseline)", index=False)
        ws = writer.sheets["v1 Test Set (Baseline)"]
        style_sheet(ws, v1_test_display)
        for row_idx in range(2, ws.max_row + 1):
            match_val = ws.cell(row=row_idx, column=5).value
            fill = MATCH_FILL if match_val == "Yes" else MISMATCH_FILL
            ws.cell(row=row_idx, column=5).fill = fill

    print(f"Done. Workbook saved to: {OUTPUT_PATH}")
    print("Sheets: Summary, v2 Test Set (Known Answers), v2 Real Unseen Data (April), v1 Test Set (Baseline)")


if __name__ == "__main__":
    main()
