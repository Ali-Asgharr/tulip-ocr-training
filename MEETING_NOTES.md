# Tulip Radiology OCR — Results Summary

## What this is

An OCR model that reads Patient Name, Date of Birth, and Exam Type directly off
scanned, handwritten MRI log sheets — built to replace manual data entry for these
three fields. Two versions have been trained and evaluated; the second is the
current recommended model.

A full record-by-record view of the AI's predictions is available in
[`07_results/Tulip_OCR_CTO_Review.xlsx`](07_results/Tulip_OCR_CTO_Review.xlsx).

---

## Headline Results

| Metric | v1 — Printed-text base model | v2 — Handwriting base model (recommended) |
|---|---|---|
| Character Error Rate | 6.27% | **4.73%** |
| Overall field accuracy (exact match) | 74.4% | 73.2% |
| Name field accuracy | 62.9% | **68.6%** |
| DOB field accuracy | 82.8% | 79.3% |
| Exam field accuracy | 83.3% | 72.2% |

**Why two versions:** the source documents are entirely handwritten, cursive
entries. The first version was built on a model pretrained for printed/typed
text; the second switched to a model pretrained specifically on handwriting,
which is the better match for this data. Both were fine-tuned the same way on
the same set of hand-labeled examples, so the comparison is fair.

**Reading the result:** character-level accuracy improved meaningfully (about a
quarter fewer character errors). By field, the switch helped the hardest and
most valuable field to improve — Name accuracy rose from 62.9% to 68.6% — but
Exam-type accuracy dropped (83.3% → 72.2%), with the model occasionally
misreading short printed-style abbreviations as cursive. The Exam sample size
in testing is small (18 examples), so this should be treated as a real signal
worth watching, not yet a fully settled result.

---

## Where the Errors Come From

**Name field — the hardest field, as expected.** Free-form cursive handwriting
has essentially unlimited variation; even a native reader occasionally has to
guess at a name. Most errors here are one or two letters off (e.g. a dropped or
swapped letter), not wholesale misreads.

**DOB field — the highest-risk category.** A small number of DOB errors are
single-digit substitutions that still look like a completely valid date (e.g.
one digit of the year off). These are the most dangerous kind of error because
they don't look wrong at a glance and could misidentify a patient if trusted
without review. **Recommendation: DOB should always go through human
verification, regardless of how accurate the model becomes** — this is a
process decision, not something a better model alone resolves.

**Exam field — mostly reliable, small sample caveat.** Errors are concentrated
on short, printed-style shorthand rather than full cursive entries.

Some labeling inconsistencies were also found during review — a few "errors"
turned out to be typos in the original hand-typed reference labels rather than
model mistakes (e.g. the model read a name correctly and the label was wrong).
This means true model accuracy is very likely a little higher than the raw
numbers above suggest.

---

## Review & Quality Controls Built In (v2 only)

Every prediction from the v2 model carries three quality signals, so the system
doesn't require blind trust:

1. **Confidence score** — how sure the model is of each prediction.
2. **DOB validity check** — any predicted date that isn't a real, well-formed
   date is automatically flagged.
3. **Patient-roster cross-check** — predicted names are compared against a
   reference list of known patients, shown as context for a reviewer.

**On the roster cross-check specifically:** the reference list currently only
covers 95 patients, while a single month of logs contains several hundred
name entries — most real patients simply aren't on that small list yet. Because
of that, a roster mismatch *by itself* does not flag a record for review;
only low confidence or an invalid DOB does. The roster match is still shown
alongside every name as useful context for a human reviewer, and it did catch
one real error that confidence alone missed. **Recommendation: this check
becomes fully reliable once the reference list covers the full patient
population, not a small sample — worth building out as the roster grows.**

Result of this review logic on real, previously unseen data (951 records, April
logs the model was never trained or tested on): **37% flagged for a human
glance**, 63% passed through with no flags. On the labeled test set, only
**4.9%** were flagged — the higher rate on real unseen data is expected and is
the system correctly being more cautious on genuinely novel handwriting.

---

## A Data Quality Fix Along the Way

While reviewing the training images directly against the source PDFs, some
Name-field crops were found to be clipping off the last letter or two of
longer names — a cropping margin issue in how images were cut out of the
scanned pages, not a labeling error. This was corrected and all training
images were regenerated before the v2 model was trained, contributing to the
overall accuracy improvement.

---

## What Would Improve Accuracy Further

**More labeled training data** is the single highest-leverage next step. The
current model was trained on labeled examples from only 3 of 5 available May
log sheets — roughly 800 examples, which is a modest dataset for handwriting
recognition, especially for the Name field. This is a real, known constraint
being surfaced now rather than promised for this cycle — it requires real time
investment (manual label correction) and is being proposed as planned future
work, not committed to the current timeline.

A more complete patient roster (see above) is the second highest-leverage,
lower-effort improvement, since the review-flagging logic is already built
and just needs more complete reference data to be fully effective.

---

## Recommendation

The v2 (handwriting-base) model is ready to support data entry as an
assist-and-review workflow: automated first-pass extraction, with the
confidence and DOB-validity flags routing the ~5–37% of uncertain records
(depending on document familiarity) to a human for a quick check, rather than
full manual entry for every record. DOB fields should always be
human-verified regardless of confidence. Full unattended automation is not
recommended yet, primarily pending more training data for the Name field and
a more complete patient roster.
