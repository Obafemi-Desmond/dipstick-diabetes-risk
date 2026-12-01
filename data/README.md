# Study data (not included)

The study data are routine records from the central laboratory register of a Nigerian teaching hospital
(13 April to 11 November 2026). They are not public. The de-identified dataset is available from the corresponding
author on reasonable request, subject to approval by the hospital's Research and Ethics Committee.

To rerun the analyses, place the file here as `data/PAAU_study_data.csv`. Files in this folder other than this
README are excluded from git.

## How the file was built

* The handwritten register pages were photographed and transcribed, and every entry was checked against the
  register. Unreadable entries were recorded as missing.
* From 1,148 glucose entries, the following were excluded in this order:
  * 45 with no usable result;
  * 107 for patients under 18 or with no recorded age;
  * 25 for pregnant patients (an antenatal or maternity ward, or a positive pregnancy test);
  * 24 with no recorded sex;
  * 149 repeat tests. Only the earliest test of each patient was kept, with the same patient identified by name,
    allowing for spelling variants, and an age within six years.
* That left 798 adults, of whom 203 had a urine dipstick recorded with their glucose test. These 203 form the
  modelling dataset.
* Names and laboratory numbers were used only to link records, and were then replaced by study identifiers.

## Columns of `PAAU_study_data.csv` (one row per patient)

| Column | Description | Values |
| --- | --- | --- |
| `study_id` | Study identifier | `PAAU-` followed by three digits |
| `age` | Age in years | whole number, 18 or over |
| `sex` | Sex as recorded in the register | `F`, `M` |
| `test_type` | Glucose test performed | `FBS` (fasting), `RBS` (random), `2HPP` (two hours after a meal), `RBS_or_2HPP` |
| `glucose_mmol_l` | Glucose result in mmol/L | number (never used as a model input) |
| `raised` | Outcome, laboratory-indicated diabetes | `1` if FBS ≥ 7.0, or RBS or 2HPP ≥ 11.1 mmol/L, otherwise `0` |
| `test_month` | Month of the test | `YYYY-MM` |
| `tests_in_register` | Number of glucose tests found for the patient | whole number |
| `urine_done` | Urine dipstick recorded with the glucose test | `1` or `0` |
| `urine_glucose`, `urine_ketone`, `urine_protein`, `urine_blood`, `urine_leukocyte` | Dipstick readings | `Neg`, `Trace`, `+`, `++`, `+++`, `++++` |
| `urine_nitrite` | Dipstick nitrite | `Neg`, `Trace`, `Pos`, `Positive` |
| `urine_ph`, `urine_sg` | Dipstick pH and specific gravity | number |
| `urine_flagged` | A urine reading was queried during checking | `1` or `0` |

The model uses `age`, `sex`, `test_type`, `urine_glucose` and `urine_ketone`. They are coded by `prepare_paau()` in
`code/dipstick_model.py`:
* only `FBS` counts as fasting;
* dipstick readings run from 0 (negative) to 5 (four plus).
