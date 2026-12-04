# Dipstick-based diabetes risk model from routine laboratory records

Code for the study *Development and internal validation of a urine dipstick-based machine learning model for early
diabetes risk prediction from routine laboratory records in Nigeria*.

The model ranks the risk of laboratory-indicated diabetes (fasting glucose ≥ 7.0 mmol/L or random glucose
≥ 11.1 mmol/L) from five inputs that are recorded routinely in a hospital laboratory register: age, sex, type of
glucose test (fasting or not), and urine glucose and urine ketones on the dipstick scale. Four algorithms
(logistic regression, support vector machine, random forest and XGBoost) were compared under nested
cross-validation, and the selected logistic regression model is served by a small Flask web application. The
application shows a risk score, a risk band and a SHAP explanation for each prediction.

> **Research prototype, not a medical device.** The model was developed and validated internally on 203 patients
> from one hospital. A blood glucose test must confirm every result, and the model needs external validation
> before it is used to guide care.

## What is in this repository

| Path | Contents |
| --- | --- |
| `code/dipstick_model.py` | Input coding, pipelines, search grids, SHAP explainer and risk bands, shared by training and the app |
| `code/train_models.py` | Nested cross-validation, model selection, decision threshold, final model and PIDD benchmark |
| `code/paper_analyses.py` | Strip-alone comparison, calibration and recalibration, decision curve, sample size, paired tests |
| `code/paper_subgroups.py` | Performance by sex and age group |
| `code/paper_nested_threshold.py` | Threshold-dependent performance with the threshold chosen inside each outer training set, and a comparison of patients with and without a dipstick |
| `code/make_figures.py`, `code/make_evaluation_figures.py` | Result figures (ROC curves, SHAP summary, confusion matrix) |
| `code/test_app.py` | Functional, consistency and response time tests of the web application |
| `code/app/` | Flask web application, templates and stylesheet |
| `code/models/model_v1.joblib` | The deployed logistic regression model |
| `code/results/` | Aggregate results only (summary tables, coefficients, curves and test outcomes) |
| `data/README.md` | Description of the study data file, which is **not** included |
| `benchmark/README.md` | How to obtain the Pima Indians Diabetes Dataset used as a benchmark |

### What is not included, and why

The study data come from patient records at a Nigerian teaching hospital and are not public. The de-identified
dataset is available from the corresponding author on reasonable request, subject to approval by the hospital's
Research and Ethics Committee. For the same reason the repository holds no patient-level outputs (no
out-of-fold predictions, per-patient SHAP values or cached cross-validation results). Those files are written by
the scripts when they are run with the data, and `.gitignore` keeps them out of version control.

The SHAP reference sample stored inside `model_v1.joblib` is synthetic. Each input is drawn independently from the
training values and ages are blurred, so no row matches a real patient. Predictions are identical to those of the
model reported in the paper, and explanations differ by about 0.4 points on the 100-point score on average (at
most about 1.3 points).

## Running the web application (no data needed)

Python 3.13 was used. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python code/app/app.py
```

Then open <http://127.0.0.1:5000>. On first start the application creates `code/app/instance/` with its database
and writes a random administrator password to `code/app/instance/admin_credentials.txt`. The administrator area
is at <http://127.0.0.1:5000/admin>. It shows usage statistics and lets an administrator upload, activate and
restore model versions without restarting the server. Set the `PORT` environment variable to use another port.

Only upload model files you created yourself with `train_models.py`, because loading a `.joblib` file runs code
stored inside it.

## Reproducing the analyses (data needed)

Place the study data at `data/PAAU_study_data.csv` (see `data/README.md`) and the benchmark at
`benchmark/pima-indians-diabetes.csv` (see `benchmark/README.md`), then run from the repository root:

```bash
python code/train_models.py            # about 90 minutes; fitted folds are cached in code/results/cache
python code/paper_analyses.py          # uses the cache only, nothing is retrained
python code/paper_subgroups.py
python code/paper_nested_threshold.py  # refits the 50 outer-fold logistic regression models (a few minutes)
python code/make_figures.py            # figures are written to figures/
python code/make_evaluation_figures.py
python code/test_app.py                # starts the app on port 5051 against a separate test instance
```

The random seed is fixed (`RANDOM_STATE = 2026` in `code/dipstick_model.py`), and the package versions used are
pinned in `requirements.txt`.

## Method in brief

* **Outcome:** a single laboratory glucose reading in the diabetic range, not a confirmed diagnosis.
* **Validation:** nested cross-validation. The outer loop was five stratified folds repeated ten times (50 outer
  folds), and an inner five-fold grid search tuned hyperparameters on AUC-ROC. Imputation, scaling and class
  weights were all fitted inside the training folds.
* **Model choice:** a rule fixed in advance chose the highest mean AUC-ROC unless a simpler algorithm lay within
  0.02. The threshold is the highest value that keeps out-of-fold recall at 0.80 or above. For evaluation it is
  chosen inside each outer training set and applied once to the outer test fold. The deployed model uses 0.519,
  set the same way on all patients.
* **Main results:**
  * The mean AUC-ROC was 0.94 for logistic regression with the dipstick inputs, against 0.54 to 0.66 without them.
  * With the threshold nested in cross-validation, the model had a sensitivity of 0.81, specificity of 0.89,
    accuracy of 0.87 and negative predictive value of 0.95.
  * See `code/results/` for the full tables.

## Citation

If you use this code, please cite the paper (details will be added on publication).

## Licence

Released under the MIT Licence. See `LICENSE`.
