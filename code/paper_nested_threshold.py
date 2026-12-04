"""Two extra analyses requested in review (December 2026).

Run from the repository root, after train_models.py (it reuses the cached outer splits):
    python code/paper_nested_threshold.py

1. Threshold-dependent performance with the threshold chosen INSIDE each outer training set.
   For each of the 50 outer folds, the logistic regression pipeline is tuned exactly as in train_models.py,
   inner out-of-fold predictions on the outer-training set are used to pick the highest threshold that keeps
   recall at 0.80 or above, and that threshold is applied once to the untouched outer test fold.
2. Comparison of the 203 patients with a dipstick and the 595 eligible adults without one.

Writes aggregate results only to code/results/paper (nested_threshold.json, selection_comparison.csv,
selection_tests.json).
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from dipstick_model import FULL_FEATURES, RANDOM_STATE, make_pipeline, prepare_paau  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "code" / "results" / "paper"
CACHE = ROOT / "code" / "results" / "cache"
N_SPLITS, N_REPEATS = 5, 10


def recall_threshold(y, p, min_recall=0.80):
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(min_recall * len(pos)))
    return float(pos[k - 1])


def counts(y, pred):
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()), "tn": int(((pred == 0) & (y == 0)).sum())}


def metrics(c):
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    sens = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    return {"sensitivity": sens, "specificity": tn / (tn + fp), "ppv": ppv,
            "npv": tn / (tn + fn) if tn + fn else np.nan, "accuracy": (tp + tn) / (tp + fn + fp + tn),
            "f1": 2 * ppv * sens / (ppv + sens) if (ppv + sens) and not np.isnan(ppv) else 0.0}


def main():
    df = pd.read_csv(ROOT / "data" / "PAAU_study_data.csv") if (ROOT / "data" / "PAAU_study_data.csv").exists() \
        else pd.read_csv(ROOT / "PAAU_study_data.csv")
    Xall, y = prepare_paau(df)
    X = Xall[FULL_FEATURES]
    _, oof_cached, _, splits, _ = joblib.load(CACHE / "full__Logistic_Regression.joblib")

    fold_rows, thresholds, rep_counts = [], [], [dict(tp=0, fn=0, fp=0, tn=0) for _ in range(N_REPEATS)]
    max_diff = 0.0
    for i, (tr, te) in enumerate(splits):
        pipe, grid = make_pipeline("Logistic Regression")
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + i)
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        gs.fit(X.iloc[tr], y.iloc[tr])
        prob_te = gs.predict_proba(X.iloc[te])[:, 1]
        max_diff = max(max_diff, float(np.abs(prob_te - oof_cached[i // N_SPLITS, te]).max()))
        # threshold from inner out-of-fold predictions on the outer-training set only
        p_inner = cross_val_predict(clone(gs.best_estimator_), X.iloc[tr], y.iloc[tr], cv=inner,
                                    method="predict_proba")[:, 1]
        t = recall_threshold(y.iloc[tr].to_numpy(), p_inner)
        thresholds.append(t)
        yt = y.iloc[te].to_numpy()
        c = counts(yt, (prob_te >= t).astype(int))
        for k in c:
            rep_counts[i // N_SPLITS][k] += c[k]
        m = metrics(c)
        m["auc"] = roc_auc_score(yt, prob_te)
        fold_rows.append(m)

    folds = pd.DataFrame(fold_rows)
    summ = {k: [float(folds[k].mean()), float(np.nanpercentile(folds[k], 2.5)), float(np.nanpercentile(folds[k], 97.5))]
            for k in folds.columns}
    cm = {k: float(np.mean([r[k] for r in rep_counts])) for k in ("tp", "fn", "fp", "tn")}
    pooled = metrics(cm)
    res = {
        "check_max_abs_diff_vs_cached_predictions": max_diff,
        "threshold_median": float(np.median(thresholds)), "threshold_min": float(np.min(thresholds)),
        "threshold_max": float(np.max(thresholds)),
        "fold_metrics_mean_and_range": summ,
        "confusion_per_repeat": cm,
        "pooled_per_repeat_metrics": {k: float(v) for k, v in pooled.items()},
    }
    (OUT / "nested_threshold.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    # ---------- selection into the dipstick group ----------
    df = df.copy()
    df["fasting"] = (df["test_type"] == "FBS").astype(int)
    df["male"] = (df["sex"] == "M").astype(int)
    rows = []
    for lab, g in (("Dipstick recorded", df[df["urine_done"] == 1]), ("No dipstick", df[df["urine_done"] == 0]),
                   ("All eligible", df)):
        q = g["age"].quantile([0.25, 0.5, 0.75])
        rows.append({"group": lab, "n": len(g), "age_median": q[0.5], "age_q1": q[0.25], "age_q3": q[0.75],
                     "male_pct": 100 * g["male"].mean(), "fasting_pct": 100 * g["fasting"].mean(),
                     "outcome_n": int(g["raised"].sum()), "outcome_pct": 100 * g["raised"].mean(),
                     "glucose_median": g["glucose_mmol_l"].median()})
    sel = pd.DataFrame(rows)
    # simple tests (descriptive)
    from scipy import stats
    a, b = df[df["urine_done"] == 1], df[df["urine_done"] == 0]
    tests = {
        "age_mannwhitney_p": float(stats.mannwhitneyu(a["age"], b["age"]).pvalue),
        "male_chi2_p": float(stats.chi2_contingency(pd.crosstab(df["urine_done"], df["male"]))[1]),
        "fasting_chi2_p": float(stats.chi2_contingency(pd.crosstab(df["urine_done"], df["fasting"]))[1]),
        "outcome_chi2_p": float(stats.chi2_contingency(pd.crosstab(df["urine_done"], df["raised"]))[1]),
        "glucose_mannwhitney_p": float(stats.mannwhitneyu(a["glucose_mmol_l"].dropna(), b["glucose_mmol_l"].dropna()).pvalue),
    }
    sel.to_csv(OUT / "selection_comparison.csv", index=False)
    (OUT / "selection_tests.json").write_text(json.dumps(tests, indent=1))
    print(sel.round(2).to_string(index=False))
    print(json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()
