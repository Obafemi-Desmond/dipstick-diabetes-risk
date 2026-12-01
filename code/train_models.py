"""Nested cross-validation, model choice, threshold and final refit (Chapter 3, Sections 3.4-3.10).

Run from the repository root:
    python code/train_models.py

Writes only aggregate results to code/results and the deployed model to code/models.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from dipstick_model import (shareable_background, ALGORITHMS, COMPARISON_FEATURES, FEATURE_LABELS, FULL_FEATURES,
                            NO_TESTTYPE_FEATURES, PROTEIN_FEATURES, RANDOM_STATE, make_explainer,
                            make_pipeline, prepare_paau)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "code" / "results"
MODELS = ROOT / "code" / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

N_SPLITS, N_REPEATS = 5, 10
TIMES = {}
METRICS = ["accuracy", "precision", "recall", "f1", "auc"]


def fold_metrics(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc": roc_auc_score(y_true, prob),
    }


def run_fold(algorithm, X, y, train_idx, test_idx, fold_no):
    pipe, grid = make_pipeline(algorithm)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + fold_no)
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True, error_score="raise")
    gs.fit(X.iloc[train_idx], y.iloc[train_idx])
    prob = gs.predict_proba(X.iloc[test_idx])[:, 1]
    params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    return fold_no, test_idx, prob, params


def nested_cv(algorithm, X, y):
    outer = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    splits = list(outer.split(X, y))
    results = Parallel(n_jobs=-1)(
        delayed(run_fold)(algorithm, X, y, tr, te, i) for i, (tr, te) in enumerate(splits))
    oof = np.full((N_REPEATS, len(y)), np.nan)
    folds, params = [], []
    for fold_no, te, prob, p in sorted(results, key=lambda r: r[0]):
        oof[fold_no // N_SPLITS, te] = prob
        m = fold_metrics(y.iloc[te].to_numpy(), prob)
        m["fold"] = fold_no
        folds.append(m)
        params.append(p)
    return pd.DataFrame(folds), oof, params, splits


def summarise(folds):
    row = {}
    for m in METRICS:
        v = folds[m].to_numpy()
        row[m] = (v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5))
    return row


def choose_model(summary):
    """Highest mean AUC unless a simpler model is within 0.02 (Section 3.9)."""
    best = max(summary, key=lambda a: summary[a]["auc"][0])
    best_auc = summary[best]["auc"][0]
    for a in ALGORITHMS:  # simplest first
        if a in summary and summary[a]["auc"][0] >= best_auc - 0.02:
            return a, best
    return best, best


def recall_threshold(y_rep, p_rep, min_recall=0.80):
    """Highest threshold whose pooled out-of-fold recall stays at or above min_recall."""
    pos = np.sort(p_rep[y_rep == 1])[::-1]
    k = int(np.ceil(min_recall * len(pos)))  # need at least k positives at or above t
    return float(pos[k - 1])


def specificity_cut(y_rep, p_rep, min_spec=0.95):
    neg = np.sort(p_rep[y_rep == 0])
    k = int(np.ceil(min_spec * len(neg)))  # at least k negatives strictly below t
    return float(np.nextafter(neg[k - 1], 1))


def run_set(name, X, y, algorithms=ALGORITHMS):
    out = {}
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    for a in algorithms:
        t0 = time.time()
        f = cache / f"{name}__{a.replace(' ', '_')}.joblib"
        if f.exists():  # finished earlier with the same code and seed
            folds, oof, params, splits, secs = joblib.load(f)
        else:
            folds, oof, params, splits = nested_cv(a, X, y)
            secs = time.time() - t0
            joblib.dump((folds, oof, params, splits, secs), f)
        TIMES[(name, a)] = secs
        out[a] = {"folds": folds, "oof": oof, "params": params}
        s = summarise(folds)
        print(f"  [{name}] {a:20s} AUC {s['auc'][0]:.3f} ({s['auc'][1]:.3f}-{s['auc'][2]:.3f})"
              f"  {secs:.0f}s", flush=True)
    return out, splits


def table(res, set_name):
    rows = []
    for a, r in res.items():
        s = summarise(r["folds"])
        row = {"set": set_name, "algorithm": a}
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_lo"], row[f"{m}_hi"] = s[m]
        rows.append(row)
    return rows


def main():
    df = pd.read_csv(ROOT / "data" / "PAAU_study_data.csv")
    Xall, y = prepare_paau(df)
    print(f"Modelling dataset {len(y)} patients, {int(y.sum())} raised", flush=True)
    missing = {c: int(Xall[c].isna().sum()) for c in Xall.columns}
    print("Missing inputs", missing, flush=True)

    sets = {
        "full": FULL_FEATURES,
        "comparison": COMPARISON_FEATURES,
        "protein": PROTEIN_FEATURES,
        "no_testtype": NO_TESTTYPE_FEATURES,
    }
    all_res, rows = {}, []
    for name, feats in sets.items():
        print(f"Feature set {name}: {feats}", flush=True)
        res, splits = run_set(name, Xall[feats], y)
        all_res[name] = res
        rows += table(res, name)
    pd.DataFrame(rows).to_csv(OUT / "cv_summary.csv", index=False)

    # Paired AUC differences (same outer splits for every set)
    diffs = []
    for other in ["comparison", "protein", "no_testtype"]:
        for a in ALGORITHMS:
            d = all_res["full"][a]["folds"]["auc"].to_numpy() - all_res[other][a]["folds"]["auc"].to_numpy()
            diffs.append({"versus": other, "algorithm": a, "diff_mean": d.mean(),
                          "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5),
                          "folds_full_better": int((d > 0).sum())})
    pd.DataFrame(diffs).to_csv(OUT / "auc_differences.csv", index=False)

    # Model choice on the full set
    summary_full = {a: summarise(all_res["full"][a]["folds"]) for a in ALGORITHMS}
    chosen, top = choose_model(summary_full)
    print(f"Highest mean AUC: {top}; chosen by the 0.02 rule: {chosen}", flush=True)

    # Threshold from pooled out-of-fold predictions of the chosen algorithm
    oof = all_res["full"][chosen]["oof"]
    y_rep = np.tile(y.to_numpy(), N_REPEATS)
    p_rep = oof.ravel()
    thr = recall_threshold(y_rep, p_rep)
    high = max(specificity_cut(y_rep, p_rep), thr)
    # Metrics at the chosen threshold, per outer fold and pooled per repeat
    tf = []
    for i, (tr, te) in enumerate(splits):
        prob = oof[i // N_SPLITS, te]
        m = fold_metrics(y.iloc[te].to_numpy(), prob, thr)
        tf.append(m)
    thr_summary = summarise(pd.DataFrame(tf))
    pred = (oof >= thr).astype(int)
    yy = y.to_numpy()[None, :]
    cm = {"tp": float(((pred == 1) & (yy == 1)).sum() / N_REPEATS),
          "fn": float(((pred == 0) & (yy == 1)).sum() / N_REPEATS),
          "fp": float(((pred == 1) & (yy == 0)).sum() / N_REPEATS),
          "tn": float(((pred == 0) & (yy == 0)).sum() / N_REPEATS)}
    spec = cm["tn"] / (cm["tn"] + cm["fp"])
    print(f"Threshold {thr:.3f}, high cut {high:.3f}, pooled CM per repeat {cm}", flush=True)

    # ROC curves (pooled out-of-fold) for the figure
    roc = {}
    for name in ["full", "comparison"]:
        roc[name] = {}
        for a in ALGORITHMS:
            fpr, tpr, _ = roc_curve(y_rep, all_res[name][a]["oof"].ravel())
            roc[name][a] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                            "pooled_auc": roc_auc_score(y_rep, all_res[name][a]["oof"].ravel())}

    # Most frequent hyperparameters per algorithm (full set)
    hp = {}
    for a in ALGORITHMS:
        ps = pd.Series([json.dumps(p, sort_keys=True) for p in all_res["full"][a]["params"]])
        hp[a] = ps.value_counts().head(3).to_dict()

    # Final refit on all 203 with the same inner procedure
    pipe, grid = make_pipeline(chosen)
    gs = GridSearchCV(pipe, grid, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1)
    gs.fit(Xall[FULL_FEATURES], y)
    final = gs.best_estimator_
    final_params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    print("Final hyperparameters", final_params, flush=True)
    background = Xall[FULL_FEATURES].fillna(Xall[FULL_FEATURES].median())

    # Coefficients if the chosen model is linear
    coefs = None
    est = final.named_steps["model"]
    if hasattr(est, "coef_"):
        scaler = final.named_steps.get("scale")
        coefs = {"intercept": float(est.intercept_[0]),
                 "coef_scaled": dict(zip(FULL_FEATURES, map(float, est.coef_[0]))),
                 "scale_sd": dict(zip(FULL_FEATURES, map(float, scaler.scale_))) if scaler is not None else None,
                 "scale_mean": dict(zip(FULL_FEATURES, map(float, scaler.mean_))) if scaler is not None else None}
        print("Coefficients", coefs, flush=True)

    bundle = {
        "pipeline": final,
        "features": FULL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "algorithm": chosen,
        "cv_auc": float(summary_full[chosen]["auc"][0]),
        "threshold": thr,
        "high_cut": high,
        "background": shareable_background(background),  # no real patient rows in the saved file
        "hyperparameters": final_params,
        "trained_on": f"PAAUTH urine group, n={len(y)}, events={int(y.sum())}",
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    joblib.dump(bundle, MODELS / "model_v1.joblib")

    # SHAP values of the final model on all 203 (aggregate summary only)
    expl = make_explainer(final, FULL_FEATURES, background)
    sv = expl(Xall[FULL_FEATURES].to_numpy(dtype=float))
    np.save(OUT / "shap_values.npy", sv.values)
    np.save(OUT / "shap_data.npy", Xall[FULL_FEATURES].to_numpy(dtype=float))
    mean_abs = dict(zip(FULL_FEATURES, np.abs(sv.values).mean(axis=0).round(4).tolist()))
    print("Mean |SHAP|", mean_abs, flush=True)

    # Final-model predictions saved for the app consistency test (probabilities only)
    pd.DataFrame({"row": range(len(y)),
                  "prob": final.predict_proba(Xall[FULL_FEATURES])[:, 1]}).to_csv(
        OUT / "final_model_predictions.csv", index=False)
    Xall[FULL_FEATURES].to_csv(OUT / "consistency_inputs.csv", index=False)  # coded inputs, no IDs

    # ---------- PIDD benchmark ----------
    cols = ["pregnancies", "glucose", "blood_pressure", "skin", "insulin", "bmi", "pedigree", "age", "outcome"]
    pidd = pd.read_csv(ROOT / "benchmark" / "pima-indians-diabetes.csv", header=None, names=cols)
    for c in ["glucose", "blood_pressure", "skin", "insulin", "bmi"]:
        pidd.loc[pidd[c] == 0, c] = np.nan
    Xp, yp = pidd[cols[:-1]], pidd["outcome"]
    print(f"PIDD {len(yp)} records, {int(yp.sum())} diabetic", flush=True)
    pres, _ = run_set("pidd", Xp, yp)
    pd.DataFrame(table(pres, "pidd")).to_csv(OUT / "pidd_summary.csv", index=False)

    meta = {
        "n": int(len(y)), "events": int(y.sum()), "missing": missing,
        "chosen": chosen, "top_auc": top, "threshold": thr, "high_cut": high,
        "threshold_metrics": {m: list(v) for m, v in thr_summary.items()},
        "confusion_per_repeat": cm, "specificity_at_threshold": spec,
        "final_hyperparameters": final_params, "common_hyperparameters": hp,
        "coefficients": coefs, "mean_abs_shap": mean_abs, "roc": roc,
        "train_minutes": round(sum(TIMES.values()) / 60),
        "seconds_per_model": {f"{k[0]}|{k[1]}": v for k, v in TIMES.items()},
        "pidd_n": int(len(yp)), "pidd_events": int(yp.sum()),
    }
    with open(OUT / "results.json", "w") as f:
        json.dump(meta, f, indent=1, default=float)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
