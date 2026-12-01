"""Shared definitions for the PAAUTH diabetes risk models.

Used by both the training script and the Flask app, so that the deployed
pipeline encodes inputs exactly as it was trained (Section 3.7.2).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

RANDOM_STATE = 2026

# Dipstick coding fixed in Chapter 3 (Section 3.4)
DIPSTICK_CODES = {"Neg": 0, "Normal": 0, "Trace": 1, "+": 2, "++": 3, "+++": 4, "++++": 5}
DIPSTICK_LABELS = ["Negative", "Trace", "+", "++", "+++", "++++"]  # index = code

FULL_FEATURES = ["age", "male", "fasting", "urine_glucose", "urine_ketone"]
COMPARISON_FEATURES = ["age", "male", "fasting"]
PROTEIN_FEATURES = FULL_FEATURES + ["urine_protein"]
NO_TESTTYPE_FEATURES = ["age", "male", "urine_glucose", "urine_ketone"]

FEATURE_LABELS = {
    "age": "Age",
    "male": "Sex (male)",
    "fasting": "Fasting test",
    "urine_glucose": "Urine glucose",
    "urine_ketone": "Urine ketones",
    "urine_protein": "Urine protein",
}

ALGORITHMS = ["Logistic Regression", "SVM", "Random Forest", "XGBoost"]  # simplest first


def code_dipstick(series):
    """Map register readings to the ordered 0-5 scale; anything else is missing."""
    return series.map(lambda v: DIPSTICK_CODES.get(str(v).strip(), np.nan) if pd.notna(v) else np.nan)


def prepare_paau(df):
    """Return the coded modelling table (urine group) and the outcome."""
    u = df[df["urine_done"] == 1].copy()
    X = pd.DataFrame(index=u.index)
    X["age"] = u["age"].astype(float)
    X["male"] = (u["sex"] == "M").astype(float)
    # Only FBS counts as fasting; RBS, RBS_or_2HPP and 2HPP are not fasting
    X["fasting"] = (u["test_type"] == "FBS").astype(float)
    X["urine_glucose"] = code_dipstick(u["urine_glucose"])
    X["urine_ketone"] = code_dipstick(u["urine_ketone"])
    X["urine_protein"] = code_dipstick(u["urine_protein"])
    y = u["raised"].astype(int)
    return X.reset_index(drop=True), y.reset_index(drop=True)


class BalancedXGB(ClassifierMixin, BaseEstimator):  # mixin first, as scikit-learn requires
    """XGBoost whose scale_pos_weight is computed from the data it is fitted on,
    so the class weight is always learned inside the training fold."""

    def __init__(self, learning_rate=0.1, n_estimators=100, max_depth=3,
                 reg_alpha=0.0, reg_lambda=1.0, random_state=RANDOM_STATE):
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        pos = max(int((y == 1).sum()), 1)
        neg = int((y == 0).sum())
        self.model_ = XGBClassifier(
            learning_rate=self.learning_rate, n_estimators=self.n_estimators,
            max_depth=self.max_depth, reg_alpha=self.reg_alpha, reg_lambda=self.reg_lambda,
            scale_pos_weight=neg / pos, random_state=self.random_state,
            eval_metric="logloss", n_jobs=1, verbosity=0)
        self.model_.fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_pipeline(algorithm):
    """Pipeline and small grid for one algorithm (Sections 3.4 and 3.5)."""
    imp = ("impute", SimpleImputer(strategy="median"))
    if algorithm == "Logistic Regression":
        pipe = Pipeline([imp, ("scale", StandardScaler()),
                         ("model", LogisticRegression(class_weight="balanced", solver="liblinear",
                                                      max_iter=5000, random_state=RANDOM_STATE))])
        grid = {"model__C": [0.01, 0.1, 1, 10], "model__penalty": ["l1", "l2"]}
    elif algorithm == "SVM":
        pipe = Pipeline([imp, ("scale", StandardScaler()),
                         ("model", SVC(class_weight="balanced", probability=True,
                                       random_state=RANDOM_STATE))])
        grid = [{"model__kernel": ["linear"], "model__C": [0.1, 1, 10]},
                {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10],
                 "model__gamma": ["scale", 0.1, 1]}]
    elif algorithm == "Random Forest":
        pipe = Pipeline([imp, ("model", RandomForestClassifier(class_weight="balanced",
                                                               random_state=RANDOM_STATE, n_jobs=1))])
        grid = {"model__n_estimators": [100, 300], "model__max_depth": [2, 3, 5],
                "model__min_samples_leaf": [5, 10]}
    elif algorithm == "XGBoost":
        pipe = Pipeline([imp, ("model", BalancedXGB())])
        grid = {"model__learning_rate": [0.05, 0.1], "model__n_estimators": [100, 300],
                "model__max_depth": [2, 3], "model__reg_alpha": [0, 1], "model__reg_lambda": [1, 5]}
    else:
        raise ValueError(algorithm)
    return pipe, grid


# ---------- explanation (used by the app and the Chapter 4 SHAP figure) ----------

def make_explainer(pipeline, features, background):
    """Exact SHAP values on the probability scale for any fitted pipeline.

    With five inputs the exact explainer is cheap, and because it works on the
    pipeline as a whole it explains the same object the app uses to predict.
    """
    import shap

    def f(arr):
        return pipeline.predict_proba(pd.DataFrame(arr, columns=features))[:, 1]

    masker = shap.maskers.Independent(background[features].to_numpy(dtype=float), max_samples=100)
    return shap.explainers.Exact(f, masker, feature_names=features)


def shareable_background(X, n=100, seed=RANDOM_STATE):
    """Reference sample for SHAP that holds no real patient record.

    Each column is drawn independently, with replacement, from the training values, and age is blurred by up to
    2.5 years and kept to one decimal place, so the sample keeps each input's distribution but no row matches a
    real patient. The saved model file can then be shared without sharing patient-level data. Predictions are
    unaffected, and explanations differ only slightly from those computed with the real training rows.
    """
    rng = np.random.default_rng(seed)
    out = pd.DataFrame({c: rng.choice(X[c].dropna().to_numpy(dtype=float), size=n, replace=True) for c in X.columns})
    if "age" in out:
        out["age"] = (out["age"] + rng.uniform(-2.5, 2.5, size=n)).round(1)
        out.loc[out["age"] == out["age"].round(), "age"] += 0.1  # never a whole number, so never a recorded age
    return out


def risk_band(prob, threshold, high_cut):
    if prob >= high_cut:
        return "High"
    if prob >= threshold:
        return "Moderate"
    return "Low"
