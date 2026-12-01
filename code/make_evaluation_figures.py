"""Performance evaluation figures of the selected model (dissertation Figures 4.10 and 4.11).

Run from the repository root:
    python code/make_evaluation_figures.py

Uses the cached out-of-fold scores and the saved model only (nothing is retrained). Writes SVG and PNG files to
Figures and the numbers quoted in Section 4.4.6 to code/results/evaluation.json.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from dipstick_model import prepare_paau  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})

df = pd.read_csv(ROOT / "data" / "PAAU_study_data.csv")
X, yser = prepare_paau(df)
y = yser.to_numpy()
_, oof, _, _, _ = joblib.load(ROOT / "code" / "results" / "cache" / "full__Logistic_Regression.joblib")
bundle = joblib.load(ROOT / "code" / "models" / "model_v1.joblib")
T = float(bundle["threshold"])
R = oof.shape[0]


def counts(yy, pp, t):
    pred = pp >= t
    return {"tp": int((pred & (yy == 1)).sum()), "fn": int((~pred & (yy == 1)).sum()),
            "fp": int((pred & (yy == 0)).sum()), "tn": int((~pred & (yy == 0)).sum())}


def metrics(c):
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return {"accuracy": (tp + tn) / (tp + fn + fp + tn), "precision": prec, "recall": rec,
            "specificity": tn / (tn + fp), "f1": 2 * prec * rec / (prec + rec), "npv": tn / (tn + fn)}


y_rep = np.tile(y, R)
cv_c = counts(y_rep, oof.ravel(), T)
cv_m = metrics(cv_c)
cv_m["auc_fold_mean"] = float(bundle["cv_auc"])
cv_m["auc_pooled"] = float(roc_auc_score(y_rep, oof.ravel()))
p_train = bundle["pipeline"].predict_proba(X[bundle["features"]])[:, 1]
tr_c = counts(y, p_train, T)
tr_m = metrics(tr_c)
tr_m["auc"] = float(roc_auc_score(y, p_train))
out = {"threshold": T, "cv_counts_per_repeat": {k: v / R for k, v in cv_c.items()}, "cv_metrics": cv_m,
       "training_counts": tr_c, "training_metrics": tr_m}
(ROOT / "code" / "results" / "evaluation.json").write_text(json.dumps(out, indent=1))

# Figure 4.10, confusion matrix (average per repeat of the outer cross-validation)
m = np.array([[cv_c["tp"], cv_c["fn"]], [cv_c["fp"], cv_c["tn"]]]) / R
rows = m.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.2, 4.2))
shade = np.array([[0.75, 0.25], [0.25, 0.75]])
ax.imshow(shade, cmap="Blues", vmin=0, vmax=1)
names = [["True positives", "False negatives"], ["False positives", "True negatives"]]
for i in range(2):
    for j in range(2):
        col = "white" if shade[i, j] > 0.5 else "black"
        ax.text(j, i - 0.12, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=20, fontweight="bold", color=col)
        ax.text(j, i + 0.13, names[i][j], ha="center", va="center", fontsize=10, color=col)
        ax.text(j, i + 0.30, f"({100 * m[i, j] / rows[i, 0]:.1f}% of row)", ha="center", va="center", fontsize=9, color=col)
ax.set_xticks([0, 1], ["Predicted diabetes\n(score ≥ 52)", "Predicted no diabetes\n(score < 52)"])
ax.set_yticks([0, 1], ["Actual diabetes\n(n = 39)", "Actual no diabetes\n(n = 164)"])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "Figure 4.10 Confusion matrix of the selected model.png", dpi=300)
fig.savefig(FIG / "Figure 4.10 Confusion matrix of the selected model.svg")
plt.close(fig)

# Figure 4.11, ROC curve on training data and under cross-validation, with the operating point
fig, ax = plt.subplots(figsize=(5.2, 4.6))
fpr, tpr, _ = roc_curve(y_rep, oof.ravel())
ax.plot(fpr, tpr, color="#1F6F78", lw=2, label=f"Cross-validated (pooled AUC = {cv_m['auc_pooled']:.2f})")
fpr2, tpr2, _ = roc_curve(y, p_train)
ax.plot(fpr2, tpr2, color="#C4621D", lw=1.5, ls="--", label=f"Training data (AUC = {tr_m['auc']:.2f})")
ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":", label="No discrimination (AUC = 0.50)")
ax.plot(1 - cv_m["specificity"], cv_m["recall"], "o", color="#14273A", ms=7,
        label=f"Operating point (threshold {T:.3f})")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
ax.set_xlabel("False positive rate (1 − specificity)")
ax.set_ylabel("True positive rate (recall)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "Figure 4.11 ROC curve of the selected model.png", dpi=300)
fig.savefig(FIG / "Figure 4.11 ROC curve of the selected model.svg")
plt.close(fig)
print(json.dumps(out, indent=1))
