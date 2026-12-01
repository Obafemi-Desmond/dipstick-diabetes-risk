"""Chapter 4 result figures, saved as SVG (for CorelDRAW) and PNG (for Word).

Run from the repository root after train_models.py:
    python code/make_figures.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "code" / "results"
FIG = ROOT / "figures"

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
    "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
})
ALGS = ["Logistic Regression", "SVM", "Random Forest", "XGBoost"]
COL = {"Logistic Regression": "#2a78d6", "SVM": "#eb6834", "Random Forest": "#1baf7a", "XGBoost": "#eda100"}
INK2 = "#52514e"


def save(fig, name):
    svg = FIG / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    text = svg.read_text(encoding="utf-8")
    # CorelDRAW draws rx="0" rectangles as slanted shapes; drop any zero radius
    text = re.sub(r'\s(rx|ry)="0(\.0+)?"', "", text)
    svg.write_text(text, encoding="utf-8")


def roc_figure(meta):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True)
    titles = {"full": "A. With urine dipstick inputs", "comparison": "B. Without urine dipstick inputs"}
    for ax, key in zip(axes, ["full", "comparison"]):
        ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=1, color="#a3a29c")
        for a in ALGS:
            r = meta["roc"][key][a]
            ax.plot(r["fpr"], r["tpr"], lw=2, color=COL[a], label=f"{a} ({r['pooled_auc']:.2f})")
        ax.set_title(titles[key], fontsize=11, loc="left")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=8.5, frameon=False, title="Pooled AUC-ROC", title_fontsize=8.5)
    axes[0].set_ylabel("True positive rate (recall)")
    fig.tight_layout()
    save(fig, "Figure 4.7 ROC curves")


def auc_figure(cv):
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    sets = [("full", "With dipstick", "#2a78d6", "o"), ("comparison", "Without dipstick", "#eb6834", "s")]
    for k, (key, label, col, mk) in enumerate(sets):
        d = cv[cv.set == key].set_index("algorithm").loc[ALGS]
        ypos = np.arange(len(ALGS))[::-1] + (0.15 if k == 0 else -0.15)
        ax.errorbar(d.auc_mean, ypos, xerr=[d.auc_mean - d.auc_lo, d.auc_hi - d.auc_mean], fmt=mk,
                    color=col, ms=7, lw=1.6, capsize=3, label=label)
        for x, y in zip(d.auc_mean, ypos):
            ax.annotate(f"{x:.2f}", (x, y), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=8.5, color="#0b0b0b")
    ax.axvline(0.5, ls=(0, (4, 3)), lw=1, color="#a3a29c")
    ax.set_yticks(np.arange(len(ALGS))[::-1])
    ax.set_yticklabels(ALGS)
    ax.set_xlabel("AUC-ROC (mean and 95% interval over 50 outer folds)")
    ax.set_xlim(0.1, 1.0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9.5, frameon=False)
    fig.tight_layout()
    save(fig, "Figure 4.8 AUC with and without dipstick")


def shap_figure(meta):
    sv = np.load(RES / "shap_values.npy") * 100
    xs = np.load(RES / "shap_data.npy")
    feats = ["age", "male", "fasting", "urine_glucose", "urine_ketone"]
    labels = {"age": "Age", "male": "Sex (male)", "fasting": "Fasting test",
              "urine_glucose": "Urine glucose", "urine_ketone": "Urine ketones"}
    order = np.argsort(np.abs(sv).mean(axis=0))  # least important at the bottom
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.35})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cfe0f5", "#0d3a75"])
    rng = np.random.default_rng(0)
    for row, j in enumerate(order):
        v = xs[:, j].copy()
        lo, hi = np.nanmin(v), np.nanmax(v)
        c = (np.nan_to_num(v, nan=np.nanmedian(v)) - lo) / (hi - lo if hi > lo else 1)
        ax.scatter(sv[:, j], row + rng.uniform(-0.28, 0.28, len(v)), c=cmap(c), s=14,
                   edgecolors="white", linewidths=0.4, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[feats[j]] for j in order])
    ax.set_xlabel("SHAP value (points of risk score)")
    ax.set_title("A. Effect on each patient's score", fontsize=11, loc="left")
    ax.grid(axis="y", visible=False)
    sm = matplotlib.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, ticks=[0, 1], fraction=0.04, pad=0.02)
    cb.ax.set_yticklabels(["Low value", "High value"], fontsize=8.5)
    cb.outline.set_visible(False)
    m = np.abs(sv).mean(axis=0)[order]
    axb.barh(range(len(order)), m, color="#2a78d6", height=0.55, zorder=3)
    for i, val in enumerate(m):
        axb.annotate(f"{val:.1f}", (val, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.5)
    axb.set_yticks(range(len(order)))
    axb.set_yticklabels([])
    axb.set_xlabel("Mean |SHAP| (points)")
    axb.set_title("B. Overall importance", fontsize=11, loc="left")
    axb.set_xlim(0, m.max() * 1.3)
    axb.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "Figure 4.9 SHAP explanation of the final model")


if __name__ == "__main__":
    meta = json.loads((RES / "results.json").read_text())
    cv = pd.read_csv(RES / "cv_summary.csv")
    roc_figure(meta)
    auc_figure(cv)
    shap_figure(meta)
    print("figures written")
