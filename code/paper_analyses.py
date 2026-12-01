"""Extra analyses for the international paper (run after train_models.py).

Run from the repository root:
    python code/paper_analyses.py

Uses only the cached out-of-fold predictions and splits in code/results/cache, so nothing is retrained.
Writes aggregate results only to code/results/paper and figures to figures/Paper.

1. Urine glucose strip alone as a baseline
2. Calibration (intercept, slope, Brier score), with cross-validated logistic recalibration
3. Decision curve analysis (net benefit)
4. Sample size per Riley et al. (2020)
5. Paired comparison of the algorithms (Nadeau-Bengio corrected t-test and DeLong test)
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from dipstick_model import ALGORITHMS, prepare_paau

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "code" / "results" / "cache"
OUT = ROOT / "code" / "results" / "paper"
FIG = ROOT / "figures" / "Paper"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
N_SPLITS, N_REPEATS = 5, 10
CHOSEN = "Logistic Regression"
THR = 0.519  # deployed threshold (Section 4.4.4)
EPS = 1e-6


def load(name, algo):
    folds, oof, params, splits, secs = joblib.load(CACHE / f"{name}__{algo.replace(' ', '_')}.joblib")
    return folds, oof, splits


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def cal_stats(y, p):
    """Calibration-in-the-large (intercept with slope fixed at 1), slope, Brier, O/E."""
    lp = logit(p)
    slope_fit = LogisticRegression(C=1e9, solver="lbfgs").fit(lp.reshape(-1, 1), y)
    slope = float(slope_fit.coef_[0, 0])
    # intercept with offset lp: solve by Newton iterations
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        a += (y - mu).sum() / (mu * (1 - mu)).sum()
    return {"intercept": float(a), "slope": slope, "brier": float(np.mean((p - y) ** 2)),
            "mean_pred": float(p.mean()), "observed": float(y.mean()), "o_e": float(y.mean() / p.mean())}


def cv_recalibrate(oof, splits, y):
    """Logistic recalibration of each test fold, fitted on the other folds of the same repeat."""
    rec = np.full_like(oof, np.nan)
    for i, (tr, te) in enumerate(splits):
        r = i // N_SPLITS
        lr = LogisticRegression(C=1e9).fit(logit(oof[r, tr]).reshape(-1, 1), y[tr])
        rec[r, te] = lr.predict_proba(logit(oof[r, te]).reshape(-1, 1))[:, 1]
    return rec


def net_benefit(y, p, pts):
    n = len(y)
    out = []
    for t in pts:
        pred = p >= t
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


# DeLong test for two correlated AUCs (Sun and Xu, 2014 fast algorithm)
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]: k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, p1, p2):
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        auc = tz[:m].sum() / (m * n) - (m + 1) / (2 * n)
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s01, s10 = np.cov(np.array(v01)), np.cov(np.array(v10))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], float(z), float(2 * stats.norm.sf(abs(z)))


def corrected_t(d, k=N_SPLITS, r=N_REPEATS):
    """Nadeau and Bengio (2003) corrected repeated k-fold t-test, test/train ratio 1/(k-1)."""
    J = k * r
    var = np.var(d, ddof=1)
    t = d.mean() / np.sqrt((1 / J + 1 / (k - 1)) * var)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def riley(P, phi, cstat, S=0.9, delta=0.05, rng=np.random.default_rng(2026)):
    """Minimum sample size for a binary outcome model (Riley et al., 2020), with R2cs from the C-statistic."""
    n_sim = 1_000_000
    yy = rng.random(n_sim) < phi
    mu = np.sqrt(2) * stats.norm.ppf(cstat)
    lp = np.where(yy, rng.normal(mu, 1, n_sim), rng.normal(0, 1, n_sim))
    fit = LogisticRegression(C=1e9).fit(lp.reshape(-1, 1), yy)
    pr = np.clip(fit.predict_proba(lp.reshape(-1, 1))[:, 1], EPS, 1 - EPS)
    ll1 = np.sum(yy * np.log(pr) + (~yy) * np.log(1 - pr))
    p0 = yy.mean(); ll0 = n_sim * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
    r2cs = 1 - np.exp(-2 * (ll1 - ll0) / n_sim)
    max_r2 = 1 - (phi ** phi * (1 - phi) ** (1 - phi)) ** 2
    n1 = P / ((S - 1) * np.log(1 - r2cs / S))
    S2 = r2cs / (r2cs + delta * max_r2)
    n2 = P / ((S2 - 1) * np.log(1 - r2cs / S2))
    n3 = (1.96 / 0.05) ** 2 * phi * (1 - phi)
    n = int(np.ceil(max(n1, n2, n3)))
    return {"cstat": cstat, "r2cs": float(r2cs), "n_shrinkage": float(n1), "n_optimism": float(n2),
            "n_intercept": float(n3), "n_required": n, "events_required": float(n * phi),
            "events_per_parameter": float(n * phi / P)}


def main():
    df = pd.read_csv(ROOT / "data" / "PAAU_study_data.csv")
    X, yser = prepare_paau(df)
    y = yser.to_numpy()
    res = {"n": int(len(y)), "events": int(y.sum())}

    oofs, folds_all, splits = {}, {}, None
    for a in ALGORITHMS:
        folds, oof, sp = load("full", a)
        oofs[a], folds_all[a] = oof, folds
        splits = sp
    y_rep = np.tile(y, N_REPEATS)

    # 1. Urine glucose strip alone
    ug = X["urine_glucose"].to_numpy()
    ug_f = np.where(np.isnan(ug), np.nanmedian(ug), ug)
    strip_auc_fold, lr_auc_fold = [], folds_all[CHOSEN]["auc"].to_numpy()
    for i, (tr, te) in enumerate(splits):
        strip_auc_fold.append(roc_auc_score(y[te], ug_f[te]))
    strip_auc_fold = np.array(strip_auc_fold)
    d = lr_auc_fold - strip_auc_fold
    t, pv = corrected_t(d)
    pos_rule = ug_f >= 1
    tp = int(np.sum(pos_rule & (y == 1))); fn = int(np.sum(~pos_rule & (y == 1)))
    fp = int(np.sum(pos_rule & (y == 0))); tn = int(np.sum(~pos_rule & (y == 0)))
    lr_mean = oofs[CHOSEN].mean(axis=0)  # one score per patient, averaged over repeats
    neg_strip = ~pos_rule
    res["strip"] = {
        "auc_whole_sample": float(roc_auc_score(y, ug_f)),
        "auc_fold_mean": float(strip_auc_fold.mean()),
        "auc_fold_lo": float(np.percentile(strip_auc_fold, 2.5)), "auc_fold_hi": float(np.percentile(strip_auc_fold, 97.5)),
        "lr_auc_fold_mean": float(lr_auc_fold.mean()),
        "diff_mean": float(d.mean()), "diff_lo": float(np.percentile(d, 2.5)), "diff_hi": float(np.percentile(d, 97.5)),
        "folds_model_better": int((d > 0).sum()), "folds_equal": int((d == 0).sum()),
        "corrected_t": t, "corrected_p": pv,
        "rule_tp": tp, "rule_fn": fn, "rule_fp": fp, "rule_tn": tn,
        "rule_sens": tp / (tp + fn), "rule_spec": tn / (tn + fp), "rule_ppv": tp / (tp + fp), "rule_npv": tn / (tn + fn),
        "delong_model_vs_strip": delong(y, lr_mean, ug_f),
        "strip_negative_n": int(neg_strip.sum()), "strip_negative_events": int(y[neg_strip].sum()),
        "model_auc_within_strip_negative": float(roc_auc_score(y[neg_strip], lr_mean[neg_strip])),
    }
    # model at deployed threshold within strip-negative patients (pooled over repeats)
    neg_rep = np.tile(neg_strip, N_REPEATS)
    pr = oofs[CHOSEN].ravel() >= THR
    res["strip"]["model_flags_strip_negative_cases_per_repeat"] = float(np.sum(pr & neg_rep & (y_rep == 1)) / N_REPEATS)
    res["strip"]["model_flags_strip_negative_noncases_per_repeat"] = float(np.sum(pr & neg_rep & (y_rep == 0)) / N_REPEATS)

    # 2. Calibration, raw and cross-validated recalibration
    res["calibration"] = {}
    rec = {}
    for a in ALGORITHMS:
        rec[a] = cv_recalibrate(oofs[a], splits, y)
        raw = [cal_stats(y, oofs[a][r]) for r in range(N_REPEATS)]
        rc = [cal_stats(y, rec[a][r]) for r in range(N_REPEATS)]
        res["calibration"][a] = {
            "raw": {k: float(np.mean([c[k] for c in raw])) for k in raw[0]},
            "recalibrated": {k: float(np.mean([c[k] for c in rc])) for k in rc[0]},
            "recalibrated_auc_pooled": float(roc_auc_score(y_rep, rec[a].ravel())),
        }

    # 3. Decision curve analysis on recalibrated LR probabilities
    pts = np.round(np.arange(0.05, 0.51, 0.01), 2)
    nb_model = np.mean([net_benefit(y, rec[CHOSEN][r], pts) for r in range(N_REPEATS)], axis=0)
    nb_raw = np.mean([net_benefit(y, oofs[CHOSEN][r], pts) for r in range(N_REPEATS)], axis=0)
    prev = y.mean()
    nb_all = prev - (1 - prev) * pts / (1 - pts)
    nb_strip = np.array([np.sum(pos_rule & (y == 1)) / len(y) - np.sum(pos_rule & (y == 0)) / len(y) * t / (1 - t) for t in pts])
    dca = pd.DataFrame({"threshold": pts, "model_recalibrated": nb_model, "model_raw": nb_raw,
                        "treat_all": nb_all, "strip_positive_rule": nb_strip, "treat_none": 0.0})
    dca.to_csv(OUT / "decision_curve.csv", index=False)
    sel = dca[dca["threshold"].isin([0.10, 0.15, 0.20, 0.25, 0.30])]
    res["dca_selected"] = sel.round(4).to_dict(orient="records")
    better = dca["model_recalibrated"] > np.maximum.reduce([dca["treat_all"], dca["strip_positive_rule"], dca["treat_none"]])
    res["dca_model_best_range"] = [float(dca["threshold"][better].min()) if better.any() else None,
                                   float(dca["threshold"][better].max()) if better.any() else None]

    # 4. Sample size (Riley et al., 2020)
    res["sample_size"] = {f"C={c}": riley(P=5, phi=float(prev), cstat=c) for c in (0.75, 0.80, 0.85, 0.94)}

    # 5. Paired comparison of algorithms (LR versus each)
    cmp_rows = []
    lr_pp = oofs[CHOSEN].mean(axis=0)
    for a in ALGORITHMS[1:]:
        dd = folds_all[CHOSEN]["auc"].to_numpy() - folds_all[a]["auc"].to_numpy()
        t, pv = corrected_t(dd)
        a1, a2, z, pz = delong(y, lr_pp, oofs[a].mean(axis=0))
        cmp_rows.append({"versus": a, "diff_mean": dd.mean(), "diff_lo": np.percentile(dd, 2.5),
                         "diff_hi": np.percentile(dd, 97.5), "folds_lr_better": int((dd > 0).sum()),
                         "corrected_t": t, "corrected_p": pv, "delong_auc_lr": a1, "delong_auc_other": a2,
                         "delong_z": z, "delong_p": pz})
    pd.DataFrame(cmp_rows).to_csv(OUT / "algorithm_comparison.csv", index=False)
    res["algorithm_comparison"] = pd.DataFrame(cmp_rows).round(4).to_dict(orient="records")

    with open(OUT / "paper_results.json", "w") as f:
        json.dump(res, f, indent=1, default=float)

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (lab, P) in zip(axes, [("A. Before recalibration", oofs[CHOSEN]), ("B. After cross-validated recalibration", rec[CHOSEN])]):
        p = P.ravel()
        bins = np.quantile(p, np.linspace(0, 1, 11)); bins[-1] += 1e-9
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        mp = [p[idx == b].mean() for b in range(10) if np.any(idx == b)]
        ob = [y_rep[idx == b].mean() for b in range(10) if np.any(idx == b)]
        ax.plot([0, 1], [0, 1], ls="--", color="#888888", lw=1, label="Perfect calibration")
        ax.plot(mp, ob, "o-", color="#1F6F78", lw=1.5, ms=5, label="Logistic Regression (deciles)")
        c = res["calibration"][CHOSEN]["raw" if P is oofs[CHOSEN] else "recalibrated"]
        ax.text(0.03, 0.80, f"Intercept {c['intercept']:.2f}\nSlope {c['slope']:.2f}\nBrier {c['brier']:.3f}", fontsize=10,
                transform=ax.transAxes, va="top")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Predicted probability"); ax.set_title(lab, fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed proportion with laboratory-indicated diabetes")
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "Calibration.png", dpi=300); fig.savefig(FIG / "Calibration.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(pts, dca["model_recalibrated"], color="#C4621D", lw=2, label="Logistic Regression model")
    ax.plot(pts, dca["strip_positive_rule"], color="#1F6F78", lw=1.5, ls="-.", label="Urine glucose strip positive")
    ax.plot(pts, dca["treat_all"], color="#555555", lw=1, label="Test all")
    ax.plot(pts, dca["treat_none"], color="#999999", lw=1, ls="--", label="Test none")
    ax.set_ylim(-0.05, max(0.22, float(prev) + 0.02)); ax.set_xlim(0.05, 0.5)
    ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "Decision curve.png", dpi=300); fig.savefig(FIG / "Decision curve.svg"); plt.close(fig)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
