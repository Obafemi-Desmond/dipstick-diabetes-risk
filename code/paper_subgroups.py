"""Subgroup performance of the selected model by sex and age group (IJMI checklist item 27).

Run from the repository root:
    python code/paper_subgroups.py

Uses the cached out-of-fold scores only (nothing is retrained) and writes aggregate results to
code/results/paper/subgroups.csv. AUC-ROC uses scores averaged over the ten repeats, with a 95% bootstrap
interval (2,000 resamples). Sensitivity and specificity use the deployed threshold of 0.519, pooled over repeats.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from dipstick_model import prepare_paau

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "code" / "results" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
THR = 0.519

df = pd.read_csv(ROOT / "data" / "PAAU_study_data.csv")
X, yser = prepare_paau(df)
y = yser.to_numpy()
_, oof, _, _, _ = joblib.load(ROOT / "code" / "results" / "cache" / "full__Logistic_Regression.joblib")
score = oof.mean(axis=0)
rng = np.random.default_rng(2026)

groups = {
    "All patients": np.ones(len(y), bool),
    "Women": X["male"].to_numpy() == 0,
    "Men": X["male"].to_numpy() == 1,
    "Age under 50": X["age"].to_numpy() < 50,
    "Age 50 or over": X["age"].to_numpy() >= 50,
}
rows = []
for name, m in groups.items():
    yy, ss = y[m], score[m]
    auc = roc_auc_score(yy, ss)
    boots = []
    idx = np.arange(len(yy))
    for _ in range(2000):
        b = rng.choice(idx, len(idx), replace=True)
        if 0 < yy[b].sum() < len(b):
            boots.append(roc_auc_score(yy[b], ss[b]))
    pred = oof[:, m] >= THR
    yrep = np.tile(yy, (oof.shape[0], 1))
    sens = (pred & (yrep == 1)).sum() / (yrep == 1).sum()
    spec = (~pred & (yrep == 0)).sum() / (yrep == 0).sum()
    rows.append({"group": name, "n": int(m.sum()), "events": int(yy.sum()), "auc": auc,
                 "auc_lo": np.percentile(boots, 2.5), "auc_hi": np.percentile(boots, 97.5),
                 "sensitivity": sens, "specificity": spec})
res = pd.DataFrame(rows)
res.to_csv(OUT / "subgroups.csv", index=False)
print(res.round(3).to_string(index=False))
