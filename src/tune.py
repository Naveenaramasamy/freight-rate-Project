"""Small hyper-parameter check for the final blend (last two folds only, to stay quick).

    python src/tune.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, daily_context, is_extreme, load_data, target  # noqa: E402
from models import GBM_FEATURES, lgbm, metrics  # noqa: E402

CONFIGS = {
    "A leaves=48 lr=.03 n=700 (default)": dict(),
    "B leaves=24 lr=.03 n=1000": dict(num_leaves=24, n_estimators=1000),
    "C leaves=96 lr=.02 n=900 mcs=60": dict(num_leaves=96, learning_rate=0.02, n_estimators=900, min_child_samples=60),
    "D leaves=48 lr=.02 n=1400 col=.6": dict(learning_rate=0.02, n_estimators=1400, colsample_bytree=0.6),
}
FOLDS = [("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]

train, val, _ = load_data("data")
daily = daily_context([train.drop(columns="posted_rate"), val])
X, y, ext = build_features(train, daily), target(train), is_extreme(train)
rows = []
for name, kw in CONFIGS.items():
    res = []
    for a, b in FOLDS:
        tr, te = (train.date < a).to_numpy(), ((train.date >= a) & (train.date <= b)).to_numpy()
        p1 = lgbm("l1", **kw).fit(X[tr][GBM_FEATURES], y[tr]).predict(X[te][GBM_FEATURES])
        k = tr & ~ext.to_numpy()
        p2 = lgbm("l2", **kw).fit(X[k][GBM_FEATURES], y[k]).predict(X[te][GBM_FEATURES])
        pred = np.exp((p1 + p2) / 2) * train.distance[te].to_numpy()
        res.append(metrics(train.posted_rate[te], pred))
    rows.append({"config": name, **pd.DataFrame(res).mean().round(3).to_dict()})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("outputs/tuning.csv", index=False)
