"""Time-based validation and model comparison.

    python src/validate.py

Writes outputs/experiments.csv, outputs/cv_metrics.json and outputs/validation_plots.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, daily_context, is_extreme, load_data, target  # noqa: E402
from models import GBM_FEATURES, fit_linear, lgbm, metrics, predict_linear  # noqa: E402

# Expanding-window folds. Each one trains on everything BEFORE the cutoff and is scored on
# the following two months, which is exactly the real task (train Jan-Oct, predict Nov-Dec).
FOLDS = [("2025-03-01", "2025-04-30"), ("2025-05-01", "2025-06-30"),
         ("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]


def gbm_pred(X_tr, y_tr, X_te, objective, seed=0, **kw):
    m = lgbm(objective, seed, **kw).fit(X_tr[GBM_FEATURES], y_tr)
    return m.predict(X_te[GBM_FEATURES])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", default="outputs")
    a = ap.parse_args()
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)

    train, val, dec = load_data(a.data_dir)
    daily = daily_context([train.drop(columns="posted_rate"), val])
    X, y = build_features(train, daily), target(train)
    dist, rate = train["distance"].to_numpy(), train["posted_rate"]
    extreme = is_extreme(train)

    def to_rate(pred_log, idx):  # back-transform to dollars
        return np.exp(pred_log) * dist[idx]

    # name -> function(train_idx, test_idx) -> predicted log rpm
    def baseline(tr, te):
        med = y[tr].groupby(train.equipment[tr]).median()
        return train.equipment[te].map(med).to_numpy()

    experiments = {
        "0 Baseline: median rate/mile by equipment": baseline,
        "1 Ridge + splines (interpretable)": lambda tr, te: predict_linear(fit_linear(X[tr], y[tr]), X[te]),
        "2 LightGBM, squared error, all rows": lambda tr, te: gbm_pred(X[tr], y[tr], X[te], "l2"),
        "3 LightGBM, Huber, all rows": lambda tr, te: gbm_pred(X[tr], y[tr], X[te], "huber", alpha=0.15),
        "4 LightGBM, L1, all rows": lambda tr, te: gbm_pred(X[tr], y[tr], X[te], "l1"),
        "5 LightGBM, squared error, extreme labels removed from training":
            lambda tr, te: gbm_pred(X[tr & ~extreme], y[tr & ~extreme], X[te], "l2"),
    }

    rows, store = [], {}
    for k, (a0, b0) in enumerate(FOLDS):
        tr = (train.date < a0).to_numpy()
        te = ((train.date >= a0) & (train.date <= b0)).to_numpy()
        for name, fn in experiments.items():
            p = to_rate(fn(tr, te), te)
            store[(k, name)] = p
            for subset, mask in [("all", np.ones(te.sum(), bool)), ("clean", ~extreme[te].to_numpy())]:
                m = metrics(rate[te].to_numpy()[mask], p[mask])
                rows.append({"fold": k + 1, "window": f"{a0}..{b0}", "experiment": name, "labels": subset, **m})
        # blend of the two strongest candidate families (evaluated after the loop for fairness)
        blend = 0.5 * store[(k, "5 LightGBM, squared error, extreme labels removed from training")] \
              + 0.5 * store[(k, "4 LightGBM, L1, all rows")]
        for subset, mask in [("all", np.ones(te.sum(), bool)), ("clean", ~extreme[te].to_numpy())]:
            rows.append({"fold": k + 1, "window": f"{a0}..{b0}", "experiment": "6 Blend of models 4 and 5",
                         "labels": subset, **metrics(rate[te].to_numpy()[mask], blend[mask])})
        store[(k, "6 Blend of models 4 and 5")] = blend
        print(f"fold {k+1} done ({a0}..{b0}, n={te.sum()})", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / "experiments_by_fold.csv", index=False)
    summary = res.groupby(["experiment", "labels"])[["MAE", "MedAE", "MAPE_%", "MdAPE_%", "RMSE"]].mean().round(3)
    summary.to_csv(out / "experiments.csv")
    print(summary.to_string())

    # ---- unseen-city robustness: hide every lane that touches 8 random cities, then predict them
    cities = sorted(set(train.pickup) | set(train.delivery))
    unseen = []
    best = "5 LightGBM, squared error, extreme labels removed from training"
    for s in range(3):
        hold = set(np.random.RandomState(100 + s).choice(cities, 8, replace=False))
        touch = (train.pickup.isin(hold) | train.delivery.isin(hold)).to_numpy()
        tr = ((train.date < "2025-09-01").to_numpy()) & ~touch
        te = ((train.date >= "2025-09-01").to_numpy()) & touch
        p = to_rate(gbm_pred(X[tr & ~extreme.to_numpy()], y[tr & ~extreme.to_numpy()], X[te], "l2"), te)
        unseen.append(metrics(rate[te].to_numpy(), p))
    unseen_mean = {k: float(np.mean([u[k] for u in unseen])) for k in unseen[0]}
    print("unseen-city hold-out:", {k: round(v, 2) for k, v in unseen_mean.items()})

    # ---- plots for the report: last fold, best model
    k = len(FOLDS) - 1
    a0, b0 = FOLDS[k]
    te = ((train.date >= a0) & (train.date <= b0)).to_numpy()
    p = store[(k, best)]
    act = rate[te].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    s = np.random.RandomState(0).choice(len(act), 4000, replace=False)
    ax[0].scatter(act[s], p[s], s=5, alpha=.35, color="#064A56")
    lim = [0, float(np.quantile(act, .995))]; ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Actual rate ($)", ylabel="Predicted rate ($)", title="Sep-Oct hold-out")
    pe = ((p - act) / act * 100).clip(-40, 40)
    ax[1].hist(pe, bins=80, color="#064A56"); ax[1].axvline(0, color="r", lw=1)
    ax[1].set(xlabel="% error (clipped to ±40)", ylabel="Loads", title="Error distribution")
    dd = pd.DataFrame({"date": train.date[te].to_numpy(), "a": act, "p": p})
    dd = dd[~extreme[te].to_numpy()].groupby("date").mean()
    ax[2].plot(dd.index, dd.a, label="actual (daily mean)", color="#555"); ax[2].plot(dd.index, dd.p, label="predicted", color="#E07B00")
    ax[2].legend(); ax[2].set_title("Daily mean rate, hold-out"); ax[2].tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(out / "validation_plots.png", dpi=150); plt.close(fig)

    json.dump({"folds": FOLDS, "extreme_label_share": float(extreme.mean()),
               "unseen_city_holdout": unseen_mean}, open(out / "cv_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
