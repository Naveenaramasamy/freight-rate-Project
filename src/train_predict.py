"""Fit the final model on ALL labelled data and write the two prediction files.

    python src/train_predict.py

Final model = average of
  (a) LightGBM with L1 loss on every labelled row, and
  (b) LightGBM with squared-error loss on rows without extreme labels,
each averaged over 3 seeds, predicting log(rate per mile). Writes to outputs/:
  validation_predictions.csv, december_chart_predictions.csv, feature_importance.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, daily_context, is_extreme, load_data, target  # noqa: E402
from models import FINAL_KW, GBM_FEATURES, lgbm  # noqa: E402

SEEDS = [0, 1, 2]


def fit_blend(X, y, extreme):
    models = []
    for s in SEEDS:
        models.append(lgbm("l1", s, **FINAL_KW).fit(X[GBM_FEATURES], y))
        keep = ~extreme.to_numpy()
        models.append(lgbm("l2", s, **FINAL_KW).fit(X[keep][GBM_FEATURES], y[keep]))
    return models


def predict_blend(models, X, distance):
    log_rpm = np.mean([m.predict(X[GBM_FEATURES]) for m in models], axis=0)
    return np.exp(log_rpm) * np.asarray(distance, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", default="outputs")
    a = ap.parse_args()
    data, out = Path(a.data_dir), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train, val, dec = load_data(data)
    daily = daily_context([train.drop(columns="posted_rate"), val])
    X, y, ext = build_features(train, daily), target(train), is_extreme(train)
    models = fit_blend(X, y, ext)

    # ---- the 12,000 validation loads
    Xv = build_features(val, daily)
    pv = predict_blend(models, Xv, val["distance"])
    pred = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": np.round(pv, 2)})
    template = pd.read_csv(data / "validation_predictions_template.csv")
    final = template[["load_id"]].merge(pred, on="load_id", how="left")
    assert len(final) == 12_000 and final["predicted_rate"].notna().all() and (final["predicted_rate"] > 0).all()
    final.to_csv(out / "validation_predictions.csv", index=False)

    # ---- fixed December lane. The chart file has no market_index / quote_signal, so the daily
    # market level is taken from validation.csv (it covers every day of December; features only).
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    d = dec.copy()
    for side in ["pickup", "delivery"]:
        d[f"{side}_lat"], d[f"{side}_lon"] = d[side].map(coords["lat"]), d[side].map(coords["lon"])
    dd = daily.reindex(d["date"])
    d["market_index"], d["quote_signal"] = dd["mi_day"].to_numpy(), dd["qs_day"].to_numpy()
    assert d[["pickup_lat", "delivery_lat", "market_index"]].notna().all().all()
    Xd = build_features(d, daily)
    dec["predicted_rate"] = np.round(predict_blend(models, Xd, d["distance"]), 2)
    dec.assign(date=dec["date"].dt.strftime("%Y-%m-%d")).to_csv(out / "december_chart_predictions.csv", index=False)

    # ---- feature importance (gain, averaged over the L1 models)
    imp = pd.concat([pd.Series(m.booster_.feature_importance("gain"), index=GBM_FEATURES) for m in models[::2]], axis=1).mean(axis=1)
    imp = (imp / imp.sum() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.plot.barh(ax=ax, color="#064A56"); ax.set_xlabel("Share of total gain (%)"); ax.set_title("Feature importance (final model)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)
    imp.sort_values(ascending=False).round(2).to_csv(out / "feature_importance.csv", header=["gain_pct"])
    print(f"Wrote {len(final):,} validation predictions and {len(dec)} December predictions to {out}/")
    print(dec[["date", "predicted_rate"]].describe())


if __name__ == "__main__":
    main()
