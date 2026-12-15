"""Model definitions and shared helpers."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

GBM_FEATURES = [
    "distance", "log_dist", "hav", "dist_ratio",
    "weight", "weight_was_negative", "weight_missing",
    "mi_row", "mi_day", "mi_dev", "mi_missing", "qs_row", "qs_day", "qs_dev",
    "dow", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon", "bearing",
    "equipment",
]

LGB_BASE = dict(learning_rate=0.03, n_estimators=700, num_leaves=48, min_child_samples=30,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                n_jobs=4, verbose=-1)


def lgbm(objective="l2", seed=0, **kw):
    params = {**LGB_BASE, **kw}
    return lgb.LGBMRegressor(objective=objective, random_state=seed, **params)


def linear_model() -> Pipeline:
    """Interpretable benchmark: splines on distance/market level + one-hot equipment, ridge-regularised."""
    spline_cols = ["log_dist", "mi_day", "qs_day", "weight"]
    pre = ColumnTransformer([
        ("spl", SplineTransformer(n_knots=6, degree=3), spline_cols),
        ("lin", StandardScaler(), ["mi_dev", "qs_dev", "dow", "dist_ratio"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
    ])
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=1.0))])


def fit_linear(X: pd.DataFrame, y: pd.Series):
    X = X.copy()
    X["weight"] = X["weight"].fillna(X["weight"].median())
    X["equipment"] = X["equipment"].astype(str)
    return linear_model().fit(X, y), X["weight"].median()


def predict_linear(model_and_med, X: pd.DataFrame) -> np.ndarray:
    model, med = model_and_med
    X = X.copy()
    X["weight"] = X["weight"].fillna(med)
    X["equipment"] = X["equipment"].astype(str)
    return model.predict(X)


def metrics(actual: pd.Series, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ae = np.abs(actual - pred)
    ape = ae / actual
    return {
        "MAE": float(ae.mean()), "MedAE": float(np.median(ae)),
        "MAPE_%": float(ape.mean() * 100), "MdAPE_%": float(np.median(ape) * 100),
        "RMSE": float(np.sqrt(((actual - pred) ** 2).mean())),
    }


# Final configuration chosen in src/tune.py (config C).
FINAL_KW = dict(num_leaves=96, learning_rate=0.02, n_estimators=900, min_child_samples=60)
