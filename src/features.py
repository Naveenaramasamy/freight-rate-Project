"""Cleaning and feature engineering for the freight-rate model.

Design rule: nothing in here ever looks at `posted_rate`. Every statistic (daily market
level, lane distance) is label-free, so it can be computed over train + validation + the
December chart rows without leaking the target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
EARTH_RADIUS_MI = 3958.8

# Rate-per-mile band used to flag extreme labels (see EDA: ~1.4% of rows sit outside it).
RPM_LOW, RPM_HIGH = 1.2, 4.0


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def load_data(data_dir):
    from pathlib import Path
    d = Path(data_dir)
    train = pd.read_csv(d / "train_test.csv", parse_dates=["date"])
    val = pd.read_csv(d / "validation.csv", parse_dates=["date"])
    dec = pd.read_csv(d / "december_chart_inputs.csv", parse_dates=["date"])
    return train, val, dec


def daily_context(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Daily mean of market_index and quote_signal over every row we may legitimately see.

    Individual `market_index` readings are noisy (std ~0.025 within a day), so the daily mean
    is a much cleaner estimate of the market level that day.
    """
    allx = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames], ignore_index=True)
    daily = allx.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full).interpolate(limit_direction="both")


def build_features(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    hav = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)

    # distance (row value is noisy around the lane value, keep both views of it)
    x["distance"] = df["distance"]
    x["log_dist"] = np.log(df["distance"])
    x["hav"] = hav
    x["dist_ratio"] = df["distance"] / hav.clip(lower=20)

    # weight: sign errors (|w| >= 5,000 always) are fixed by abs(); NaN kept for the trees
    x["weight"] = df["weight"].abs()
    x["weight_was_negative"] = (df["weight"] < 0).astype(int)
    x["weight_missing"] = df["weight"].isna().astype(int)

    # market signals
    d = daily.reindex(df["date"])
    d.index = df.index
    x["mi_missing"] = df["market_index"].isna().astype(int)
    x["mi_row"] = df["market_index"].fillna(d["mi_day"])
    x["mi_day"] = d["mi_day"]
    x["mi_dev"] = x["mi_row"] - d["mi_day"]
    x["qs_row"] = df["quote_signal"]
    x["qs_day"] = d["qs_day"]
    x["qs_dev"] = df["quote_signal"] - d["qs_day"]

    # calendar: weekday only (training has no Nov/Dec, so month/season cannot be learned)
    x["dow"] = df["date"].dt.dayofweek

    # geography as coordinates, so cities never seen in training are handled naturally
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        x[c] = df[c]
    dlat, dlon = df.delivery_lat - df.pickup_lat, df.delivery_lon - df.pickup_lon
    x["dlat"], x["dlon"] = dlat, dlon
    x["bearing"] = np.degrees(np.arctan2(dlon, dlat))

    x["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    return x


def target(df: pd.DataFrame) -> pd.Series:
    """log(rate per mile). Modelling rate/mile makes the target comparable across lane lengths."""
    return np.log(df["posted_rate"] / df["distance"])


def is_extreme(df: pd.DataFrame) -> pd.Series:
    rpm = df["posted_rate"] / df["distance"]
    return (rpm < RPM_LOW) | (rpm > RPM_HIGH)
