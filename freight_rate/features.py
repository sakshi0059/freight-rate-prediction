from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EQUIPMENT_CODES

EPOCH = pd.Timestamp("2025-01-01")

# Non-linear lane / load structure -> gradient boosting
GBM_FEATURES = [
    "distance", "log_distance", "inv_distance",
    "equipment_code", "weight", "weight_missing", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon",
]
# Market level and drift over time -> linear term (extrapolates sensibly into Nov-Dec)
LINEAR_FEATURES = ["mi_daily", "t_days"]
# Only used by the comparison variants that put market features inside the trees
TREE_MARKET_FEATURES = ["market_index", "mi_7d", "mi_28d", "mi_mom"]
ALL_FEATURES = GBM_FEATURES + LINEAR_FEATURES + TREE_MARKET_FEATURES


def market_context(daily_mi: pd.Series) -> pd.DataFrame:
    """Per-day market features. Rolling windows look backwards only."""
    ctx = pd.DataFrame({"mi_daily": daily_mi})
    ctx["mi_7d"] = daily_mi.rolling(7, min_periods=1).mean()
    ctx["mi_28d"] = daily_mi.rolling(28, min_periods=1).mean()
    ctx["mi_mom"] = ctx["mi_7d"] - ctx["mi_28d"]
    return ctx


def build_features(df: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["distance"] = df["distance"].astype(float)
    x["log_distance"] = np.log(x["distance"])
    x["inv_distance"] = 100.0 / x["distance"]  # captures the steep $/mile premium on short hauls
    x["equipment_code"] = df["equipment"].map(EQUIPMENT_CODES)
    x["weight"] = df["weight"]
    x["weight_missing"] = df["weight_missing"]
    x["quote_signal"] = df["quote_signal"]
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        x[c] = df[c]
    x["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    x["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    x["market_index"] = df["market_index"]
    for c in ("mi_daily", "mi_7d", "mi_28d", "mi_mom"):
        x[c] = df["date"].map(ctx[c])
    x["t_days"] = (df["date"] - EPOCH).dt.days
    return x[ALL_FEATURES]
