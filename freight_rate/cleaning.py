"""Feature-level cleaning (applies identically to train, validation and December rows)
and label-level outlier detection (train only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LABEL_RATIO_HIGH, LABEL_RATIO_LOW, TARGET


def load_frame(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """One market_index value per calendar day.

    market_index barely varies within a day (std ~0.025 vs ~0.17 overall), so it is a
    daily market-level signal. The daily median over all loads is used to fill missing
    values; any day with no value at all is linear-interpolated.
    """
    all_rows = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    daily = all_rows.groupby("date")["market_index"].median()
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full_index).interpolate(limit_direction="both")


def clean_features(df: pd.DataFrame, daily_mi: pd.Series, weight_median_by_equipment: pd.Series) -> pd.DataFrame:
    """Fix the data-quality issues found in EDA.

    * weight: ~0.6% negative values (sign flips, |w| <= 47,500) -> abs();
      ~0.6% missing -> median for that equipment type (+ a missing flag).
    * market_index: ~0.8% missing -> same-day median of the daily series.
    Distances are intentionally left untouched: loads with a large distance /
    straight-line ratio are short lanes (distance has a 70-mile floor) whose listed
    distance predicts the rate better than a recomputed one.
    """
    out = df.copy()
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()
    out["weight"] = out["weight"].fillna(out["equipment"].map(weight_median_by_equipment))
    out["market_index"] = out["market_index"].fillna(out["date"].map(daily_mi))
    return out


def label_ratio_to_expected(df: pd.DataFrame) -> pd.Series:
    """actual $/mile divided by the median $/mile of comparable loads
    (same equipment, same distance quantile bucket). Normal rows are ~1.0 +/- 0.15."""
    rpm = df[TARGET] / df["distance"]
    bucket = pd.qcut(df["distance"], 20, labels=False, duplicates="drop")
    expected = rpm.groupby([df["equipment"], bucket]).transform("median")
    return rpm / expected


def label_outlier_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows whose posted_rate looks corrupted (about 1.4% of training rows)."""
    ratio = label_ratio_to_expected(df)
    return (ratio < LABEL_RATIO_LOW) | (ratio > LABEL_RATIO_HIGH)
