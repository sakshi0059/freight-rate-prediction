"""Train the final model on ALL labeled data and write the submission files:

    python -m freight_rate.predict

Outputs (repo root):
    validation_predictions.csv      12,000 rows: load_id,predicted_rate
    december_predictions.csv        data/december_chart_inputs.csv with predicted_rate filled
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import clean_features, daily_market_index, label_outlier_mask, load_frame
from .config import DATA, DECEMBER_PATH, ROOT, TARGET, TEMPLATE_PATH, TRAIN_PATH, VALIDATION_PATH
from .features import GBM_FEATURES, LINEAR_FEATURES, build_features, market_context
from .models import make_final_model, to_rate, to_target

FEATURES = GBM_FEATURES + LINEAR_FEATURES


def city_table(*frames) -> pd.DataFrame:
    """city -> (lat, lon). Coordinates are identical wherever a city appears (checked here)."""
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    t = pd.concat(parts).drop_duplicates()
    assert t["city"].is_unique, "a city has more than one coordinate pair"
    return t.set_index("city")


def december_frame(path, cities: pd.DataFrame, quote_signal: float) -> pd.DataFrame:
    """Expand the fixed-lane December template into model inputs.

    The template only varies `date`. market_index (daily, taken from validation.csv) and
    time drift come from the date; quote_signal is a per-load signal that is not provided,
    so it is held at the neutral centre of its distribution (the training median)."""
    dec = pd.read_csv(path, parse_dates=["date"])
    out = dec.copy()
    out["pickup_lat"] = out["pickup"].map(cities["lat"]); out["pickup_lon"] = out["pickup"].map(cities["lon"])
    out["delivery_lat"] = out["delivery"].map(cities["lat"]); out["delivery_lon"] = out["delivery"].map(cities["lon"])
    out["market_index"] = np.nan
    out["quote_signal"] = quote_signal
    return out


def main():
    train, val = load_frame(TRAIN_PATH), load_frame(VALIDATION_PATH)
    daily = daily_market_index(train, val)
    ctx = market_context(daily)
    weight_median = train.groupby("equipment")["weight"].apply(lambda s: s.abs().median())

    # --- fit on all labeled data, minus corrupted labels ---
    bad = label_outlier_mask(train).to_numpy()
    tr = clean_features(train, daily, weight_median)
    x_tr = build_features(tr, ctx)[FEATURES]
    model = make_final_model().fit(x_tr[~bad], to_target(tr.loc[~bad, TARGET], tr.loc[~bad, "distance"]))
    print(f"Trained on {(~bad).sum():,} of {len(train):,} rows ({bad.sum()} corrupted labels excluded)")

    # --- validation predictions ---
    va = clean_features(val, daily, weight_median)
    pred = to_rate(model.predict(build_features(va, ctx)[FEATURES]), va["distance"].to_numpy())
    out = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": np.round(pred, 2)})
    template = pd.read_csv(TEMPLATE_PATH)
    out = template[["load_id"]].merge(out, on="load_id", how="left")  # keep template order
    assert len(out) == 12_000 and out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print("Wrote validation_predictions.csv", out["predicted_rate"].describe().round(1).to_dict())

    # --- December chart predictions (fixed lane, only the date changes) ---
    cities = city_table(train, val)
    dec = december_frame(DECEMBER_PATH, cities, quote_signal=float(pd.concat([train, val])["quote_signal"].median()))
    dec_clean = clean_features(dec.assign(weight_missing=0), daily, weight_median)
    dec_pred = to_rate(model.predict(build_features(dec_clean, ctx)[FEATURES]), dec["distance"].to_numpy())
    result = pd.read_csv(DECEMBER_PATH)
    result["predicted_rate"] = np.round(dec_pred, 2)
    result.to_csv(ROOT / "december_predictions.csv", index=False)
    print("Wrote december_predictions.csv:", result["predicted_rate"].min(), "to", result["predicted_rate"].max())


if __name__ == "__main__":
    main()
