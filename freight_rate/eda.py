"""Reproduces the exploratory numbers quoted in the report:  python -m freight_rate.eda
Prints a summary and saves figures to reports/figures/."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .cleaning import clean_features, daily_market_index, label_outlier_mask, label_ratio_to_expected, load_frame
from .config import LABEL_RATIO_HIGH, LABEL_RATIO_LOW, REPORTS, TARGET, TRAIN_PATH, VALIDATION_PATH
from .features import build_features, market_context
from .models import make_gbm
from .predict import city_table  # noqa: F401  (also asserts city coordinates are consistent)

TEAL = "#064A56"


def haversine(df):
    a, b, c, d = (np.radians(df[k]) for k in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def main():
    fig_dir = REPORTS / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    train, val = load_frame(TRAIN_PATH), load_frame(VALIDATION_PATH)
    daily = daily_market_index(train, val); ctx = market_context(daily)

    print("== Structure")
    print("train dates", train.date.min().date(), "->", train.date.max().date(), "| validation", val.date.min().date(), "->", val.date.max().date())
    seen = set(train.pickup) | set(train.delivery)
    unseen_cities = sorted((set(val.pickup) | set(val.delivery)) - seen)
    unseen_rows = ~(val.pickup.isin(seen) & val.delivery.isin(seen))
    print(f"cities train={len(seen)} val={len(set(val.pickup)|set(val.delivery))}; unseen in val: {unseen_cities}; rows touching them: {unseen_rows.mean():.1%}")

    print("\n== Data quality")
    print(f"weight: negative={int((train.weight<0).sum())} (val {int((val.weight<0).sum())}), missing={int(train.weight.isna().sum())} ({train.weight.isna().mean():.1%}), at +/-47,500 cap={int((train.weight.abs()==47500).sum())}")
    print(f"market_index missing={int(train.market_index.isna().sum())} ({train.market_index.isna().mean():.1%}); within-day std={train.groupby('date').market_index.std().mean():.3f} vs overall {train.market_index.std():.3f}")
    ratio = label_ratio_to_expected(train)
    bad = label_outlier_mask(train)
    bands = pd.cut(ratio, [0, .2, .4, .65, .8, 1.2, 1.6, 1.75, 2, 3, 4, 10]).value_counts().sort_index()
    print("label ratio (actual $/mile / comparable-load median) bands:\n", bands.to_string())
    print(f"=> corrupted labels flagged: {int(bad.sum())} ({bad.mean():.1%}); low={int((ratio<LABEL_RATIO_LOW).sum())}, high={int((ratio>LABEL_RATIO_HIGH).sum())}")

    print("\n== Distance check")
    t = train.assign(h=haversine(train)); t["dr"] = t.distance / t.h
    flagged = t.dr > 1.5
    print(f"distance > 1.5x straight line: {int(flagged.sum())} rows; median distance of those rows = {t[flagged].distance.median():.0f} mi (floor is {t.distance.min():.0f})")
    t["pair"] = t.pickup.where(t.pickup < t.delivery, t.delivery) + "|" + t.delivery.where(t.pickup < t.delivery, t.pickup)
    ok = t[~flagged & ~bad.to_numpy()]
    t["lane_distance"] = t.pair.map(ok.groupby("pair").distance.median())
    d = clean_features(t, daily, t.groupby("equipment").weight.apply(lambda s: s.abs().median()))
    x = build_features(d, ctx)
    x["lane_distance"] = t["lane_distance"]
    keep = (~bad.to_numpy()) & x.lane_distance.notna().to_numpy()
    rng = np.random.default_rng(0); test = keep & (rng.random(len(t)) < 0.2); fit = keep & ~test
    res = {}
    for name, col in (("listed distance", "distance"), ("lane-median distance", "lane_distance")):
        cols = [col, "equipment_code", "weight", "quote_signal", "mi_daily"]
        m = make_gbm().fit(x.loc[fit, cols], np.log(t.loc[fit, TARGET] / t.loc[fit, col]))
        pred = np.exp(m.predict(x.loc[test, cols])) * t.loc[test, col]
        res[name] = float(np.mean(np.abs(pred - t.loc[test, TARGET])))
    print("held-out MAE, same model with different distance input:", {k: round(v, 1) for k, v in res.items()})

    print("\n== Rate level over time")
    dd = d[~bad.to_numpy()].copy()
    xs = x[~bad.to_numpy()]
    dd["y"] = np.log(dd[TARGET] / dd.distance)
    base = pd.get_dummies(dd.equipment).astype(float)
    base["ld"], base["inv"], base["w"], base["ld2"], base["qs"] = xs.log_distance, xs.inv_distance, xs.weight / 1e4, xs.log_distance**2, xs.quote_signal
    dd["res"] = dd.y - LinearRegression().fit(base, dd.y).predict(base)
    day = dd.groupby("date").agg(res=("res", "mean")); day["mi"] = ctx.mi_daily.reindex(day.index); day["t"] = (day.index - pd.Timestamp("2025-01-01")).days
    for cols in (["mi"], ["t"], ["mi", "t"]):
        m = LinearRegression().fit(day[cols], day.res)
        print(f"daily mean log-$/mile residual ~ {cols}: R2={m.score(day[cols], day.res):.3f}, coef={dict(zip(cols, m.coef_.round(5)))}")

    print("\n== Figures")
    fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=200)
    ax.hist(np.log10(ratio), bins=120, color=TEAL)
    ax.set_yscale("log")
    for r in (LABEL_RATIO_LOW, LABEL_RATIO_HIGH):
        ax.axvline(np.log10(r), color="#C0392B", ls="--", lw=1)
    ax.set_xlabel("actual $/mile vs comparable loads  (log10 ratio; 0 = typical)"); ax.set_ylabel("loads (log scale)")
    ax.set_title("Labels split into normal rows and a corrupted cluster", loc="left", fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(fig_dir / "label_ratio.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=200)
    mon = day.groupby(day.index.to_period("M")).mean()
    ax.plot(mon.index.astype(str).str[5:], mon.res * 100, color=TEAL, marker="o", label="rate level vs. average (%)")
    ax.set_ylabel("rate level residual (%)", color=TEAL)
    ax2 = ax.twinx(); ax2.plot(mon.index.astype(str).str[5:], mon.mi, color="#D68910", marker="s", label="market_index")
    ax2.set_ylabel("market_index", color="#D68910")
    ax.set_xlabel("month of 2025"); ax.set_title("Rate level follows market_index, plus an upward drift", loc="left", fontsize=10, fontweight="bold")
    ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False); fig.tight_layout(); fig.savefig(fig_dir / "level_vs_market.png"); plt.close(fig)
    print("saved", [p.name for p in fig_dir.glob('*.png')])


if __name__ == "__main__":
    main()
