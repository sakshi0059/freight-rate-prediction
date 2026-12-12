"""Run all validation experiments:  python -m freight_rate.evaluate

Writes reports/cv_results_summary.csv, cv_results_by_fold.csv and city_holdout.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import clean_features, daily_market_index, label_outlier_mask, load_frame
from .config import REPORTS, SEED, TARGET, TRAIN_PATH, VALIDATION_PATH
from .features import ALL_FEATURES, GBM_FEATURES, LINEAR_FEATURES, TREE_MARKET_FEATURES, build_features, market_context
from .models import LinearPlusGBM, make_final_model, make_gbm, make_ridge, to_rate, to_target
from .validation import metrics, time_fold_masks


def prepare():
    train, val = load_frame(TRAIN_PATH), load_frame(VALIDATION_PATH)
    daily = daily_market_index(train, val)  # features only, no labels
    return train, val, daily, market_context(daily)


def prep_split(train, daily, ctx, tr_mask, te_mask):
    """Clean + featurize one split. Imputation statistics come from the training part only."""
    tr_raw, te_raw = train[tr_mask], train[te_mask]
    w_med = tr_raw.groupby("equipment")["weight"].apply(lambda s: s.abs().median())
    tr, te = clean_features(tr_raw, daily, w_med), clean_features(te_raw, daily, w_med)
    return dict(tr=tr, te=te, xtr=build_features(tr, ctx), xte=build_features(te, ctx),
                bad_tr=label_outlier_mask(tr_raw).to_numpy(), bad_te=label_outlier_mask(te_raw).to_numpy())


def naive_predict(s):
    """Median $/mile by equipment x distance bucket."""
    tr, te = s["tr"][~s["bad_tr"]], s["te"]
    edges = np.quantile(tr["distance"], np.linspace(0, 1, 21)); edges[0], edges[-1] = 0, np.inf
    bucket = lambda d: pd.cut(d["distance"], edges, labels=False)
    rpm = (tr[TARGET] / tr["distance"]).groupby([tr["equipment"], bucket(tr)]).median()
    key = pd.MultiIndex.from_arrays([te["equipment"], bucket(te)])
    return rpm.reindex(key).to_numpy() * te["distance"].to_numpy()


def fit_predict(s, model_fn, features, drop_bad_labels=True):
    keep = ~s["bad_tr"] if drop_bad_labels else np.ones(len(s["tr"]), bool)
    tr = s["tr"][keep]
    model = model_fn().fit(s["xtr"].loc[keep, features], to_target(tr[TARGET], tr["distance"]))
    return to_rate(model.predict(s["xte"][features]), s["te"]["distance"].to_numpy())


def score(name, fold, s, pred, rows):
    y = s["te"][TARGET].to_numpy()
    for subset, mask in (("all rows", np.ones(len(y), bool)), ("clean labels", ~s["bad_te"])):
        rows.append({"model": name, "fold": fold, "subset": subset, **metrics(y[mask], pred[mask])})


def variants():
    g, lin = GBM_FEATURES, LINEAR_FEATURES
    hybrid = lambda gbm_cols, **kw: (lambda: LinearPlusGBM(lin, gbm_cols, gbm_factory=lambda: make_gbm(**kw)))
    without = lambda *drop: [c for c in g if c not in drop]
    geo = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon")
    return [
        # (name, model factory, feature columns, drop corrupted labels?)
        ("1 naive median $/mile", None, None, True),
        ("2 ridge (all features)", make_ridge, g + lin, True),
        ("3 GBM, market features inside trees", make_gbm, g + TREE_MARKET_FEATURES + lin, True),
        ("4 GBM, no market/time features", make_gbm, g, True),
        ("5 linear(market)+GBM", lambda: LinearPlusGBM(["mi_daily"], g), g + ["mi_daily"], True),
        ("6 FINAL linear(market,time)+GBM", make_final_model, g + lin, True),
        ("6a final, raw labels (no outlier removal)", make_final_model, g + lin, False),
        ("6b final minus quote_signal", hybrid(without("quote_signal")), g + lin, True),
        ("6c final minus coordinates", hybrid(without(*geo)), g + lin, True),
        ("6d final minus weight", hybrid(without("weight", "weight_missing")), g + lin, True),
    ]


def city_holdout(train, daily, ctx, n_seeds=5, n_cities=8):
    """Train without 8 random cities, test on Sep-Oct loads that touch those cities.
    Mimics the validation file, where ~12% of rows involve cities never seen in training."""
    tr_mask = (train["date"] < "2025-09-01").to_numpy()
    te_mask = (train["date"] >= "2025-09-01").to_numpy()
    cities = np.array(sorted(set(train.pickup) | set(train.delivery)))
    rows = []
    for seed in range(n_seeds):
        held = set(np.random.default_rng(SEED + seed).choice(cities, n_cities, replace=False))
        touches = (train.pickup.isin(held) | train.delivery.isin(held)).to_numpy()
        s_all = prep_split(train, daily, ctx, tr_mask, te_mask & touches)
        s_cut = prep_split(train, daily, ctx, tr_mask & ~touches, te_mask & touches)
        for name, s in (("trained with those cities", s_all), ("cities never seen in training", s_cut)):
            pred = fit_predict(s, make_final_model, GBM_FEATURES + LINEAR_FEATURES)
            y, ok = s["te"][TARGET].to_numpy(), ~s["bad_te"]
            rows.append({"setting": name, "seed": seed, "rows": int(ok.sum()), **metrics(y[ok], pred[ok])})
    return pd.DataFrame(rows).groupby("setting")[["MAE", "RMSE", "MAPE", "MedAPE"]].mean().round(4)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["time", "city", "all"], default="all")
    part = ap.parse_args().part
    train, val, daily, ctx = prepare()
    if part in ("time", "all"):
        time_folds(train, daily, ctx)
    if part in ("city", "all"):
        ch = city_holdout(train, daily, ctx)
        REPORTS.mkdir(exist_ok=True)
        ch.to_csv(REPORTS / "city_holdout.csv")
        print("\nCity holdout (Sep-Oct loads touching 8 held-out cities, clean labels):\n", ch.to_string())


def time_folds(train, daily, ctx):
    folds = {lab: prep_split(train, daily, ctx, a, b) for lab, a, b in time_fold_masks(train["date"])}
    rows = []
    for name, model_fn, features, drop_bad in variants():
        for lab, s in folds.items():
            pred = naive_predict(s) if model_fn is None else fit_predict(s, model_fn, features, drop_bad)
            score(name, lab, s, pred, rows)
    results = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "cv_results_by_fold.csv", index=False)
    summary = results.groupby(["model", "subset"], sort=False)[["MAE", "RMSE", "MAPE", "MedAPE"]].mean().round(4)
    summary.to_csv(REPORTS / "cv_results_summary.csv")
    pd.set_option("display.width", 220)
    print("Mean over 3 forward-in-time folds (train on the past, predict the next 2 months)\n")
    print(summary.unstack("subset").to_string())
    print("\nMAE by fold, clean labels:")
    print(results[results.subset == "clean labels"].pivot(index="model", columns="fold", values="MAE").round(1).loc[summary.index.get_level_values(0).unique()].to_string())


if __name__ == "__main__":
    main()
