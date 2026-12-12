"""Model builders. All models predict log($ per mile); rate = exp(pred) * distance."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED


def make_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_gbm(loss="absolute_error", **kw):
    params = dict(loss=loss, learning_rate=0.1, max_iter=250, max_leaf_nodes=31,
                  min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def to_target(rate, distance):
    return np.log(rate / distance)


def to_rate(pred, distance):
    return np.exp(pred) * distance


class LinearPlusGBM:
    """log($/mile) = linear(market columns) + GBM(everything else).

    Day-level market columns are almost unique per calendar day, so a tree can memorise
    them and overfit day-specific noise that does not carry into future months. A linear
    term captures the real market-level effect (rates rise with the market index) and
    extrapolates sensibly; the GBM captures the non-linear lane/distance/equipment structure.
    The two parts are fitted by a few rounds of backfitting.
    """

    def __init__(self, linear_cols, gbm_cols, gbm_factory=make_gbm, rounds=2):
        self.linear_cols, self.gbm_cols = list(linear_cols), list(gbm_cols)
        self.gbm_factory, self.rounds = gbm_factory, rounds

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        Z = X[self.linear_cols].to_numpy(dtype=float)
        self.lin_ = make_ridge()
        lin_part = np.zeros(len(y))
        for _ in range(self.rounds):
            self.gbm_ = self.gbm_factory().fit(X[self.gbm_cols], y - lin_part)
            gbm_part = self.gbm_.predict(X[self.gbm_cols])
            self.lin_.fit(Z, y - gbm_part)
            lin_part = self.lin_.predict(Z)
        self.gbm_ = self.gbm_factory().fit(X[self.gbm_cols], y - lin_part)
        return self

    def predict(self, X):
        return self.gbm_.predict(X[self.gbm_cols]) + self.lin_.predict(X[self.linear_cols].to_numpy(dtype=float))


def make_final_model():
    """linear(market level, time drift) + gradient boosting (absolute-error loss)."""
    from .features import GBM_FEATURES, LINEAR_FEATURES
    return LinearPlusGBM(LINEAR_FEATURES, GBM_FEATURES)
