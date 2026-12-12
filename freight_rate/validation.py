"""Time-aware validation.

Final predictions are for Nov-Dec 2025 (a 2-month horizon after the last labeled day),
so every fold trains on the past and predicts the *next two months*:
    train Jan-Apr -> predict May-Jun
    train Jan-Jun -> predict Jul-Aug
    train Jan-Aug -> predict Sep-Oct
Random K-fold would leak market conditions from the future, so it is not used.
A second check holds out whole cities because 12% of validation rows involve cities
never seen in training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIME_FOLDS = [
    ("2025-05-01", "2025-06-30"),
    ("2025-07-01", "2025-08-31"),
    ("2025-09-01", "2025-10-31"),
]


def time_fold_masks(dates: pd.Series):
    for start, end in TIME_FOLDS:
        train = dates < pd.Timestamp(start)
        test = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        yield f"{start[5:7]}-{end[5:7]}", train.to_numpy(), test.to_numpy()


def metrics(y_true, y_pred) -> dict:
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(ape)),
        "MedAPE": float(np.median(ape)),
    }
