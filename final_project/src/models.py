"""Model factories, hyperparameter grids, metrics and the training schemes."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from .data import TRAIN_START, VAL_START, TEST_START
from .features import preprocessor

RF_SEEDS = [42, 43, 44]

GRIDS = {
    "Ridge": [{"alpha": 10.0 ** p} for p in range(-4, 6)],
    "KNN": [{"n_neighbors": k} for k in (1, 3, 5, 9, 15, 25, 49, 97)],
    "RF": [{"max_depth": d, "min_samples_leaf": m}
           for d in (4, 8, 16, None) for m in (1, 5, 20)],
}
TREE_DEPTHS = [2, 3, 4, 6, 8, 12, 16, None]


def boundary_extension(model, best):
    """One-time grid extension, fixed before any test-set use.

    Ridge alpha at 1e5 -> add 1e6, 1e7 (alpha at 1e-4 is already ~OLS: no extension).
    KNN k at 97 -> add 193, 385 (k = 1 cannot go lower).
    RF min_samples_leaf at 20 -> add 50, 100; max_depth at 4 -> add 2, 3
    (depth None and leaf 1 are already the most flexible settings).
    Returns the extra candidates (empty list = no extension needed).
    """
    if model == "Ridge" and best["alpha"] == 1e5:
        return [{"alpha": 1e6}, {"alpha": 1e7}]
    if model == "KNN" and best["n_neighbors"] == 97:
        return [{"n_neighbors": 193}, {"n_neighbors": 385}]
    if model == "RF":
        extra = []
        if best["min_samples_leaf"] == 20:
            extra += [{"max_depth": best["max_depth"], "min_samples_leaf": m} for m in (50, 100)]
        if best["max_depth"] == 4:
            extra += [{"max_depth": d, "min_samples_leaf": best["min_samples_leaf"]} for d in (2, 3)]
        return extra
    return []


def make_estimator(model, params, seed=42):
    if model == "Ridge":
        return Ridge(alpha=params["alpha"])
    if model == "KNN":
        return KNeighborsRegressor(n_neighbors=params["n_neighbors"],
                                   weights="uniform", metric="euclidean")
    if model == "RF":
        return RandomForestRegressor(n_estimators=200, max_features=1.0, bootstrap=True,
                                     max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"],
                                     random_state=seed, n_jobs=-1)
    if model == "Tree":
        return DecisionTreeRegressor(max_depth=params["max_depth"], random_state=seed)
    raise ValueError(model)


def make_pipeline(model, params, cols, seed=42):
    return Pipeline([("prep", preprocessor(cols)),
                     ("model", make_estimator(model, params, seed))])


def fit_predict(model, params, cols, train, target, seed=42):
    """Fit scaler + model on `train`, predict `target`. Predictions clipped at 0."""
    pipe = make_pipeline(model, params, cols, seed)
    t0 = time.perf_counter()
    pipe.fit(train[cols], train["y"])
    t1 = time.perf_counter()
    raw = pipe.predict(target[cols])
    t2 = time.perf_counter()
    return np.maximum(raw, 0.0), raw, pipe, t1 - t0, t2 - t1


# ---------------------------------------------------------------- metrics
def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def signed(y, p):
    return float(np.mean(np.asarray(p) - np.asarray(y)))


# ---------------------------------------------------------------- data windows
def eligible(df):
    return df[df["eligible"]].copy()


def frozen_train(d):
    return d[(d["timestamp"] >= TRAIN_START) & (d["timestamp"] < VAL_START)]


def val_rows(d):
    return d[(d["timestamp"] >= VAL_START) & (d["timestamp"] < TEST_START)]


def test_rows(d):
    return d[d["timestamp"] >= TEST_START]


def month_start(month):
    return pd.Timestamp(2018, month, 1)


def train_window(d, scheme, month, n_fixed):
    """Training rows used to predict calendar month `month` of 2018.

    frozen    : 2017-12-08 .. 2018-05-31 for every month
    expanding : 2017-12-08 .. end of the previous month
    sliding   : the most recent `n_fixed` eligible rows before the month starts
                (same row count as the frozen training set)
    """
    if scheme == "frozen":
        return frozen_train(d)
    before = d[(d["timestamp"] >= TRAIN_START) & (d["timestamp"] < month_start(month))]
    if scheme == "expanding":
        return before
    if scheme == "sliding":
        return before.sort_values("timestamp").iloc[-n_fixed:]
    raise ValueError(scheme)
