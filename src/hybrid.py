"""Hybrid model: linear time/market component (extrapolates) + LightGBM lane component."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from features import build

T0 = pd.Timestamp("2025-01-01")


DAILY_MI = None  # pd.Series indexed by date: daily mean market_index across all known data


def time_frame(df, use_trend=True, use_qe=True, use_mi=True, mi_hl=None, use_qs=False):
    T = pd.DataFrame(index=df.index)
    if mi_hl:
        ew = DAILY_MI.ewm(halflife=mi_hl).mean()
        T["mi_ewm"] = df["date"].map(ew).values
    if use_qs:
        T["qs"] = df["quote_signal"]
    if use_mi:
        T["mi"] = df["market_index"]
    if use_trend:
        T["t"] = (df["date"] - T0).dt.days / 365.0
    if use_qe:
        qe = (df["date"].dt.month % 3 == 0).astype(float)
        T["qe_ramp"] = qe * df["date"].dt.day / df["date"].dt.days_in_month
    for k in range(1, 7):
        T[f"dow{k}"] = (df["date"].dt.dayofweek == k).astype(float)
    return T


STATIC = ["distance", "log_distance", "equipment", "weight", "pickup_lat", "pickup_lon",
          "delivery_lat", "delivery_lon", "d_lat", "d_lon", "circuity"]


class Hybrid:
    def __init__(self, n_estimators=600, extra_gbm=(), iters=3, **tf):
        self.n_estimators = n_estimators
        self.extra = list(extra_gbm)
        self.iters = iters
        self.tf = tf

    def _gbm(self):
        return lgb.LGBMRegressor(objective="l2", learning_rate=0.03, n_estimators=self.n_estimators,
                                 num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.9, reg_lambda=1.0, verbose=-1)

    def _gx(self, df):
        X = build(df, True)
        return X[STATIC + self.extra]

    def fit(self, df, y):
        G = self._gx(df)
        T = time_frame(df, **self.tf).values
        T1 = np.column_stack([np.ones(len(T)), T])
        lin = np.zeros(len(df))
        y = np.asarray(y)
        for _ in range(self.iters):
            # out-of-fold GBM so the linear step is not fit against overfit residuals
            oof = np.zeros(len(df))
            for a, b in KFold(5, shuffle=True, random_state=0).split(G):
                m = self._gbm().fit(G.iloc[a], y[a] - lin[a], categorical_feature=["equipment"])
                oof[b] = m.predict(G.iloc[b])
            self.coef, *_ = np.linalg.lstsq(T1, y - oof, rcond=None)
            lin = T1 @ self.coef
        self.gbm = self._gbm().fit(G, y - lin, categorical_feature=["equipment"])
        self.cols = list(time_frame(df.iloc[:2], **self.tf).columns)
        return self

    def time_part(self, df):
        T = time_frame(df, **self.tf).values
        return np.column_stack([np.ones(len(T)), T]) @ self.coef

    def predict(self, df):
        return self.gbm.predict(self._gx(df)) + self.time_part(df)
