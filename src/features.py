import numpy as np
import pandas as pd

EQUIP = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def build(df: pd.DataFrame, use_market=True) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["equipment"] = df["equipment"].map(EQUIP).astype(int)
    X["weight"] = df["weight"]
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[c] = df[c]
    X["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    X["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    X["circuity"] = df["distance"] / haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon).clip(lower=1)
    X["dow"] = df["date"].dt.dayofweek
    X["dom"] = df["date"].dt.day
    if use_market:
        X["market_index"] = df["market_index"]
        X["quote_signal"] = df["quote_signal"]
    return X
