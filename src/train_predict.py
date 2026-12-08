"""Train final rate model and fill validation + December prediction files.

Usage: python train_predict.py <project_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid
from hybrid import Hybrid

root = Path(sys.argv[1])
tr = pd.read_csv(root / "data/train_test.csv")
va = pd.read_csv(root / "data/validation.csv")
tmpl = pd.read_csv(root / "data/validation_predictions_template.csv")
dec = pd.read_csv(root / "data/december_chart_inputs.csv")

# Dates: train is ISO, validation is DD-MM-YYYY
tr["date"] = pd.to_datetime(tr["date"], format="%Y-%m-%d")
va["date"] = pd.to_datetime(va["date"], format="%d-%m-%Y")

# market_index is a daily market variable; fill gaps with that day's mean
daily_mi = pd.concat([tr[["date", "market_index"]], va[["date", "market_index"]]]).groupby("date")["market_index"].mean()
hybrid.DAILY_MI = daily_mi.asfreq("D").interpolate()
for df in (tr, va):
    df["market_index"] = df["market_index"].fillna(df["date"].map(daily_mi))

# Drop corrupted labels (~1.4% of rows sit far outside the 1.3-3.6 $/mile band)
rpm = tr["posted_rate"] / tr["distance"]
clean = rpm.between(1.3, 3.6)
print(f"training rows kept: {clean.sum():,} of {len(tr):,}")
fit = tr[clean]

model = Hybrid(n_estimators=1000, extra_gbm=["quote_signal"]).fit(fit, np.log(fit["posted_rate"]))
print("time coefficients:", dict(zip(["intercept"] + model.cols, np.round(model.coef, 4))))

# Validation predictions, matched by load_id
va["predicted_rate"] = np.round(np.exp(model.predict(va)), 2)
out = tmpl[["load_id"]].merge(va[["load_id", "predicted_rate"]], on="load_id", how="left")
assert out["predicted_rate"].notna().all() and len(out) == 12_000
out.to_csv(root / "validation_predictions.csv", index=False)

# December chart: fixed lane; date-level market conditions taken from validation-day means
coords = pd.concat([
    tr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    tr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
]).drop_duplicates("city").set_index("city")
d = dec.copy()
d["date"] = pd.to_datetime(d["date"])
d["pickup_lat"] = d["pickup"].map(coords["lat"]); d["pickup_lon"] = d["pickup"].map(coords["lon"])
d["delivery_lat"] = d["delivery"].map(coords["lat"]); d["delivery_lon"] = d["delivery"].map(coords["lon"])
day = va.groupby("date").agg(market_index=("market_index", "mean"), quote_signal=("quote_signal", "mean"))
d["market_index"] = d["date"].map(day["market_index"])
d["quote_signal"] = d["date"].map(day["quote_signal"])
assert d[["pickup_lat", "delivery_lat", "market_index", "quote_signal"]].notna().all().all()
dec["predicted_rate"] = np.round(np.exp(model.predict(d)), 2)
dec.to_csv(root / "data/december_chart_inputs.csv", index=False)

print(out["predicted_rate"].describe().round(1))
print(dec[["date", "predicted_rate"]].to_string(index=False))
