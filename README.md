# Freight Rate Prediction Challenge

Predicts truckload `posted_rate` for 12,000 validation loads (Nov–Dec 2025) and a fixed December lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb).

## Run

```bash
python -m pip install -r requirements.txt
cd src && python train_predict.py ..
cd .. && python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`train_predict.py` writes `validation_predictions.csv` and fills `data/december_chart_inputs.csv`; the scorer then creates `scorer_results/candidate_december.png`.

## Data issues handled

- **Mixed date formats:** train uses `YYYY-MM-DD`, validation uses `DD-MM-YYYY`.
- **Unseen cities:** 8 validation cities never appear in training, so the model uses coordinates, distance and route circuity instead of city IDs.
- **Corrupted labels:** ~1.4% of training rates sit in separate clusters far outside the main $/mile band; rows outside $1.30–3.60/mile are dropped.
- **Missing values:** `market_index` is a daily market variable, so gaps are filled with that day's mean; missing weights are left to LightGBM.

## Model

Log-rate hybrid, fit by alternating (backfitting) with out-of-fold residuals:

- **LightGBM lane component:** distance, equipment, weight, coordinates, circuity, `quote_signal`.
- **Linear time component:** `market_index`, a yearly trend, a quarter-end ramp and day of week. It is linear so it can extrapolate past October, which tree models can't.

Findings:
- `market_index` on its own made forecasts worse. It only helps once a yearly upward trend is modeled alongside it.
- Rates climb through each quarter-end month (Mar, Jun, Sep), ending ~3–4% higher on the last day.

Time-based holdout (train Jan–Aug, test Sep–Oct): **MAPE ≈ 1.6%, MAE ≈ $36** on clean loads.

## December chart

The inputs file has no market data, so each day uses that day's mean `market_index` and `quote_signal` from `validation.csv`. Predictions range $822–868, consistent with historical Dry Van loads on this lane ($758–934). The trend is fitted on a single year, so extrapolating it is the least certain part.
