"""Step 3: Feature engineering + model training.

Target: mean AQI over the next 24 hours for each station (gives pollution-
control authorities a day-ahead warning window).

Features per (station, hour):
  - AQI / PM2.5 / NO2 lags (1h, 3h, 6h, 12h, 24h, 48h, 168h)
  - rolling mean AQI (3h, 24h, 72h)
  - weather: temperature, humidity, wind speed, precipitation
  - calendar: cyclical hour / month, day-of-week
  - city one-hot + long-run station average AQI

Split: temporal, no shuffling (no leakage):
  train      < 2019-06-01
  validation 2019-06 .. 2019-11
  test       2019-12 .. 2020-06

Usage:  python scripts/03_train_model.py
Writes: models/xgb_aqi_model.joblib, reports/metrics.json,
        reports/test_predictions.csv
"""
from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "air_quality_weather.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

LAGS = [1, 3, 6, 12, 24, 48, 168]
ROLLS = [3, 24, 72]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["StationId", "Datetime"]).copy()

    for col in ["aqi", "pm25", "no2"]:
        for l in LAGS:
            df[f"{col}_lag{l}"] = df.groupby("StationId")[col].shift(l)
    for r in ROLLS:
        df[f"aqi_roll{r}"] = df.groupby("StationId")["aqi"].transform(
            lambda s: s.shift(1).rolling(r, min_periods=1).mean())

    df["hour"] = df.Datetime.dt.hour
    df["dow"] = df.Datetime.dt.day_of_week
    df["month"] = df.Datetime.dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.month / 12)

    # long-run station average computed on train period only would leak;
    # use expanding mean shifted by 1 instead
    df["station_avg_aqi"] = df.groupby("StationId")["aqi"].transform(
        lambda s: s.shift(1).expanding().mean())

    # Target: mean AQI over next 24 hours
    df["target"] = df.groupby("StationId")["aqi"].transform(
        lambda s: s[::-1].rolling(24, min_periods=12).mean()[::-1].shift(-23))

    df = df.dropna(subset=["target", "station_avg_aqi"])
    df = df.dropna(subset=[f"aqi_lag{l}" for l in LAGS])
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    num = (["temp", "rh", "wind", "precipitation", "station_avg_aqi",
            "hour_sin", "hour_cos", "month_sin", "month_cos", "dow"]
           + [f"aqi_lag{l}" for l in LAGS]
           + [f"pm25_lag{l}" for l in LAGS]
           + [f"no2_lag{l}" for l in LAGS]
           + [f"aqi_roll{r}" for r in ROLLS])
    num = [c for c in num if c in df.columns]
    dummies = pd.get_dummies(df["City"], prefix="city", dtype=float)
    X = pd.concat([df[num].reset_index(drop=True),
                   dummies.reset_index(drop=True)], axis=1)
    return X


def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:>12}  MAE {mae:6.2f}  RMSE {rmse:6.2f}  R2 {r2:5.3f}")
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 3)}


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = pd.read_csv(DATA, parse_dates=["Datetime"])
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.rename(columns={"city": "City"})
    df["City"] = df["City"].astype(str)
    df = add_features(df)
    print(f"Modelling rows: {len(df):,}")

    X = build_feature_matrix(df)
    y = df["target"].values
    print(f"Features: {X.shape[1]}")

    train_m = (df.Datetime < "2019-06-01").values
    val_m = ((df.Datetime >= "2019-06-01") & (df.Datetime < "2019-12-01")).values
    test_m = (df.Datetime >= "2019-12-01").values
    print(f"train {train_m.sum():,}  val {val_m.sum():,}  test {test_m.sum():,}")

    model = XGBRegressor(
        n_estimators=1500, learning_rate=0.03, max_depth=8,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        min_child_weight=5, random_state=42, n_jobs=-1,
        early_stopping_rounds=50,
    )
    model.fit(X[train_m], y[train_m],
              eval_set=[(X[val_m], y[val_m])], verbose=100)

    metrics = {}

    # Baseline 1: persistence (current AQI = next-24h forecast)
    metrics["persistence"] = evaluate("persistence",
                                      y[test_m], df["aqi"].values[test_m])

    # Baseline 2: city x hour climatology from train period
    tr = df[train_m]
    clim = tr.groupby(["City", "hour"])["target"].mean()
    keys = list(zip(df["City"][test_m], df["hour"][test_m]))
    default = tr["target"].mean()
    clim_pred = np.array([clim.get(k, default) for k in keys])
    metrics["climatology"] = evaluate("climatology", y[test_m], clim_pred)

    pred = model.predict(X[test_m])
    metrics["xgboost"] = evaluate("xgboost", y[test_m], pred)

    per_city = {}
    test_df = df[test_m].reset_index(drop=True)
    X_test = X[test_m].reset_index(drop=True)
    y_test = y[test_m]
    for city, idx in test_df.groupby("City").groups.items():
        i = np.asarray(list(idx))
        per_city[city] = {
            "MAE": round(mean_absolute_error(y_test[i], model.predict(X_test.iloc[i])), 2),
            "n": int(len(i)),
        }
    metrics["per_city_xgboost"] = per_city

    imp = (pd.Series(model.feature_importances_, index=X.columns)
           .sort_values(ascending=False).head(15))
    print("\nTop features:\n", imp.round(3).to_string())

    joblib.dump({"model": model, "feature_names": list(X.columns)},
                MODELS / "xgb_aqi_model.joblib")
    with open(REPORTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    out = pd.DataFrame({
        "Datetime": df.Datetime[test_m].values,
        "StationId": df.StationId[test_m].values,
        "City": df.City[test_m].values,
        "y_true": y[test_m], "y_pred": pred,
        "pm25": df.pm25[test_m].values, "no2": df.no2[test_m].values,
    })
    out.to_csv(REPORTS / "test_predictions.csv", index=False)
    print("\nModel -> models/xgb_aqi_model.joblib")
    print("Metrics -> reports/metrics.json")


if __name__ == "__main__":
    main()
