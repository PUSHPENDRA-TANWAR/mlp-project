# Air Quality Index Forecasting for Indian Cities

Forecast next-24-hour AQI at CPCB monitoring stations to support pollution
control policy (day-ahead alerts, GRAP-style interventions, health advisories).

**Dataset:** [Air Quality Data in India (Kaggle)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)
- hourly PM2.5, NO2 and AQI from 230 stations (2015-2020)
- 25 stations with the best data coverage, across 11 cities, selected for this study
- hourly weather (temperature, humidity, wind, precipitation) joined per city
  from the free Open-Meteo archive API

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Download data | `scripts/01_download_data.py` | `data/raw/` (kagglehub, no API key needed) |
| 2. Build dataset | `scripts/02_build_dataset.py` | `data/processed/air_quality_weather.csv` (777k rows) |
| 3. Train model | `scripts/03_train_model.py` | `models/xgb_aqi_model.joblib`, `reports/metrics.json` |
| 4. Reports | `scripts/04_report.py` | `reports/figures/*.png`, `reports/policy_brief.md` |

## Model

- **Target:** mean AQI over the next 24 hours (day-ahead warning window)
- **Features (45):** AQI/PM2.5/NO2 lags (1,3,6,12,24,48,168h), rolling AQI
  means (3/24/72h), weather variables, cyclical hour/month, day-of-week,
  expanding station average, city one-hot
- **Model:** XGBoost with early stopping on a validation set
- **Split:** strictly temporal (train < Jun 2019, val Jun-Nov 2019,
  test Dec 2019-Jun 2020) - no random shuffling, no leakage

## Results (test period Dec 2019 - Jun 2020)

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| City-hour climatology | 82.24 | 112.79 | -0.148 |
| Persistence (current AQI) | 38.24 | 74.09 | 0.505 |
| **XGBoost (this work)** | 40.35 | **62.60** | **0.646** |

The model clearly beats both baselines on RMSE and R2; on MAE it is within
2 points of persistence, which is expected for a 24h-mean target where the
current reading is a strong anchor. Top drivers: 72h rolling AQI, 1h lag AQI,
24h rolling AQI, city, seasonality.

## Setup and run

```powershell
pip install -r requirements.txt
python scripts/01_download_data.py
python scripts/02_build_dataset.py
python scripts/03_train_model.py
python scripts/04_report.py
```

Weather fetching (step 2) needs internet; it is cached in
`data/raw/weather_hourly.csv` after the first run.

## Policy highlights (details in `reports/policy_brief.md`)

- Winter (Nov-Jan) AQI is roughly double the summer level: enforcement must be
  seasonal and start before winter.
- The most exposed cities spend a large share of hours in CPCB "Poor"+ zones,
  justifying day-ahead interventions when the forecast crosses AQI 201.
- A 24h-ahead forecast with ~40-point MAE is accurate enough to trigger
  school closures, odd-even schemes and construction halts with a day's notice.

## Project layout

```
data/raw/                  source CSVs + cached weather
data/processed/           merged modelling dataset
scripts/                  01-04 pipeline scripts
models/xgb_aqi_model.joblib
reports/metrics.json      all evaluation numbers
reports/policy_brief.md   policy-facing summary
reports/figures/          6 charts
reports/test_predictions.csv
```
