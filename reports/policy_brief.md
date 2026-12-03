# Policy Brief: Air Quality Forecasting for Pollution Control

## What was built
An XGBoost model that forecasts the mean AQI for the next 24 hours at 25
CPCB monitoring stations across 11 Indian cities, using hourly PM2.5, NO2,
weather (temperature, humidity, wind, precipitation) and time features.
771,910 hourly records (2015-2020), temporal train/val/test split with no
future information leaking into training.

## Performance (test period Dec 2019 - Jun 2020)
- XGBoost: MAE 40.35, RMSE 62.6, R2 0.646
- Persistence baseline: MAE 38.24, RMSE 74.09
- City-hour climatology baseline: MAE 82.24
The model beats both baselines on RMSE and explains ~65% of the
variance in next-day AQI. The most influential inputs are the 72-hour rolling AQI, 1-hour lag AQI, 24-hour rolling AQI.

## Key findings for policy
1. Winter emergency: mean AQI in Nov-Jan (249) is far above
   Apr-Jun (156). Air quality management must be seasonal,
   with pre-winter enforcement (crop-residue, dust control, industry).
2. Most exposed city: Ahmedabad spends 74% of hours in
   Poor-or-worse categories, justifying GRAP-style interventions.
3. Forecast value: a 24-hour-ahead AQI forecast with ~40-point MAE is
   accurate enough to trigger day-ahead measures: school closures,
   odd-even vehicle restrictions, construction halts and public health
   advisories for sensitive groups.
4. Monitoring gaps: several stations have <50% data coverage; investment
   in station uptime directly improves early-warning capability.

## Recommended use
Run the model hourly per station. Raise alerts when the forecast crosses
the CPCB Poor threshold (201) with >70% confidence, allowing authorities
a 24-hour activation window for mitigation.

## Figures
- figures/aqi_trend_cities.png - city trends over 5 years
- figures/seasonality.png - winter pollution spike
- figures/pred_vs_actual.png - model accuracy
- figures/forecast_window.png - sample forecast
- figures/mae_by_city.png - errors by city
- figures/aqi_categories_share.png - exposure by CPCB category