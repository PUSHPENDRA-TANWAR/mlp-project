"""Step 2: Build the modelling dataset.

Selects the 25 best-coverage monitoring stations (20+ as per the practical
brief), extracts hourly PM2.5 / NO2 / AQI, fetches hourly weather
(temperature, humidity, wind speed, precipitation) for each station's city
from the free Open-Meteo archive API, merges everything on
(station, datetime) and writes data/processed/air_quality_weather.csv.

Usage:  python scripts/02_build_dataset.py
"""
from pathlib import Path
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# 25 stations with >50% PM2.5, NO2 and AQI coverage, across 11 Indian cities.
STATIONS = [
    "UP012", "UP014", "UP016",          # Lucknow
    "TN001", "TN003", "TN004",          # Chennai
    "KA003", "KA009",                   # Bengaluru
    "TG001", "TG003", "TG004", "TG005", "TG006",  # Hyderabad
    "DL002", "DL007", "DL013", "DL021", "DL031",  # Delhi
    "HR014",                             # Gurugram
    "GJ001",                             # Ahmedabad
    "BR007",                             # Patna
    "RJ004", "RJ005",                    # Jaipur
    "AP005",                             # Visakhapatnam
    "PB001",                             # Amritsar
]

CITY_COORDS = {
    "Lucknow": (26.85, 80.95), "Chennai": (13.08, 80.27),
    "Bengaluru": (12.97, 77.59), "Hyderabad": (17.39, 78.49),
    "Delhi": (28.61, 77.21), "Gurugram": (28.46, 77.03),
    "Ahmedabad": (23.03, 72.58), "Patna": (25.59, 85.14),
    "Jaipur": (26.91, 75.79), "Visakhapatnam": (17.69, 83.22),
    "Amritsar": (31.63, 74.87),
}

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m",
                "wind_speed_10m", "precipitation"]


def load_pollution() -> pd.DataFrame:
    cols = ["StationId", "Datetime", "PM2.5", "NO2", "AQI", "AQI_Bucket"]
    df = pd.read_csv(RAW / "station_hour.csv", usecols=cols,
                     parse_dates=["Datetime"])
    df = df[df["StationId"].isin(STATIONS)].copy()
    # Keep one row per station-hour (a few duplicate timestamps exist)
    df = df.groupby(["StationId", "Datetime"], as_index=False).mean(numeric_only=True)
    df = df.rename(columns={"PM2.5": "pm25", "NO2": "no2", "AQI": "aqi"})
    print(f"Pollution rows: {len(df):,}  stations: {df.StationId.nunique()}")
    return df


def fetch_weather(city: str, lat: float, lon: float,
                  start: str, end: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "Asia/Kolkata",
    }
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    df = df.rename(columns={"time": "Datetime"})
    df["city"] = city
    return df


def fetch_all_weather(cities, start, end) -> pd.DataFrame:
    frames = []
    for city in cities:
        lat, lon = CITY_COORDS[city]
        for attempt in range(3):
            try:
                w = fetch_weather(city, lat, lon, start, end)
                frames.append(w)
                print(f"  weather {city}: {len(w):,} rows")
                break
            except Exception as e:
                print(f"  retry {city} ({attempt + 1}): {e}")
                time.sleep(5)
        else:
            raise RuntimeError(f"Weather fetch failed for {city}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    weather_path = RAW / "weather_hourly.csv"

    stations = pd.read_csv(RAW / "stations.csv")
    city_of = stations.set_index("StationId")["City"].to_dict()

    pol = load_pollution()
    start = pol.Datetime.min().strftime("%Y-%m-%d")
    end = pol.Datetime.max().strftime("%Y-%m-%d")
    cities = sorted({city_of[s] for s in STATIONS})
    print(f"Period: {start} .. {end}   cities: {cities}")

    if weather_path.exists():
        weather = pd.read_csv(weather_path, parse_dates=["Datetime"])
        print("Using cached weather file")
    else:
        print("Fetching hourly weather from Open-Meteo (free, no key)...")
        weather = fetch_all_weather(cities, start, end)
        weather.to_csv(weather_path, index=False)

    pol["city"] = pol["StationId"].map(city_of)
    df = pol.merge(
        weather,
        left_on=["city", "Datetime"], right_on=["city", "Datetime"],
        how="left",
    )

    # Add station metadata
    meta = stations.set_index("StationId")[["StationName", "City", "State"]]
    df = df.join(meta, on="StationId")

    df = df.rename(columns={
        "temperature_2m": "temp", "relative_humidity_2m": "rh",
        "wind_speed_10m": "wind", "City": "city"})
    df = df.drop(columns=["AQI_Bucket"], errors="ignore")
    df = df.dropna(subset=["aqi"])

    out = PROC / "air_quality_weather.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    print(df.head().to_string())
    print("\nMissing weather rows:", df[["temp", "rh", "wind"]].isna().all(axis=1).sum())


if __name__ == "__main__":
    main()
