"""
generate_sample_data.py
=======================
Generates a realistic synthetic daily weather dataset for testing.
Run this script once to create ``data/raw/sample_weather.csv``.

Usage:
    python data/raw/generate_sample_data.py
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure repo root is on path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def generate_weather_data(
    start: str = "2018-01-01",
    end: str = "2024-12-31",
    city: str = "MetroCity",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic synthetic daily weather data.

    The simulation includes:
    - Seasonal temperature sinusoid with realistic noise
    - Correlated humidity (inversely with temperature in summer)
    - Wind speed with weekly pattern
    - Gamma-distributed rainfall
    - Atmospheric pressure with random walk
    - Visibility correlated with rainfall

    Args:
        start: Start date string (YYYY-MM-DD).
        end: End date string (YYYY-MM-DD).
        city: City name label.
        seed: NumPy random seed for reproducibility.

    Returns:
        Cleaned DataFrame ready for analysis.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    n = len(dates)

    # --- Temperature (°C) ---
    # Long-term gentle warming trend (+0.03°C/year)
    years_elapsed = (dates - dates[0]).days.to_numpy() / 365.25
    trend = 0.03 * years_elapsed

    # Seasonal component: peaks in July (~38°C), troughs in Jan (~8°C)
    day_of_year = dates.dayofyear.to_numpy()
    seasonal = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    base_temp = 23.0

    daily_noise = rng.normal(0, 2.0, n)
    temp_avg = base_temp + trend + seasonal + daily_noise

    # Min / Max around avg
    diurnal_range = rng.gamma(shape=2, scale=3, size=n) + 4
    temp_max = temp_avg + diurnal_range / 2
    temp_min = temp_avg - diurnal_range / 2

    # --- Humidity (%) ---
    # Higher in monsoon (June-Sep), inversely correlated with temperature
    humidity = (
        60
        + 20 * np.sin(2 * np.pi * (day_of_year - 170) / 365)
        - 0.3 * (temp_avg - base_temp)
        + rng.normal(0, 6, n)
    ).clip(10, 100)

    # --- Wind Speed (km/h) ---
    wind_base = 15 + 8 * np.sin(2 * np.pi * (day_of_year - 30) / 365)
    wind_speed = (wind_base + rng.exponential(5, n)).clip(0, 80)

    # --- Atmospheric Pressure (hPa) ---
    pressure_walk = np.cumsum(rng.normal(0, 0.3, n))
    pressure = (1013.0 + pressure_walk - pressure_walk.mean()).clip(990, 1040)

    # --- Rainfall (mm) ---
    rain_prob = 0.25 + 0.25 * np.sin(2 * np.pi * (day_of_year - 170) / 365)
    rain_mask = rng.random(n) < rain_prob
    rainfall = np.where(
        rain_mask,
        rng.gamma(shape=1.5, scale=8, size=n),
        0.0,
    )

    # --- Visibility (km) ---
    visibility = (
        12.0
        - 0.04 * humidity
        - 0.1 * rainfall
        + rng.normal(0, 1.5, n)
    ).clip(0.5, 20.0)

    # --- Weather Conditions (categorical) ---
    conditions = []
    for i in range(n):
        if rainfall[i] > 15:
            conditions.append("Heavy Rain")
        elif rainfall[i] > 2:
            conditions.append("Rain")
        elif humidity[i] > 85:
            conditions.append("Cloudy")
        elif temp_avg[i] > 35:
            conditions.append("Hot & Sunny")
        elif temp_avg[i] < 10:
            conditions.append("Cold")
        else:
            conditions.append("Clear")

    # --- Introduce realistic missing values (~2%) ---
    for arr in [temp_avg, humidity, wind_speed, pressure, rainfall, visibility]:
        missing_idx = rng.choice(n, size=int(n * 0.02), replace=False)
        arr[missing_idx] = np.nan  # type: ignore[index]

    df = pd.DataFrame({
        "date": dates,
        "meantemp": np.round(temp_avg, 2),
        "maxtemp": np.round(temp_max, 2),
        "mintemp": np.round(temp_min, 2),
        "humidity": np.round(humidity, 1),
        "wind_speed": np.round(wind_speed, 1),
        "meanpressure": np.round(pressure, 1),
        "rainfall": np.round(rainfall, 2),
        "visibility": np.round(visibility, 1),
        "conditions": conditions,
        "city": city,
    })

    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent
    out_path = out_dir / "sample_weather.csv"

    print("Generating synthetic weather dataset...")
    df = generate_weather_data()
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved {len(df):,} rows -> {out_path}")
    print(df.describe().to_string())
