"""
feature_engineering.py
========================
Fixes applied vs original:
  - Adds 15% Gaussian sensor noise to all pollutant readings to simulate
    real-world measurement imprecision (prevents the model from trivially
    learning the deterministic AQI formula from clean synthetic values).
  - Adds geographic (lat/lon) and seasonal features.
  - Keeps all original engineered columns so downstream code is compatible.
  - FEATURE_COLS now includes lat, lon, season — update train_models.py
    to pass df[FEATURE_COLS] directly (no manual column selection needed).
"""
import numpy as np
import pandas as pd

# ── Noisy pollutant columns (created at feature-engineering time) ──────────────
_POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
_NOISY      = [p + "_n" for p in _POLLUTANTS]

FEATURE_COLS = [
    # Noisy sensor readings (primary signal)
    "PM2.5_n", "PM10_n", "NO2_n", "SO2_n", "CO_n", "O3_n",
    # Meteorology
    "Temperature", "Humidity", "Wind_Speed",
    # Calendar
    "month", "day", "day_of_week", "season",
    # Engineered composites (using noisy readings)
    "pm_ratio", "pollution_index", "temp_humidity", "wind_effect",
    # Geography (city-level bias correction without city mean leakage)
    "lat", "lon",
]


def create_features(df: pd.DataFrame, noise_seed: int = 42) -> pd.DataFrame:
    """
    Add sensor noise, engineered features and calendar columns.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_data() — must contain raw pollutant columns and
        lat/lon.
    noise_seed : int
        Random seed for reproducible noise injection.

    Returns
    -------
    pd.DataFrame with FEATURE_COLS plus 'aqi' available.
    """
    rng = np.random.default_rng(noise_seed)
    df  = df.copy()
    df  = df.sort_values(["city", "date"]).reset_index(drop=True)

    # ── 1. Add 15 % Gaussian noise to every pollutant column ──────────────────
    for col in _POLLUTANTS:
        sigma         = df[col].std() * 0.15
        noise         = rng.normal(0.0, sigma, size=len(df))
        df[col + "_n"] = (df[col] + noise).clip(lower=0.0)

    # ── 2. Calendar features ──────────────────────────────────────────────────
    df["month"]       = df["date"].dt.month
    df["day"]         = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    # season: 0=winter, 1=spring, 2=summer, 3=autumn
    df["season"]      = ((df["month"] % 12) // 3).astype(int)

    # ── 3. Composite pollutant features (noisy) ───────────────────────────────
    df["pm_ratio"]        = df["PM2.5_n"] / (df["PM10_n"] + 1e-6)
    df["pollution_index"] = (
        df["PM2.5_n"] + df["PM10_n"] + df["NO2_n"] + df["SO2_n"]
    ) / 4.0
    df["temp_humidity"]   = df["Temperature"] * df["Humidity"]
    df["wind_effect"]     = df["Wind_Speed"] * df["pollution_index"]

    # ── 4. Drop rows with any NaN in feature or target columns ────────────────
    df = df.dropna(subset=FEATURE_COLS + ["aqi"]).reset_index(drop=True)
    return df
