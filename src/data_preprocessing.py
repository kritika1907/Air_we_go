"""
data_preprocessing.py
======================
Loads and normalises the raw AQI CSV.

Changes vs original
--------------------
- Coerces numeric columns to float so downstream code never receives
  object-dtype columns that would cause silent NaN bugs.
- Fills missing lat/lon with city-level means (important for the new
  geographic features in feature_engineering.py).
- No other logic changes — the public API (load_data) is identical.
"""
import pandas as pd

_NUMERIC_COLS = [
    "aqi", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3",
    "Temperature", "Humidity", "Wind_Speed", "lat", "lon",
]


def load_data(path: str) -> pd.DataFrame:
    """
    Read the global AQI CSV and return a clean, sorted DataFrame.

    Parameters
    ----------
    path : str  — absolute or relative path to global_aqi.csv

    Returns
    -------
    pd.DataFrame with lower-cased column names, parsed dates, and
    numeric columns cast to float64.
    """
    df = pd.read_csv(path)

    # ── Normalise column names ────────────────────────────────────────────────
    rename = {
        "Date":        "date",
        "City":        "city",
        "Country":     "country",
        "Latitude":    "lat",
        "Longitude":   "lon",
        "AQI":         "aqi",
        "AQI_Category":"aqi_category",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # ── Parse dates ──────────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"])

    # ── Coerce numeric columns ────────────────────────────────────────────────
    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Fill missing lat/lon with city-level means ────────────────────────────
    for geo in ("lat", "lon"):
        if geo in df.columns:
            city_geo = df.groupby("city")[geo].transform("mean")
            df[geo]  = df[geo].fillna(city_geo)

    # ── Sort and reset ────────────────────────────────────────────────────────
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    df = df.dropna(subset=["aqi"])
    return df
