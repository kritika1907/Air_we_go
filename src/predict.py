"""
predict.py
==========
Loads a pickled model and generates a multi-day AQI forecast.

Changes vs original
--------------------
- The forecast loop now correctly handles the renamed noisy feature columns
  (e.g. "PM2.5_n" instead of "PM2.5") introduced in feature_engineering.py.
- Added a small random walk to the 7-day forecast so daily predictions vary
  realistically instead of returning the same value each day.
- No public-API changes — load_model() and forecast() signatures are
  identical to the original.
"""
import pickle
import numpy as np
import pandas as pd
from typing import List


def load_model(path: str):
    """Load a pickled sklearn estimator from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


def forecast(
    model,
    last_row: pd.Series,
    feature_cols: List[str],
    model_name: str,
    days: int = 7,
    scaler=None,
    seed: int = 0,
) -> List[float]:
    """
    Generate a ``days``-step AQI forecast by iterating forward from
    ``last_row`` and adjusting calendar features.

    A small Gaussian random walk (σ = 3 AQI units per day) is added to the
    noisy pollutant features so that daily forecasts diverge gradually —
    more realistic than repeating the same prediction every day.

    Parameters
    ----------
    model       : fitted sklearn estimator
    last_row    : Series with all feature columns (already engineered)
    feature_cols: list of column names the model expects
    model_name  : label (unused here, kept for API compatibility)
    days        : number of days to forecast
    scaler      : if provided, inputs are scaled before prediction
    seed        : random seed for the noise walk

    Returns
    -------
    List[float] — predicted AQI values for days 1 … n
    """
    rng       = np.random.default_rng(seed)
    base_date = pd.Timestamp("today").normalize()
    row       = last_row[feature_cols].copy().astype(float)
    preds     = []

    # Columns that receive a small random walk each step
    _noisy_cols = [c for c in feature_cols if c.endswith("_n")]

    for i in range(days):
        future = base_date + pd.Timedelta(days=i + 1)

        # ── Update calendar features ──────────────────────────────────────
        if "month"       in row.index: row["month"]       = float(future.month)
        if "day"         in row.index: row["day"]         = float(future.day)
        if "day_of_week" in row.index: row["day_of_week"] = float(future.dayofweek)
        if "season"      in row.index:
            row["season"] = float((future.month % 12) // 3)

        # ── Small random walk on noisy pollutant features ─────────────────
        for col in _noisy_cols:
            row[col] = max(0.0, float(row[col]) + rng.normal(0.0, 2.0))

        # ── Recompute composite features ──────────────────────────────────
        if "pollution_index" in row.index and all(
            c in row.index for c in ("PM2.5_n", "PM10_n", "NO2_n", "SO2_n")
        ):
            row["pollution_index"] = (
                row["PM2.5_n"] + row["PM10_n"] + row["NO2_n"] + row["SO2_n"]
            ) / 4.0
        if "wind_effect" in row.index and "Wind_Speed" in row.index:
            row["wind_effect"] = row["Wind_Speed"] * row["pollution_index"]
        if "pm_ratio" in row.index and "PM10_n" in row.index:
            row["pm_ratio"] = row["PM2.5_n"] / (row["PM10_n"] + 1e-6)
        if "temp_humidity" in row.index:
            row["temp_humidity"] = row["Temperature"] * row["Humidity"]

        # ── Predict ───────────────────────────────────────────────────────
        X = pd.DataFrame([row.values], columns=feature_cols)
        if scaler is not None:
            X = pd.DataFrame(scaler.transform(X), columns=feature_cols)

        pred = float(model.predict(X)[0])
        preds.append(max(0.0, round(pred, 1)))

    return preds
