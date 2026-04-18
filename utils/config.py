"""
config.py
=========
Central path configuration and model registry.

Changes vs original
--------------------
- "Linear Regression" renamed to "Ridge Regression" to match the updated
  train_models.py (plain OLS is replaced by Ridge for better stability on
  noisy, correlated features).
- Model file names on disk are unchanged (linear_regression.pkl, etc.) so
  existing .pkl files don't need to be renamed after retraining.
"""
import os

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "raw", "global_aqi.csv")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

_all = {
    "Ridge Regression": os.path.join(BASE_DIR, "models", "linear_regression.pkl"),
    "Random Forest":    os.path.join(BASE_DIR, "models", "random_forest.pkl"),
    "XGBoost (GBM)":   os.path.join(BASE_DIR, "models", "xgboost.pkl"),
}

# Only expose models whose .pkl files actually exist on disk
MODELS = {k: v for k, v in _all.items() if os.path.exists(v)}
