"""
evaluate.py
===========
Computes MAE, RMSE, R², and MAPE for any trained model.

Changes vs original
--------------------
- Added MAPE (Mean Absolute Percentage Error) — the metric domain experts
  quote most often for AQI forecasting.
- Clips y_true at 1.0 before computing MAPE to avoid division-by-zero on
  any near-zero AQI readings.
- Added 'Eval Protocol' field so the dashboard can display how the model
  was evaluated (cross-city holdout by default).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "",
    scaler=None,
    eval_protocol: str = "Cross-city holdout (6 unseen cities)"
) -> dict:
    """
    Evaluate a regression model and return a metrics dictionary.

    Parameters
    ----------
    model        : fitted sklearn estimator
    X_test       : feature DataFrame (unscaled)
    y_test       : true AQI values
    model_name   : label shown in the dashboard
    scaler       : if provided, X_test is scaled before prediction
    eval_protocol: human-readable description of the test set construction

    Returns
    -------
    dict with keys: Model, MAE, RMSE, R2 Score, MAPE (%), Eval Protocol
    """
    X = X_test.copy()
    if scaler is not None:
        X = pd.DataFrame(
            scaler.transform(X), columns=X_test.columns, index=X_test.index
        )

    preds   = model.predict(X)
    y_arr   = np.asarray(y_test, dtype=float)
    p_arr   = np.asarray(preds,  dtype=float)
    mape    = float(np.mean(np.abs((y_arr - p_arr) / y_arr.clip(min=1.0))) * 100)

    return {
        "Model":         model_name,
        "MAE":           round(float(mean_absolute_error(y_arr, p_arr)), 2),
        "RMSE":          round(float(np.sqrt(mean_squared_error(y_arr, p_arr))), 2),
        "R2 Score":      round(float(r2_score(y_arr, p_arr)), 4),
        "MAPE (%)":      round(mape, 2),
        "Eval Protocol": eval_protocol,
    }
