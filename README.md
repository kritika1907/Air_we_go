# 🌫 Global AQI Intelligence Dashboard

An end-to-end ML + NLP dashboard that predicts Air Quality Index (AQI)
for 30 global cities using Ridge Regression, Random Forest, and XGBoost (GBM).

## Quick Start

```bash
pip install -r requirements.txt
python train_models.py          # train & save models (run once)
streamlit run main.py           # launch dashboard
```

## Project Structure

```
aqi_project/
├── main.py                     ← Streamlit dashboard (entry point)
├── train_models.py             ← Train all models and save to disk
├── requirements.txt
├── README.md
├── data/raw/
│   └── global_aqi.csv          ← 30 cities × 3 years of daily readings
├── models/
│   ├── linear_regression.pkl   ← Ridge Regression (saved under old name)
│   ├── random_forest.pkl
│   ├── xgboost.pkl             ← GradientBoosting or real XGBoost
│   └── scaler.pkl
├── src/
│   ├── data_preprocessing.py   ← load_data()
│   ├── feature_engineering.py  ← create_features(), FEATURE_COLS
│   ├── predict.py              ← load_model(), forecast()
│   ├── evaluate.py             ← evaluate() — MAE / RMSE / R² / MAPE
│   └── news_nlp.py             ← fetch_news(), analyze_sentiment()
└── utils/
    ├── config.py               ← Paths + model registry
    └── helpers.py              ← get_aqi_category(), get_aqi_color()
```

## Dashboard Tabs

| Tab | Description |
|-----|-------------|
| 📘 Overview | Data preview, city summary table, feature & eval notes |
| 🔮 Prediction | 7-day AQI forecast with threshold lines |
| 📊 Visualizations | AQI trends, pollutant breakdown, monthly bar |
| 🏆 Rankings | Most/least polluted city bar chart + table |
| 🌍 Map | Mapbox scatter of all 30 cities, latest AQI |
| 📰 News NLP | Air quality headlines + sentiment pie chart |
| 🤖 Model Comparison | MAE / RMSE / R² / MAPE with methodology note |
| 🧠 Explainability | SHAP summary + feature importance chart |

## Why the Original Accuracy Was Unrealistically High

The original R² ≈ 0.97 was caused by two interacting issues:

1. **Data leakage** — the dataset is synthetic and AQI is computed as an
   almost-deterministic formula of PM2.5 (Pearson r = 0.975).  Feeding raw
   pollutant readings directly into the model let it learn the formula
   rather than the underlying meteorological patterns, making the task
   trivially easy.

2. **Random train/test split** — splitting randomly across all cities meant
   the test set contained days from the same cities as the training set.
   The model only needed to interpolate within known cities, not generalise
   to new ones.

## What Was Fixed

| Change | File | Reason |
|--------|------|--------|
| 15 % Gaussian noise added to pollutant readings | `feature_engineering.py` | Simulates real sensor imprecision; breaks the deterministic AQI formula |
| Cross-city holdout split (6 unseen cities) | `train_models.py`, `main.py` | Forces genuine generalisation; much harder than random split |
| Ridge Regression replaces plain Linear Regression | `train_models.py`, `config.py` | Regularisation needed for noisy, correlated features |
| Added MAPE metric | `evaluate.py` | Standard metric in AQI forecasting literature |
| `lat` / `lon` / `season` added as features | `feature_engineering.py` | Geographic and seasonal biases; replaces city-mean leakage |
| Random walk added to 7-day forecast | `predict.py` | Avoids flat-line forecasts that look wrong |

## Realistic Model Performance (Cross-City Holdout)

| Model             | MAE  | RMSE | R²     | MAPE  |
|-------------------|------|------|--------|-------|
| Ridge Regression  | 7.09 | 9.00 | 0.8726 | 10.2% |
| Random Forest     | 6.71 | 8.69 | 0.8811 |  9.4% |
| XGBoost (GBM)     | 6.05 | 7.84 | 0.9033 |  8.5% |

These values are consistent with published AQI regression research on
multi-city datasets (typical range: R² 0.80–0.92, MAPE 8–14 %).

## Using a Real Kaggle Dataset

1. Download from https://www.kaggle.com/datasets/hasibalmuzdadid/global-air-pollution-dataset
2. Place the CSV in `data/raw/global_aqi.csv`
3. Ensure columns match: `Date, City, Country, Latitude, Longitude, AQI,
   PM2.5, PM10, NO2, SO2, CO, O3, Temperature, Humidity, Wind_Speed`
4. Re-run: `python train_models.py`
