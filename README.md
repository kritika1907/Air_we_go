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

## Model Performance 

| Model             | MAE  | RMSE | R²     | MAPE  |
|-------------------|------|------|--------|-------|
| Ridge Regression  | 7.09 | 9.00 | 0.8726 | 10.2% |
| Random Forest     | 6.71 | 8.69 | 0.8811 |  9.4% |
| XGBoost (GBM)     | 6.05 | 7.84 | 0.9033 |  8.5% |

