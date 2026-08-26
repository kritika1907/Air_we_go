"""
🌫 Global AQI Intelligence Dashboard
=====================================
Run:  streamlit run main.py

Changes vs original
--------------------
1. Train/test split changed from random 80/20 to **cross-city holdout**:
   6 geographically diverse cities are reserved as the test set, forcing
   the model to generalise to unseen locations.

2. Model comparison tab now shows MAE, RMSE, R², and MAPE, plus a note
   explaining the evaluation methodology so results are not misleading.

3. Model labels updated: "Linear Regression" → "Ridge Regression" to
   reflect the actual estimator used in train_models.py.

4. feature_engineering.create_features() now adds sensor noise, so the
   FEATURE_COLS list has changed — the dashboard uses the canonical list
   imported from feature_engineering.py.

5. No other UI/UX changes.  All tab layouts, chart styles, and sidebar
   controls are identical to the original.
"""
import os, sys, pickle
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing  import load_data
from src.feature_engineering import create_features, FEATURE_COLS
from src.predict              import load_model, forecast
from src.news_nlp             import fetch_news, analyze_sentiment
from src.evaluate             import evaluate
from utils.config             import DATA_PATH, MODELS, SCALER_PATH
from utils.helpers            import get_aqi_category, get_aqi_color

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AQI Dashboard", layout="wide", page_icon="🌫")

st.markdown("""
<style>
/* KPI Cards */
.metric-card {
    height: 190px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;

    padding: 20px;
    border-radius: 18px;
    background: linear-gradient(145deg, #1c1f26, #11131a);

    text-align: center;
    box-shadow: 0px 6px 25px rgba(0,0,0,0.5);
    transition: transform 0.2s ease-in-out;

    color: white;   /* 🔥 force all text white */
}

/* Title */
.metric-card h3 {
    font-size: 15px;
    color: #d1d5db;   /* light gray for contrast */
    margin-bottom: 8px;
}

/* Main number */
.metric-card h1 {
    font-size: 42px;
    margin: 0;
    color: white;   /* 🔥 */
}

/* Category text */
.metric-card h2 {
    font-size: 20px;
    margin: 0;
    line-height: 1.3;
    max-width: 140px;
    word-wrap: break-word;
    color: white;   /* 🔥 */
}

</style>
""", unsafe_allow_html=True)

# ── Cities held out for testing (never seen during training) ──────────────────
TEST_CITIES = {"Tokyo", "Paris", "Lagos", "Mexico City", "Moscow", "Nairobi"}

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_data
def get_data():
    raw  = load_data(DATA_PATH)
    feat = create_features(raw.copy())
    return raw, feat

@st.cache_resource
def get_scaler():
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            return pickle.load(f)
    return None

@st.cache_resource
def get_model(path):
    return load_model(path)

df_raw, df_feat = get_data()
scaler = get_scaler()

# ── Cross-city train/test split ───────────────────────────────────────────────
train_mask = ~df_feat["city"].isin(TEST_CITIES)
X_train = df_feat.loc[train_mask,  FEATURE_COLS]
y_train = df_feat.loc[train_mask,  "aqi"]
X_test  = df_feat.loc[~train_mask, FEATURE_COLS]
y_test  = df_feat.loc[~train_mask, "aqi"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🌍 AQI Dashboard")
st.sidebar.markdown("---")
city       = st.sidebar.selectbox("🏙️ Select City",  sorted(df_raw["city"].unique()))
model_name = st.sidebar.selectbox("🤖 Select Model", list(MODELS.keys()) if MODELS
                                  else ["(no models found — run train_models.py)"])
st.sidebar.markdown("---")
st.sidebar.info(
    "📊 Dataset: 30 global cities · 3 years of daily readings\n\n"
    "🧬 Models: Ridge Regression, Random Forest, XGBoost (GBM)\n\n"
    "📅 Date range: 2021–2023\n\n"
    "🔬 Eval: cross-city holdout (6 unseen cities)"
)

# ── Filter to selected city ───────────────────────────────────────────────────
city_raw  = df_raw[df_raw["city"]  == city].copy()
city_feat = df_feat[df_feat["city"] == city].copy()

# ── Load model & forecast ─────────────────────────────────────────────────────
if MODELS:
    model      = get_model(MODELS[model_name])
    use_scaler = scaler if model_name == "Ridge Regression" else None
    last_row   = city_feat[FEATURE_COLS].iloc[-1]
    preds      = forecast(model, last_row, FEATURE_COLS, model_name,
                          days=7, scaler=use_scaler)
else:
    model  = None
    preds  = [float(city_raw["aqi"].iloc[-1])] * 7
    st.warning("⚠️ No trained models found. Run `python train_models.py` first.")

current_aqi   = int(city_raw["aqi"].iloc[-1])
predicted_aqi = int(preds[0])
category      = get_aqi_category(current_aqi)
color         = get_aqi_color(current_aqi)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🌫 Global AQI Intelligence Dashboard")
st.caption(f"Showing data for **{city}** · Model: **{model_name}**")

# ── KPI Cards ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="metric-card"><h3>Current AQI</h3>'
            f'<h1 style="color:{color}">{current_aqi}</h1></div>',
            unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><h3>Predicted AQI</h3>'
            f'<h1>{predicted_aqi}</h1></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><h3>Category</h3>'
            f'<h2>{category}</h2></div>', unsafe_allow_html=True)
best_city = df_raw.groupby("city")["aqi"].mean().idxmin()
c4.markdown(f'<div class="metric-card"><h3>Cleanest City</h3>'
            f'<h2>🌿 {best_city}</h2></div>', unsafe_allow_html=True)

if current_aqi > 200:
    st.error(f"⚠️ Hazardous Air Quality in {city}! Avoid outdoor activities.")
elif current_aqi > 150:
    st.warning(f"⚠️ Unhealthy Air Quality in {city}. "
               "Sensitive groups should stay indoors.")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📘 Overview", "🔮 Prediction", "📊 Visualizations",
    "🏆 Rankings", "🌍 Map", "📰 News NLP",
    "🤖 Model Comparison", "🧠 Explainability"
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ═════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("📘 Project Overview")
    st.markdown("""
    ### ML + NLP AQI Prediction System
    This dashboard predicts the Air Quality Index (AQI) for **30 global cities**
    using three machine learning models trained on 3 years of daily air-quality data.

    **Features used for prediction:**
    - Pollutants (with sensor noise): PM2.5, PM10, NO₂, SO₂, CO, O₃
    - Meteorology: Temperature, Humidity, Wind Speed
    - Engineered: PM ratio, Pollution index, Temp×Humidity, Wind effect
    - Calendar: Month, Day, Day of week, Season
    - Geography: Latitude, Longitude

    **Evaluation protocol:** Cross-city holdout — 6 geographically diverse
    cities (Tokyo, Paris, Lagos, Mexico City, Moscow, Nairobi) are held out
    entirely from training to give an honest estimate of how well the model
    generalises to new locations.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Latest data — {city}")
        st.dataframe(
            city_raw.tail(10)[["date", "aqi", "aqi_category", "PM2.5", "PM10", "NO2"]],
            use_container_width=True,
        )
    with col2:
        st.subheader("Dataset summary")
        summary = (df_raw.groupby("city")["aqi"]
                   .agg(["mean", "min", "max"])
                   .round(1)
                   .rename(columns={"mean": "Mean AQI", "min": "Min AQI", "max": "Max AQI"})
                   .sort_values("Mean AQI", ascending=False))
        st.dataframe(summary, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Prediction
# ═════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header(f"🔮 7-Day AQI Forecast — {city}")

    base_date   = pd.Timestamp("today").normalize()
    forecast_df = pd.DataFrame({
        "Date":          [(base_date + pd.Timedelta(days=i+1)).strftime("%b %d")
                          for i in range(7)],
        "Predicted AQI": preds,
        "Category":      [get_aqi_category(int(p)) for p in preds],
    })

    fig = px.line(
        forecast_df, x="Date", y="Predicted AQI", markers=True,
        title=f"{city} — 7-Day Forecast ({model_name})",
        color_discrete_sequence=[color],
    )
    fig.add_hline(y=100, line_dash="dot", line_color="yellow",
                  annotation_text="Moderate threshold")
    fig.add_hline(y=200, line_dash="dot", line_color="red",
                  annotation_text="Unhealthy threshold")
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast Table")
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Visualizations
# ═════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header(f"📊 Air Quality Trends — {city}")

    fig = px.line(city_raw, x="date", y="aqi",
                  title=f"{city} — AQI Over Time",
                  color_discrete_sequence=["#00b4d8"])
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Pollutant Breakdown")
    poll_cols = [c for c in ["PM2.5", "PM10", "NO2", "SO2", "O3"]
                 if c in city_raw.columns]
    fig2 = px.line(city_raw, x="date", y=poll_cols,
                   title=f"{city} — Pollutant Levels Over Time")
    fig2.update_layout(template="plotly_dark")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Monthly Average AQI")
    monthly = city_raw.copy()
    monthly["month_label"] = monthly["date"].dt.to_period("M").astype(str)
    monthly_avg = monthly.groupby("month_label")["aqi"].mean().reset_index()
    fig3 = px.bar(monthly_avg, x="month_label", y="aqi",
                  title=f"{city} — Monthly Average AQI",
                  color="aqi", color_continuous_scale="RdYlGn_r")
    fig3.update_layout(template="plotly_dark", xaxis_tickangle=-45)
    st.plotly_chart(fig3, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — Rankings
# ═════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("🏆 City AQI Rankings")

    rank_df = (df_raw.groupby("city")["aqi"]
               .mean()
               .sort_values(ascending=False)
               .reset_index()
               .rename(columns={"aqi": "Mean AQI"}))
    rank_df["Mean AQI"] = rank_df["Mean AQI"].round(1)
    rank_df.insert(0, "Rank", range(1, len(rank_df) + 1))

    fig = px.bar(rank_df, x="city", y="Mean AQI",
                 color="Mean AQI", color_continuous_scale="RdYlGn_r",
                 title="Average AQI by City (2021–2023)")
    fig.update_layout(template="plotly_dark", xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Most Polluted")
        st.dataframe(rank_df.head(10), use_container_width=True, hide_index=True)
    with col2:
        st.subheader("Cleanest Cities")
        st.dataframe(
            rank_df.tail(10).sort_values("Mean AQI"),
            use_container_width=True, hide_index=True,
        )

# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — Map
# ═════════════════════════════════════════════════════════════════════════════
# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — Map
# ═════════════════════════════════════════════════════════════════════════════
# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — Global AQI Map
# ═════════════════════════════════════════════════════════════════════════════

with tabs[4]:
    st.header("🌍 Global AQI Map")

    # -------------------------------------------------------------------------
    # Get the latest AQI observation for each city
    # -------------------------------------------------------------------------
    latest = (
        df_raw
        .sort_values("date")
        .groupby("city")
        .last()
        .reset_index()
    )

    # -------------------------------------------------------------------------
    # Keep only the columns required for the map
    # -------------------------------------------------------------------------
    required_columns = [
        "city",
        "country",
        "lat",
        "lon",
        "aqi",
        "aqi_category"
    ]

    latest = latest[required_columns].copy()

    # -------------------------------------------------------------------------
    # Convert map-related columns to numeric
    # -------------------------------------------------------------------------
    latest["lat"] = pd.to_numeric(
        latest["lat"],
        errors="coerce"
    )

    latest["lon"] = pd.to_numeric(
        latest["lon"],
        errors="coerce"
    )

    latest["aqi"] = pd.to_numeric(
        latest["aqi"],
        errors="coerce"
    )

    # -------------------------------------------------------------------------
    # Remove invalid/missing values
    # -------------------------------------------------------------------------
    latest = latest.dropna(
        subset=["lat", "lon", "aqi"]
    )

    # Keep only valid geographic coordinates
    latest = latest[
        (latest["lat"] >= -90) &
        (latest["lat"] <= 90) &
        (latest["lon"] >= -180) &
        (latest["lon"] <= 180)
    ]

    # -------------------------------------------------------------------------
    # Display message if no valid data is available
    # -------------------------------------------------------------------------
    if latest.empty:

        st.warning(
            "No valid location/AQI data is available to display on the map."
        )

    else:

        # ---------------------------------------------------------------------
        # Interactive AQI Map
        # Plotly 6.x uses scatter_map instead of scatter_mapbox
        # ---------------------------------------------------------------------
        fig = px.scatter_map(
            latest,
            lat="lat",
            lon="lon",
            color="aqi",
            size="aqi",
            hover_name="city",
            hover_data={
                "country": True,
                "aqi": True,
                "aqi_category": True,
                "lat": False,
                "lon": False,
            },
            color_continuous_scale="RdYlGn_r",
            size_max=35,
            zoom=1.2,
            map_style="carto-darkmatter",
            title="Latest AQI — Global Cities",
        )

        # ---------------------------------------------------------------------
        # Map layout
        # ---------------------------------------------------------------------
        fig.update_layout(
            height=550,
            margin={
                "r": 0,
                "t": 50,
                "l": 0,
                "b": 0
            },
        )

        # ---------------------------------------------------------------------
        # Display map
        # ---------------------------------------------------------------------
        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ---------------------------------------------------------------------
        # AQI Summary
        # ---------------------------------------------------------------------
        st.subheader("📊 Latest AQI by City")

        display_df = (
            latest
            .sort_values(
                "aqi",
                ascending=False
            )
            .reset_index(drop=True)
        )

        # ---------------------------------------------------------------------
        # Display table
        # ---------------------------------------------------------------------
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

# ═════════════════════════════════════════════════════════════════════════════
# TAB 6 — News NLP
# ═════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.header("📰 Air Quality News & Sentiment")

    articles   = fetch_news(city)
    sentiments = analyze_sentiment(articles)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Latest Headlines")
        for a in articles[:10]:
            title_lower = a["title"].lower()
            icon = ("🔴" if any(w in title_lower for w in ("hazard", "worst", "emergency", "smog"))
                    else "🟢" if any(w in title_lower for w in ("clean", "record", "improves", "cuts"))
                    else "⚪")
            st.markdown(f"{icon} **{a['title']}**  \n*{a['source']}*")
            st.markdown("---")

    with col2:
        st.subheader("Sentiment Distribution")
        sent_df = pd.DataFrame(list(sentiments.items()), columns=["Sentiment", "Count"])
        fig = px.pie(
            sent_df, names="Sentiment", values="Count",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#00e400", "Neutral": "#888", "Negative": "#ff0000"
            },
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Counts")
        for k, v in sentiments.items():
            st.metric(k, v)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 7 — Model Comparison
# ═════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.header("🤖 Model Performance Comparison")

    st.info(
        "**Evaluation methodology — Cross-city holdout**\n\n"
        "Models are trained on 24 cities and tested on **6 completely unseen "
        "cities** (Tokyo, Paris, Lagos, Mexico City, Moscow, Nairobi). "
        "This prevents the inflated R² scores that result from a random "
        "train/test split on a dataset where AQI is a near-deterministic "
        "function of the pollutant inputs.",
        icon="🔬",
    )

    if not MODELS:
        st.warning("No trained models found. Run `python train_models.py` first.")
    else:
        results = []
        for name, path in MODELS.items():
            m   = get_model(path)
            sc  = scaler if name == "Ridge Regression" else None
            metrics = evaluate(m, X_test, y_test, name, scaler=sc)
            results.append(metrics)

        results_df = pd.DataFrame(results)
        st.dataframe(results_df.set_index("Model"), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                results_df, x="Model", y="R2 Score",
                color="R2 Score", color_continuous_scale="Blues",
                title="R² Score (higher = better)",
            )
            fig.update_layout(template="plotly_dark", yaxis_range=[0.8, 1.0])
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            melt = results_df.melt(
                id_vars="Model", value_vars=["MAE", "RMSE", "MAPE (%)"]
            )
            fig2 = px.bar(
                melt, x="Model", y="value", color="variable",
                barmode="group",
                title="MAE, RMSE & MAPE (lower = better)",
            )
            fig2.update_layout(template="plotly_dark")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("""
        **Interpreting these numbers:**
        | Metric | What it means | Realistic target (cross-city) |
        |--------|--------------|-------------------------------|
        | MAE    | Average absolute error in AQI units | 6–10 |
        | RMSE   | Penalises large errors more | 8–12 |
        | R²     | Variance explained (1 = perfect) | 0.85–0.92 |
        | MAPE   | Mean absolute % error | 8–12 % |
        """)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 8 — SHAP Explainability
# ═════════════════════════════════════════════════════════════════════════════
with tabs[7]:
    st.header("🧠 Model Explainability (SHAP)")

    if not MODELS:
        st.warning("No trained models found. Run `python train_models.py` first.")
    else:
        try:
            import shap

            sample_X = X_test.sample(min(200, len(X_test)), random_state=42)

            if model_name == "Ridge Regression":
                sample_used = (
                    pd.DataFrame(scaler.transform(sample_X), columns=FEATURE_COLS)
                    if scaler else sample_X
                )
                explainer = shap.LinearExplainer(model, sample_used)
                shap_vals = explainer.shap_values(sample_used)
                display_X = sample_used
            else:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(sample_X)
                display_X = sample_X

            st.subheader(f"SHAP Summary — {model_name}")
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_vals, display_X, show=False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Feature Importance (mean |SHAP|)")
            shap_mean = pd.DataFrame({
                "Feature":    FEATURE_COLS,
                "Importance": np.abs(shap_vals).mean(axis=0),
            }).sort_values("Importance", ascending=False)
            fig2 = px.bar(
                shap_mean, x="Importance", y="Feature", orientation="h",
                title="Mean |SHAP| Value per Feature",
                color="Importance", color_continuous_scale="Reds",
            )
            fig2.update_layout(template="plotly_dark", height=500)
            st.plotly_chart(fig2, use_container_width=True)

        except ImportError:
            st.warning("Install SHAP to enable this tab:  `pip install shap`")
            if model is not None and hasattr(model, "feature_importances_"):
                st.subheader("Feature Importances (fallback)")
                fi = pd.DataFrame({
                    "Feature":    FEATURE_COLS,
                    "Importance": model.feature_importances_,
                }).sort_values("Importance", ascending=False)
                fig = px.bar(
                    fi, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale="Reds",
                    title="Feature Importances",
                )
                fig.update_layout(template="plotly_dark", height=500)
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"SHAP error: {e}")
            if model is not None and hasattr(model, "feature_importances_"):
                fi = pd.DataFrame({
                    "Feature":    FEATURE_COLS,
                    "Importance": model.feature_importances_,
                }).sort_values("Importance", ascending=False)
                fig = px.bar(
                    fi, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale="Reds",
                    title="Feature Importances (fallback)",
                )
                fig.update_layout(template="plotly_dark", height=500)
                st.plotly_chart(fig, use_container_width=True)
