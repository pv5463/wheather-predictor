"""
streamlit_app.py
================
Interactive Streamlit dashboard for Weather Data Analysis & Temperature Prediction.

Pages (sidebar navigation):
    🏠 Home / Overview
    📊 EDA & Visualizations
    🔧 Feature Engineering
    🤖 Model Training & Evaluation
    🔮 Forecast
    🚨 Anomaly Detection
    🌍 Climate & Clustering
    📄 Reports

Run:
    streamlit run app/streamlit_app.py
"""

import io
import os
import sys
import warnings
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Path bootstrap – make src importable from app/ directory
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

from src.data_loader import DataLoader
from src.preprocessing import WeatherPreprocessor
from src.feature_engineering import FeatureEngineer
from src.eda import EDAAnalyzer
from src.train_models import ModelTrainer
from src.evaluate import ModelEvaluator
from src.forecast import Forecaster
from src.anomaly_detection import AnomalyDetector
from src.clustering import WeatherClusterer, ClimateChangeAnalyzer
from src.report_generator import ReportGenerator

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WeatherAI – Temperature Prediction",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Metric card style */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px !important;
}
div[data-testid="metric-container"] label {
    color: #94a3b8 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
div[data-testid="metric-container"] div[data-testid="metric-value"] {
    color: #f8fafc !important;
    font-size: 24px !important;
    font-weight: 700 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Header banner */
.header-banner {
    background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 50%, #1a1a2e 100%);
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 24px;
    border: 1px solid #1e40af;
    text-align: center;
}
.header-banner h1 {
    color: #f8fafc;
    font-size: 2.4rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #60a5fa, #a78bfa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.header-banner p {
    color: #94a3b8;
    font-size: 1rem;
    margin-top: 8px;
}

/* Info / success / warning boxes */
.stSuccess, .stInfo, .stWarning, .stError {
    border-radius: 10px;
}

/* Section divider */
.section-title {
    color: #60a5fa;
    font-size: 1.4rem;
    font-weight: 600;
    margin: 20px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #1e40af;
}

/* DataFrame table */
.dataframe { font-size: 13px; }

/* Button styling */
div.stButton > button {
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 10px 24px;
    transition: all 0.2s ease;
}
div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(37, 99, 235, 0.35);
}

/* Plotly dark override */
.js-plotly-plot .plotly .modebar { background: transparent; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def ss_get(key, default=None):
    return st.session_state.get(key, default)

def ss_set(key, value):
    st.session_state[key] = value


# ---------------------------------------------------------------------------
# Cached pipeline steps
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading & cleaning dataset …")
def cached_load(file_bytes: bytes, filename: str):
    loader = DataLoader()
    df = loader.load_csv(io.BytesIO(file_bytes))
    return df, loader.report

@st.cache_data(show_spinner="Preprocessing …")
def cached_preprocess(df: pd.DataFrame):
    pre = WeatherPreprocessor(iqr_multiplier=3.0)
    df_pre = pre.fit_transform(df)
    return df_pre, pre.get_report()

@st.cache_data(show_spinner="Engineering features …")
def cached_features(df: pd.DataFrame):
    fe = FeatureEngineer(target_col="temp_avg")
    df_eng = fe.transform(df)
    return df_eng, fe.get_feature_columns()

@st.cache_data(show_spinner="Computing statistics …")
def cached_stats(df: pd.DataFrame):
    eda = EDAAnalyzer(df, figure_dir="reports/figures")
    return eda.compute_statistics(), eda

@st.cache_resource(show_spinner="Training models …")
def cached_train(df_engineered_json: str, skip_prophet: bool, skip_arima: bool):
    df_eng = pd.read_json(io.StringIO(df_engineered_json))
    if "date" in df_eng.columns:
        df_eng["date"] = pd.to_datetime(df_eng["date"])

    fe = FeatureEngineer(target_col="temp_avg")
    fe.transform(df_eng)  # rebuild column list

    exclude = {"date", "is_outlier", "conditions", "temp_avg", "season"}
    feature_cols = [
        c for c in df_eng.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df_eng[c])
    ]
    X = df_eng[feature_cols]
    y = df_eng["temp_avg"]

    trainer = ModelTrainer(test_size=0.2, random_state=42)
    trainer.prepare_splits(X, y, date_series=df_eng["date"])

    import src.train_models as tm
    if skip_prophet:
        tm.PROPHET_AVAILABLE = False
    if skip_arima:
        tm.STATSMODELS_AVAILABLE = False

    trained = trainer.train_all()
    trainer.save_all_models()

    evaluator = ModelEvaluator()
    X_test, y_test = trainer.get_test_data()
    ts_test = trainer.get_ts_test()
    evaluator.evaluate_all(trained, X_test, y_test, ts_test)

    return trainer, evaluator, trained, X_test, y_test, ts_test, df_eng, feature_cols


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 16px 0;'>
            <div style='font-size:2.5rem;'>🌦️</div>
            <div style='font-size:1.1rem; font-weight:700; color:#60a5fa;'>WeatherAI</div>
            <div style='font-size:0.8rem; color:#64748b;'>Temperature Prediction System</div>
        </div>
        """, unsafe_allow_html=True)
        st.divider()

        # Dataset upload
        st.markdown("### 📂 Dataset")
        uploaded = st.file_uploader(
            "Upload CSV", type=["csv"],
            help="Upload any weather CSV with at least a date column and temperature column",
        )

        use_sample = st.button("🎲 Use Sample Dataset", use_container_width=True)

        st.divider()

        # Model options
        st.markdown("### ⚙️ Model Options")
        skip_prophet = st.checkbox("Skip Prophet (slow)", value=True)
        skip_arima   = st.checkbox("Skip ARIMA (slow)", value=False)

        st.divider()

        # Forecast settings
        st.markdown("### 🔮 Forecast")
        forecast_days = st.select_slider(
            "Forecast Period (days)",
            options=[7, 14, 30, 60, 90],
            value=30,
        )

        st.divider()

        # Navigation
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Go to",
            [
                "🏠 Overview",
                "📊 EDA & Visualizations",
                "🔧 Feature Engineering",
                "🤖 Model Training",
                "🔮 Forecast",
                "🚨 Anomaly Detection",
                "🌍 Climate & Clusters",
                "📄 Reports",
            ],
            label_visibility="collapsed",
        )

    return uploaded, use_sample, skip_prophet, skip_arima, forecast_days, page


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------

def page_overview(df_clean, load_report, pre_report):
    st.markdown("""
    <div class="header-banner">
        <h1>🌦️ WeatherAI – Temperature Prediction</h1>
        <p>End-to-end Machine Learning system for weather analysis and future temperature forecasting</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📅 Total Records", f"{load_report['total_rows_clean']:,}")
    col2.metric("📋 Columns", load_report["total_columns"])
    col3.metric("📆 Date From", load_report["date_range"]["start"][:10])
    col4.metric("📆 Date To",   load_report["date_range"]["end"][:10])

    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df_clean.head(50), use_container_width=True, height=320)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Data Quality Summary</div>', unsafe_allow_html=True)
        qdf = pd.DataFrame({
            "Metric": ["Raw Rows", "Clean Rows", "Missing (raw)", "Missing (clean)", "Duplicates Removed"],
            "Value": [
                load_report["total_rows_raw"],
                load_report["total_rows_clean"],
                load_report["missing_values_raw"],
                load_report["missing_values_clean"],
                load_report["duplicates_removed"],
            ]
        })
        st.dataframe(qdf, use_container_width=True, hide_index=True)

    with col2:
        st.markdown('<div class="section-title">Preprocessing Report</div>', unsafe_allow_html=True)
        prows = [
            ("Outlier Rows Flagged", pre_report.get("outlier_rows_flagged", 0)),
            ("Rows Processed", pre_report.get("rows_after", 0)),
        ]
        for col_name, stats in pre_report.get("column_stats", {}).items():
            prows.append((f"  {col_name} mean", stats["mean"]))
        pre_df = pd.DataFrame(prows, columns=["Metric", "Value"])
        st.dataframe(pre_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: EDA
# ---------------------------------------------------------------------------

def page_eda(df_preprocessed):
    st.markdown('<div class="section-title">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)
    stats, eda = cached_stats(df_preprocessed)

    # Key metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🌡️ Mean Temp", f"{stats.get('temp_mean', '–')} °C")
    c2.metric("🔥 Max Temp",  f"{stats.get('temp_max', '–')} °C")
    c3.metric("❄️ Min Temp",  f"{stats.get('temp_min', '–')} °C")
    c4.metric("💧 Avg Humidity", f"{stats.get('humidity_mean', '–')} %")
    c5.metric("🌬️ Avg Wind", f"{stats.get('wind_speed_mean', '–')} km/h")

    st.markdown("---")

    # Extreme days
    col1, col2 = st.columns(2)
    with col1:
        hd = stats.get("hottest_day", {})
        st.info(f"🔥 **Hottest Day:** {hd.get('date', 'N/A')} — {hd.get('temp', 'N/A')} °C")
    with col2:
        cd = stats.get("coldest_day", {})
        st.info(f"❄️ **Coldest Day:** {cd.get('date', 'N/A')} — {cd.get('temp', 'N/A')} °C")

    st.markdown("---")

    # Interactive charts
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Trend", "📅 Monthly", "🔗 Correlations", "🌀 Seasonal", "📊 Distributions"
    ])

    with tab1:
        st.plotly_chart(eda.plotly_temperature_trend(), use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(eda.plotly_monthly_boxplot(), use_container_width=True)
        with col2:
            # Yearly bar
            df_yr = df_preprocessed.copy()
            df_yr["year"] = df_yr["date"].dt.year
            yearly = df_yr.groupby("year")["temp_avg"].mean().reset_index()
            import plotly.express as px
            fig_yr = px.bar(yearly, x="year", y="temp_avg",
                            color="temp_avg", color_continuous_scale="Plasma",
                            title="📆 Yearly Average Temperature",
                            labels={"temp_avg": "Avg Temp (°C)", "year": "Year"},
                            template="plotly_dark")
            st.plotly_chart(fig_yr, use_container_width=True)

    with tab3:
        st.plotly_chart(eda.plotly_correlation_heatmap(), use_container_width=True)

    with tab4:
        radar = eda.plotly_seasonal_radar()
        if radar:
            st.plotly_chart(radar, use_container_width=True)
        else:
            st.warning("Season column not found. Run Feature Engineering first.")

    with tab5:
        col1, col2 = st.columns(2)
        with col1:
            import plotly.express as px
            if "humidity" in df_preprocessed.columns:
                fig_h = px.histogram(df_preprocessed, x="humidity", nbins=40,
                                     title="💧 Humidity Distribution",
                                     template="plotly_dark", color_discrete_sequence=["#10B981"])
                st.plotly_chart(fig_h, use_container_width=True)
        with col2:
            if "rainfall" in df_preprocessed.columns:
                rain = df_preprocessed[df_preprocessed["rainfall"] > 0]
                fig_r = px.histogram(rain, x="rainfall", nbins=40,
                                     title="🌧️ Rainfall Distribution (Rainy Days)",
                                     template="plotly_dark", color_discrete_sequence=["#06B6D4"])
                st.plotly_chart(fig_r, use_container_width=True)

    # Descriptive stats table
    st.markdown("---")
    st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(
        df_preprocessed.describe().T.round(3),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Page: Feature Engineering
# ---------------------------------------------------------------------------

def page_feature_engineering(df_preprocessed):
    st.markdown('<div class="section-title">🔧 Feature Engineering</div>', unsafe_allow_html=True)

    df_eng, feature_cols = cached_features(df_preprocessed)
    ss_set("df_engineered", df_eng)

    st.success(f"✅ {len(feature_cols)} features engineered from {len(df_preprocessed)} → {len(df_eng)} rows")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Feature Groups**")
        groups = {
            "Date-Based": [c for c in feature_cols if c in ("year","month","day","day_of_week","quarter","week_number","day_of_year","season_num")],
            "Rolling Stats": [c for c in feature_cols if "rolling" in c],
            "Lag Features": [c for c in feature_cols if "lag" in c],
            "Trend Features": [c for c in feature_cols if "diff" in c or "pct" in c],
        }
        for grp, cols in groups.items():
            if cols:
                st.write(f"**{grp}** ({len(cols)}): `{'`, `'.join(cols)}`")

    with col2:
        st.markdown("**Engineered Dataset Preview**")
        display_cols = ["date"] + feature_cols[:10]
        display_cols = [c for c in display_cols if c in df_eng.columns]
        st.dataframe(df_eng[display_cols].tail(30), use_container_width=True, height=300)

    # Rolling average chart
    st.markdown("---")
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_eng["date"], y=df_eng["temp_avg"],
                             name="Daily", opacity=0.4, line=dict(color="#3B82F6", width=0.8)))
    for w, color in [(7, "#F59E0B"), (14, "#10B981"), (30, "#EF4444")]:
        col_name = f"rolling_mean_{w}d"
        if col_name in df_eng.columns:
            fig.add_trace(go.Scatter(x=df_eng["date"], y=df_eng[col_name],
                                     name=f"{w}-day MA", line=dict(color=color, width=2)))
    fig.update_layout(title="📈 Temperature with Rolling Averages",
                      xaxis_title="Date", yaxis_title="Temperature (°C)",
                      template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Model Training
# ---------------------------------------------------------------------------

def page_model_training(df_preprocessed, skip_prophet, skip_arima):
    st.markdown('<div class="section-title">🤖 Model Training & Evaluation</div>', unsafe_allow_html=True)

    df_eng, _ = cached_features(df_preprocessed)
    df_json = df_eng.to_json()

    if st.button("🚀 Train All Models", type="primary", use_container_width=True):
        ss_set("training_triggered", True)

    if not ss_get("training_triggered", False):
        st.info("👆 Click **Train All Models** to begin training. This may take 1-3 minutes.")
        return

    with st.spinner("Training in progress …"):
        try:
            trainer, evaluator, trained, X_test, y_test, ts_test, df_eng_result, feature_cols = \
                cached_train(df_json, skip_prophet, skip_arima)
        except Exception as e:
            st.error(f"Training failed: {e}")
            return

    ss_set("trainer", trainer)
    ss_set("evaluator", evaluator)
    ss_set("trained_models", trained)
    ss_set("X_test", X_test)
    ss_set("y_test", y_test)
    ss_set("ts_test", ts_test)
    ss_set("df_engineered", df_eng_result)

    st.success(f"✅ Trained {len(trained)} models! Best: **{evaluator.best_model_name}**")

    # Metrics table
    comparison_df = evaluator.get_comparison_df()
    st.markdown("---")
    st.markdown('<div class="section-title">Performance Metrics</div>', unsafe_allow_html=True)

    # Highlight best row
    def highlight_best(row):
        if row["Model"] == evaluator.best_model_name:
            return ["background-color: #14532d; color: #86efac"] * len(row)
        return [""] * len(row)

    styled = comparison_df.style.apply(highlight_best, axis=1).format(
        {c: "{:.4f}" for c in comparison_df.columns if c != "Model"}
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Charts
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(evaluator.plotly_comparison(), use_container_width=True)

    with col2:
        # Actual vs predicted for best sklearn model
        best_name = evaluator.best_model_name
        if best_name not in ("ARIMA", "Prophet") and best_name in trained:
            dates_test = None
            if "date" in df_eng_result.columns:
                dates_test = df_eng_result["date"].iloc[-len(y_test):]
            fig_avp = evaluator.plotly_actual_vs_predicted(
                best_name, trained[best_name], X_test, y_test, dates_test
            )
            st.plotly_chart(fig_avp, use_container_width=True)

    # Feature importance (Random Forest / XGBoost)
    for model_name in ["RandomForest", "XGBoost"]:
        if model_name in trained:
            st.markdown(f"---\n**🎯 Feature Importance – {model_name}**")
            try:
                m = trained[model_name]
                # Extract from pipeline or directly
                inner = m.named_steps.get("model", m) if hasattr(m, "named_steps") else m
                importances = inner.feature_importances_
                feat_df = pd.DataFrame({
                    "Feature": feature_cols[:len(importances)],
                    "Importance": importances,
                }).sort_values("Importance", ascending=False).head(15)

                import plotly.express as px
                fig_fi = px.bar(feat_df, x="Importance", y="Feature", orientation="h",
                                title=f"Top 15 Features – {model_name}",
                                template="plotly_dark", color="Importance",
                                color_continuous_scale="Viridis")
                fig_fi.update_layout(yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_fi, use_container_width=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Page: Forecast
# ---------------------------------------------------------------------------

def page_forecast(df_preprocessed, forecast_days):
    st.markdown('<div class="section-title">🔮 Future Temperature Forecast</div>', unsafe_allow_html=True)

    trained = ss_get("trained_models")
    evaluator = ss_get("evaluator")
    df_eng = ss_get("df_engineered")

    if trained is None:
        st.warning("⚠️ Please train models first in the **🤖 Model Training** page.")
        return

    best_name = evaluator.best_model_name if evaluator else list(trained.keys())[0]

    # Model selector
    col1, col2 = st.columns([2, 1])
    with col1:
        model_choice = st.selectbox(
            "Select Model for Forecasting",
            options=list(trained.keys()),
            index=list(trained.keys()).index(best_name) if best_name in trained else 0,
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        run_forecast = st.button("🔮 Generate Forecast", type="primary", use_container_width=True)

    if not run_forecast and ss_get("forecast_df") is None:
        st.info(f"Select a model and click **Generate Forecast** to predict the next **{forecast_days}** days.")
        return

    if run_forecast or ss_get("forecast_df") is not None:
        if run_forecast:
            with st.spinner(f"Forecasting {forecast_days} days using {model_choice} …"):
                forecaster = Forecaster(
                    model=trained[model_choice],
                    model_name=model_choice,
                    df_engineered=df_eng,
                    target_col="temp_avg",
                )
                forecast_df = forecaster.forecast(periods=forecast_days)
                ss_set("forecast_df", forecast_df)
                ss_set("forecaster", forecaster)
        else:
            forecast_df = ss_get("forecast_df")
            forecaster = ss_get("forecaster")

        if forecast_df is None or forecast_df.empty:
            st.error("Forecast failed. Try a different model or check the dataset.")
            return

        # Summary metrics
        summary = forecaster.forecast_summary(forecast_df)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📅 Period",        f"{forecast_days} days")
        c2.metric("🌡️ Min Forecast", f"{summary['min_forecast']} °C")
        c3.metric("🌡️ Max Forecast", f"{summary['max_forecast']} °C")
        c4.metric("📈 Trend",        summary["trend"])

        # Forecast chart
        st.plotly_chart(
            forecaster.plotly_forecast(forecast_df, history_df=df_preprocessed, n_history=180),
            use_container_width=True
        )

        # Monthly summary chart
        if forecast_days >= 30:
            st.plotly_chart(
                forecaster.plotly_monthly_forecast_summary(forecast_df),
                use_container_width=True
            )

        # Forecast table
        st.markdown("---")
        st.markdown('<div class="section-title">Forecast Data Table</div>', unsafe_allow_html=True)
        display_df = forecast_df.copy()
        display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
        display_df = display_df.round(2)
        st.dataframe(display_df, use_container_width=True, height=350)

        # Download
        csv = forecast_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download Forecast CSV",
            data=csv,
            file_name=f"forecast_{forecast_days}d_{model_choice}.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page: Anomaly Detection
# ---------------------------------------------------------------------------

def page_anomaly(df_preprocessed):
    st.markdown('<div class="section-title">🚨 Temperature Anomaly Detection</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        z_thresh = st.slider("Z-Score Threshold", 2.0, 5.0, 3.0, 0.1)
    with col2:
        iqr_mult = st.slider("IQR Multiplier", 1.5, 4.0, 2.5, 0.1)

    detector = AnomalyDetector(z_threshold=z_thresh, iqr_multiplier=iqr_mult)
    df_anom = detector.detect_combined(df_preprocessed)
    report = detector.get_report()

    c1, c2, c3 = st.columns(3)
    c1.metric("🚨 Total Anomalies", report["total_anomalies"])
    c2.metric("🔺 Spikes",          report["spikes"])
    c3.metric("🔻 Drops",           report["drops"])

    if "most_extreme" in report:
        me = report["most_extreme"]
        st.info(f"**Most Extreme Anomaly:** {me['date']} — {me['value']} °C")

    st.plotly_chart(detector.plotly_anomalies(), use_container_width=True)

    # Anomaly table
    adf = detector.get_anomaly_df()
    if not adf.empty:
        st.markdown("---")
        st.markdown('<div class="section-title">Anomaly Records</div>', unsafe_allow_html=True)
        display_cols = [c for c in ["date", "temp_avg", "z_score", "anomaly_type"] if c in adf.columns]
        st.dataframe(adf[display_cols].sort_values("date"), use_container_width=True, height=300)

        csv = adf.to_csv(index=False).encode()
        st.download_button("⬇️ Download Anomaly CSV", data=csv,
                           file_name="anomalies.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Page: Climate & Clusters
# ---------------------------------------------------------------------------

def page_climate_clusters(df_preprocessed):
    st.markdown('<div class="section-title">🌍 Climate Change Analysis & Weather Clustering</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🌍 Climate Trend", "🌤️ Weather Clusters"])

    with tab1:
        climate = ClimateChangeAnalyzer()
        trend_info = climate.compute_trend(df_preprocessed)

        if "error" in trend_info:
            st.warning(trend_info["error"])
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("📉 Trend",          trend_info.get("direction", "–"))
            c2.metric("°C/year",           f"{trend_info.get('slope_per_year', 0):+.4f}")
            c3.metric("Total Change",      f"{trend_info.get('total_change_c', 0):+.2f} °C")
            c4.metric("R²",               f"{trend_info.get('r_squared', 0):.4f}")

            st.plotly_chart(climate.plotly_climate_trend(df_preprocessed), use_container_width=True)

            yearly_data = trend_info.get("yearly_avg", {})
            if yearly_data:
                yr_df = pd.DataFrame(list(yearly_data.items()), columns=["Year", "Avg Temp (°C)"])
                st.dataframe(yr_df, use_container_width=True, hide_index=True)

    with tab2:
        col1, col2 = st.columns([2, 1])
        with col1:
            k_option = st.selectbox("Number of Clusters (k)", [3, 4, 5, 6], index=1)
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            run_elbow = st.button("📐 Show Elbow Chart", use_container_width=True)

        clusterer = WeatherClusterer(k=k_option)
        df_clust = clusterer.fit(df_preprocessed, k=k_option)

        if df_clust is not None and "cluster_name" in df_clust.columns:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(clusterer.plotly_clusters_2d(), use_container_width=True)
            with col2:
                st.plotly_chart(clusterer.plotly_cluster_distribution(), use_container_width=True)

            st.markdown("---")
            st.markdown('<div class="section-title">Cluster Summary</div>', unsafe_allow_html=True)
            st.dataframe(clusterer.get_cluster_summary(), use_container_width=True, hide_index=True)

        if run_elbow:
            with st.spinner("Computing elbow inertias …"):
                inertias = clusterer.elbow_inertias(df_preprocessed, max_k=8)
            st.plotly_chart(clusterer.plotly_elbow_chart(inertias), use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Reports
# ---------------------------------------------------------------------------

def page_reports(df_preprocessed):
    st.markdown('<div class="section-title">📄 Automated Report Generation</div>', unsafe_allow_html=True)

    stats, _ = cached_stats(df_preprocessed)
    evaluator = ss_get("evaluator")
    forecast_df = ss_get("forecast_df")

    col1, col2 = st.columns(2)
    with col1:
        include_figs = st.checkbox("Include Chart Images in PDF", value=True)
    with col2:
        report_title = st.text_input("Dataset Name", value="Weather Dataset")

    if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
        with st.spinner("Generating PDF …"):
            try:
                reporter = ReportGenerator(output_dir="reports")
                fig_paths = []
                if include_figs:
                    eda = EDAAnalyzer(df_preprocessed, figure_dir="reports/figures")
                    fig_paths = eda.generate_all_static_plots()

                eval_df = evaluator.get_comparison_df() if evaluator else None
                pdf_path = reporter.generate(
                    stats=stats,
                    eval_df=eval_df,
                    forecast_df=forecast_df,
                    figure_paths=fig_paths if include_figs else [],
                    best_model=evaluator.best_model_name if evaluator else None,
                    dataset_name=report_title,
                )
                if pdf_path and Path(pdf_path).exists():
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            "⬇️ Download PDF Report",
                            data=f.read(),
                            file_name=Path(pdf_path).name,
                            mime="application/pdf",
                        )
                    st.success(f"✅ PDF report generated: {Path(pdf_path).name}")
                else:
                    st.warning("PDF generation skipped (fpdf2 may not be installed).")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")

    # Existing reports
    st.markdown("---")
    st.markdown('<div class="section-title">Saved Reports</div>', unsafe_allow_html=True)
    report_dir = Path("reports/evaluation_reports")
    if report_dir.exists():
        for f in sorted(report_dir.glob("*")):
            col1, col2 = st.columns([3, 1])
            col1.text(f.name)
            with open(f, "rb") as fp:
                col2.download_button(
                    "⬇️ Download",
                    data=fp.read(),
                    file_name=f.name,
                    key=f"dl_{f.name}",
                )


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

def main():
    uploaded, use_sample, skip_prophet, skip_arima, forecast_days, page = render_sidebar()

    # ------------------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------------------
    file_bytes = None
    filename = ""

    if uploaded is not None:
        file_bytes = uploaded.read()
        filename = uploaded.name

    elif use_sample or ss_get("use_sample_clicked"):
        ss_set("use_sample_clicked", True)
        sample_path = ROOT / "data" / "raw" / "sample_weather.csv"
        if not sample_path.exists():
            # Generate it
            with st.spinner("Generating sample dataset …"):
                try:
                    from data.raw.generate_sample_data import generate_weather_data
                    df_gen = generate_weather_data()
                    sample_path.parent.mkdir(parents=True, exist_ok=True)
                    df_gen.to_csv(sample_path, index=False)
                except Exception as e:
                    st.error(f"Could not generate sample data: {e}")
                    return
        if sample_path.exists():
            with open(sample_path, "rb") as f:
                file_bytes = f.read()
            filename = sample_path.name

    if file_bytes is None:
        # Landing / welcome screen
        st.markdown("""
        <div class="header-banner">
            <h1>🌦️ WeatherAI – Temperature Prediction</h1>
            <p>Upload your weather CSV dataset or use our sample data to get started</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div style='background:#1e293b;border-radius:12px;padding:20px;border:1px solid #334155;'>
                <div style='font-size:2rem;'>📊</div>
                <h3 style='color:#60a5fa;'>Rich EDA</h3>
                <p style='color:#94a3b8;font-size:0.9rem;'>Interactive charts for temperature trends, correlations, seasonal patterns</p>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div style='background:#1e293b;border-radius:12px;padding:20px;border:1px solid #334155;'>
                <div style='font-size:2rem;'>🤖</div>
                <h3 style='color:#a78bfa;'>5 ML Models</h3>
                <p style='color:#94a3b8;font-size:0.9rem;'>Linear Regression, Random Forest, XGBoost, ARIMA, Prophet</p>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div style='background:#1e293b;border-radius:12px;padding:20px;border:1px solid #334155;'>
                <div style='font-size:2rem;'>🔮</div>
                <h3 style='color:#34d399;'>Smart Forecasting</h3>
                <p style='color:#94a3b8;font-size:0.9rem;'>7, 30, 90-day predictions with confidence intervals</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.info("👈 **Get started:** Upload a CSV file or click **Use Sample Dataset** in the sidebar.")
        return

    # ------------------------------------------------------------------
    # Data pipeline (cached)
    # ------------------------------------------------------------------
    try:
        df_clean, load_report = cached_load(file_bytes, filename)
        df_preprocessed, pre_report = cached_preprocess(df_clean)
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        st.info("Ensure your CSV has at minimum: a date column and a temperature column.")
        return

    ss_set("df_clean", df_clean)
    ss_set("df_preprocessed", df_preprocessed)

    # ------------------------------------------------------------------
    # Page routing
    # ------------------------------------------------------------------
    if page == "🏠 Overview":
        page_overview(df_clean, load_report, pre_report)
    elif page == "📊 EDA & Visualizations":
        page_eda(df_preprocessed)
    elif page == "🔧 Feature Engineering":
        page_feature_engineering(df_preprocessed)
    elif page == "🤖 Model Training":
        page_model_training(df_preprocessed, skip_prophet, skip_arima)
    elif page == "🔮 Forecast":
        page_forecast(df_preprocessed, forecast_days)
    elif page == "🚨 Anomaly Detection":
        page_anomaly(df_preprocessed)
    elif page == "🌍 Climate & Clusters":
        page_climate_clusters(df_preprocessed)
    elif page == "📄 Reports":
        page_reports(df_preprocessed)


if __name__ == "__main__":
    main()
