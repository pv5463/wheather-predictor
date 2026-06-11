# Weather Data Analysis & Future Temperature Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green)
![License](https://img.shields.io/badge/License-MIT-purple)

**A complete, production-ready Machine Learning system for weather analysis and future temperature forecasting.**

</div>

---

## 📌 Project Overview

This project delivers an end-to-end weather data analysis and forecasting pipeline featuring:

- **Data Loading & Validation** – Handles any weather CSV automatically
- **Exploratory Data Analysis (EDA)** – Rich statistical and visual insights
- **Feature Engineering** – 20+ ML-ready features
- **5 Forecasting Models** – LinearRegression, RandomForest, XGBoost, ARIMA, Prophet
- **Model Evaluation** – MAE, RMSE, R², MAPE with automatic best-model selection
- **Future Forecasting** – 7/30/90-day predictions with confidence intervals
- **Anomaly Detection** – Z-score & IQR-based spike/drop identification
- **Weather Clustering** – K-Means weather pattern discovery
- **Climate Analysis** – Long-term warming/cooling trend detection
- **PDF Reports** – Automated professional report generation
- **Interactive Dashboard** – Streamlit web app with dark theme & Plotly charts

---

## 🗂️ Project Structure

```
weather-temperature-prediction/
│
├── data/
│   ├── raw/
│   │   ├── generate_sample_data.py   # Synthetic data generator
│   │   └── sample_weather.csv        # Generated sample dataset
│   └── processed/
│       └── weather_engineered.csv    # Feature-engineered data
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Data ingestion & validation
│   ├── preprocessing.py             # Outlier detection & cleaning
│   ├── feature_engineering.py       # ML feature creation
│   ├── eda.py                       # Statistical analysis & plotting
│   ├── train_models.py              # 5 model trainers
│   ├── evaluate.py                  # Metric computation & comparison
│   ├── forecast.py                  # Future prediction generator
│   ├── anomaly_detection.py         # Spike/drop detection
│   ├── clustering.py                # K-Means + climate trend
│   └── report_generator.py          # PDF generation
│
├── models/
│   └── saved_models/                # Persisted .pkl files
│
├── reports/
│   ├── figures/                     # EDA plots
│   ├── evaluation_reports/          # CSV/JSON metrics
│   └── *.pdf                        # Generated PDF reports
│
├── app/
│   └── streamlit_app.py             # Interactive web dashboard
│
├── notebooks/
│   └── EDA.ipynb                    # Jupyter exploration notebook
│
├── main.py                          # CLI pipeline runner
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone / Download the Project

```bash
git clone https://github.com/yourusername/weather-temperature-prediction.git
cd weather-temperature-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note on Prophet:** Facebook Prophet requires additional system-level dependencies (pystan / cmdstanpy). If installation fails, you can skip it using `--skip-prophet` flag.

---

## 📊 Dataset Requirements

Your CSV should contain **at minimum**:
| Column | Description |
|--------|-------------|
| `date` | Date (any parseable format) |
| `temperature` / `meantemp` / `temp_avg` | Average daily temperature (°C) |

**Optional (enrich analysis):**
| Column | Description |
|--------|-------------|
| `maxtemp` / `tmax` | Maximum temperature |
| `mintemp` / `tmin` | Minimum temperature |
| `humidity` | Relative humidity (%) |
| `wind_speed` | Wind speed (km/h) |
| `pressure` / `meanpressure` | Atmospheric pressure (hPa) |
| `rainfall` / `precipitation` | Daily rainfall (mm) |
| `visibility` | Visibility (km) |

The system automatically handles:
- Missing values (forward/backward fill + median imputation)
- Duplicate rows
- Column name variations (40+ aliases supported)
- Encoding issues (UTF-8, Latin-1, ISO-8859-1)

### Suggested Free Datasets
- [Delhi Climate Data (Kaggle)](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)
- [Weather in Szeged (Kaggle)](https://www.kaggle.com/datasets/budincsevity/szeged-weather)
- [NOAA Climate Data](https://www.ncdc.noaa.gov/cdo-web/)
- [OpenWeatherMap Historical](https://openweathermap.org/history)

---

## 🚀 Usage

### Option A: CLI Pipeline (Full Run)

```bash
# Generate sample dataset + run full pipeline
python main.py --generate-sample

# Run on your own dataset (30-day forecast)
python main.py --dataset data/raw/your_file.csv --forecast-days 30

# Skip slow models for quick testing
python main.py --skip-prophet --skip-arima

# Skip PDF generation
python main.py --no-pdf
```

### Option B: Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open **http://localhost:8501** in your browser.

**Dashboard Pages:**
1. 🏠 **Overview** – Dataset preview, data quality, preprocessing summary
2. 📊 **EDA** – Interactive trend charts, correlations, distributions
3. 🔧 **Feature Engineering** – View all engineered features
4. 🤖 **Model Training** – Train models, compare metrics, view feature importances
5. 🔮 **Forecast** – Generate and download forecasts with CI ribbons
6. 🚨 **Anomaly Detection** – Interactive spike/drop visualization
7. 🌍 **Climate & Clusters** – Long-term trends, K-Means weather patterns
8. 📄 **Reports** – Generate & download PDF reports

---

## 🤖 Models

| Model | Type | Best For |
|-------|------|----------|
| **Linear Regression** | Regression | Baseline, interpretability |
| **Random Forest** | Ensemble | Non-linear patterns, robustness |
| **XGBoost** | Gradient Boosting | High accuracy, handles missing data |
| **ARIMA(5,1,0)** | Time Series | Autocorrelated series |
| **Facebook Prophet** | Time Series | Seasonality, holidays |

**Evaluation Metrics:** MAE, MSE, RMSE, R², MAPE

The system automatically selects the best model by RMSE.

---

## 📈 Features Engineered

| Category | Features |
|----------|---------|
| Date-based | year, month, day, day_of_week, quarter, week_number, day_of_year, season |
| Rolling Stats | 7-day MA, 14-day MA, 30-day MA (mean + std) |
| Lag Features | lag_1d, lag_7d, lag_30d |
| Trend Features | temp_diff_1d, temp_diff_7d, temp_pct_change |

---

## 📋 Results

The pipeline produces:
- `reports/figures/` – 8 EDA charts (PNG)
- `reports/evaluation_reports/evaluation_results.csv` – Model comparison
- `reports/evaluation_reports/forecast_30d.csv` – Forecast data
- `models/saved_models/*.pkl` – Serialized models
- `reports/weather_analysis_report_TIMESTAMP.pdf` – Full PDF report

---

## 🔧 Key Dependencies

```
pandas >= 2.0        # Data manipulation
numpy >= 1.24        # Numerical computing
scikit-learn >= 1.3  # ML models & metrics
xgboost >= 1.7       # Gradient boosting
statsmodels >= 0.14  # ARIMA
prophet >= 1.1       # Facebook Prophet
matplotlib >= 3.7    # Static plots
seaborn >= 0.12      # Statistical plots
plotly >= 5.15       # Interactive charts
streamlit >= 1.28    # Web dashboard
joblib >= 1.3        # Model persistence
fpdf2 >= 2.7         # PDF generation
```

---

## 📁 Model Persistence

Models are saved in `models/saved_models/` as `.pkl` files:

```python
# Load a saved model
from src.train_models import ModelTrainer
model = ModelTrainer.load_model("models/saved_models/RandomForest.pkl")
```

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License – see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with ❤️ for internship submission & GitHub portfolio
</div>
#   w h e a t h e r - p r e d i c t o r  
 