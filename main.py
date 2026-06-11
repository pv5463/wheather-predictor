"""
main.py
=======
End-to-end CLI entry point for the Weather Temperature Prediction System.

Usage:
    python main.py
    python main.py --dataset data/raw/sample_weather.csv
    python main.py --dataset data/raw/sample_weather.csv --forecast-days 30
    python main.py --generate-sample  # create sample dataset first

Flags:
    --dataset PATH         Path to CSV weather dataset
    --forecast-days INT    Days to forecast (default: 30)
    --generate-sample      Generate and use sample synthetic data
    --no-pdf               Skip PDF report generation
    --skip-prophet         Skip Prophet model (faster runs)
    --skip-arima           Skip ARIMA model (faster runs)
"""

import argparse
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: ensure repo root is on sys.path before local imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("reports/pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger("main")

Path("reports").mkdir(exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)
Path("reports/evaluation_reports").mkdir(parents=True, exist_ok=True)
Path("models/saved_models").mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Weather Data Analysis & Temperature Prediction CLI"
    )
    parser.add_argument(
        "--dataset", type=str,
        default="data/raw/sample_weather.csv",
        help="Path to the weather CSV dataset",
    )
    parser.add_argument(
        "--forecast-days", type=int, default=30,
        help="Number of days to forecast (default: 30)",
    )
    parser.add_argument(
        "--generate-sample", action="store_true",
        help="Generate synthetic sample dataset before running",
    )
    parser.add_argument(
        "--no-pdf", action="store_true",
        help="Skip PDF report generation",
    )
    parser.add_argument(
        "--skip-prophet", action="store_true",
        help="Skip Prophet model training",
    )
    parser.add_argument(
        "--skip-arima", action="store_true",
        help="Skip ARIMA model training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # 0. Optionally generate sample data
    # ------------------------------------------------------------------
    if args.generate_sample or not Path(args.dataset).exists():
        logger.info("Generating synthetic sample dataset …")
        from data.raw.generate_sample_data import generate_weather_data
        df_sample = generate_weather_data()
        sample_path = Path("data/raw/sample_weather.csv")
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        df_sample.to_csv(sample_path, index=False)
        logger.info("Sample dataset saved → %s", sample_path)
        if args.generate_sample:
            args.dataset = str(sample_path)

    # ------------------------------------------------------------------
    # 1. Load & validate data
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1 – Data Loading")
    logger.info("=" * 60)
    loader = DataLoader()
    df_clean = loader.load_csv(args.dataset)
    report = loader.report
    logger.info("Rows: %d | Cols: %d | Date range: %s → %s",
                report["total_rows_clean"], report["total_columns"],
                report["date_range"]["start"], report["date_range"]["end"])

    # ------------------------------------------------------------------
    # 2. Preprocessing
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2 – Preprocessing")
    logger.info("=" * 60)
    preprocessor = WeatherPreprocessor(iqr_multiplier=3.0)
    df_preprocessed = preprocessor.fit_transform(df_clean)
    logger.info("Preprocessing report: %s", preprocessor.get_report())

    # ------------------------------------------------------------------
    # 3. EDA
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3 – Exploratory Data Analysis")
    logger.info("=" * 60)
    eda = EDAAnalyzer(df_preprocessed, figure_dir="reports/figures")
    stats = eda.compute_statistics()
    logger.info("Mean Temp: %s°C | Max: %s°C | Min: %s°C",
                stats.get("temp_mean"), stats.get("temp_max"), stats.get("temp_min"))
    logger.info("Hottest Day: %s | Coldest Day: %s",
                stats.get("hottest_day"), stats.get("coldest_day"))
    figure_paths = eda.generate_all_static_plots()
    logger.info("Saved %d EDA figures.", len(figure_paths))

    # ------------------------------------------------------------------
    # 4. Feature Engineering
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4 – Feature Engineering")
    logger.info("=" * 60)
    fe = FeatureEngineer(target_col="temp_avg")
    df_engineered = fe.transform(df_preprocessed)
    X, y = fe.get_model_ready(df_engineered)
    logger.info("Feature matrix shape: %s | Target: %s", X.shape, y.shape)

    # Save processed dataset
    processed_path = "data/processed/weather_engineered.csv"
    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    df_engineered.to_csv(processed_path, index=False)
    logger.info("Engineered dataset saved → %s", processed_path)

    # ------------------------------------------------------------------
    # 5. Model Training
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 5 – Model Training")
    logger.info("=" * 60)
    trainer = ModelTrainer(test_size=0.2, random_state=42)
    trainer.prepare_splits(X, y, date_series=df_engineered["date"])

    # Optionally skip slow models
    import src.train_models as tm_module
    if args.skip_prophet:
        tm_module.PROPHET_AVAILABLE = False
    if args.skip_arima:
        tm_module.STATSMODELS_AVAILABLE = False

    trained_models = trainer.train_all()
    saved_paths = trainer.save_all_models()
    logger.info("Models saved: %s", list(saved_paths.keys()))

    # ------------------------------------------------------------------
    # 6. Evaluation
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 6 – Model Evaluation")
    logger.info("=" * 60)
    X_test, y_test = trainer.get_test_data()
    ts_test = trainer.get_ts_test()

    evaluator = ModelEvaluator()
    evaluator.evaluate_all(trained_models, X_test, y_test, ts_test)
    comparison_df = evaluator.get_comparison_df()
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 60)
    print(comparison_df.to_string(index=False))
    print(f"\n🏆 Best Model: {evaluator.best_model_name}")

    json_path, csv_path = evaluator.save_report()
    logger.info("Evaluation reports saved → %s, %s", json_path, csv_path)

    _ = evaluator.plot_model_comparison()

    # ------------------------------------------------------------------
    # 7. Forecasting
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 7 – Forecasting (%d days)", args.forecast_days)
    logger.info("=" * 60)
    best_name = evaluator.best_model_name or "RandomForest"
    best_model = trained_models[best_name]

    forecaster = Forecaster(
        model=best_model,
        model_name=best_name,
        df_engineered=df_engineered,
        target_col="temp_avg",
    )
    forecast_df = forecaster.forecast(periods=args.forecast_days)
    trend = forecaster.get_trend_direction(forecast_df)
    summary = forecaster.forecast_summary(forecast_df)

    print("\n" + "=" * 60)
    print(f"FORECAST SUMMARY ({args.forecast_days} days) using {best_name}")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:20s}: {v}")

    forecast_csv = f"reports/evaluation_reports/forecast_{args.forecast_days}d.csv"
    forecast_df.to_csv(forecast_csv, index=False)
    logger.info("Forecast saved → %s", forecast_csv)

    # ------------------------------------------------------------------
    # 8. Anomaly Detection
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 8 – Anomaly Detection")
    logger.info("=" * 60)
    detector = AnomalyDetector(z_threshold=3.0, iqr_multiplier=2.5)
    df_anomaly = detector.detect_combined(df_preprocessed)
    anomaly_report = detector.get_report()
    logger.info("Anomaly report: %s", anomaly_report)

    # ------------------------------------------------------------------
    # 9. Clustering & Climate Analysis
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 9 – Clustering & Climate Analysis")
    logger.info("=" * 60)
    clusterer = WeatherClusterer()
    df_clustered = clusterer.fit(df_preprocessed)
    cluster_summary = clusterer.get_cluster_summary()
    print("\n" + "=" * 60)
    print("WEATHER PATTERN CLUSTERS")
    print("=" * 60)
    print(cluster_summary.to_string(index=False))

    climate = ClimateChangeAnalyzer()
    trend_info = climate.compute_trend(df_preprocessed)
    print(f"\n🌍 Climate Trend: {trend_info.get('direction', 'N/A')} "
          f"| Slope: {trend_info.get('slope_per_year', 'N/A')} °C/year")

    # ------------------------------------------------------------------
    # 10. PDF Report
    # ------------------------------------------------------------------
    if not args.no_pdf:
        logger.info("=" * 60)
        logger.info("STEP 10 – PDF Report Generation")
        logger.info("=" * 60)
        reporter = ReportGenerator(output_dir="reports")
        pdf_path = reporter.generate(
            stats=stats,
            eval_df=comparison_df,
            forecast_df=forecast_df,
            figure_paths=figure_paths,
            best_model=evaluator.best_model_name,
            dataset_name=Path(args.dataset).name,
        )
        if pdf_path:
            logger.info("PDF report → %s", pdf_path)

    logger.info("=" * 60)
    logger.info("✅  Pipeline complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
