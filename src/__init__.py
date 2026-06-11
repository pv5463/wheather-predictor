"""
__init__.py
===========
Weather Temperature Prediction – src package initialiser.

Exposes the primary public classes for easy imports:

    from src import DataLoader, WeatherPreprocessor, FeatureEngineer, ...
"""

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

__all__ = [
    "DataLoader",
    "WeatherPreprocessor",
    "FeatureEngineer",
    "EDAAnalyzer",
    "ModelTrainer",
    "ModelEvaluator",
    "Forecaster",
    "AnomalyDetector",
    "WeatherClusterer",
    "ClimateChangeAnalyzer",
    "ReportGenerator",
]
