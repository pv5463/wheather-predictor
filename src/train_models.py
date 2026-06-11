"""
train_models.py
===============
Trains multiple forecasting models on weather data.

Models Implemented:
    1. LinearRegression   (scikit-learn)
    2. RandomForestRegressor (scikit-learn)
    3. XGBoostRegressor   (xgboost)
    4. ARIMA              (statsmodels)
    5. Prophet            (facebook-prophet)

Classes:
    ModelTrainer: Manages training, saving, and loading of all models.
"""

import logging
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

# scikit-learn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not installed; XGBRegressor will be skipped.")

# statsmodels ARIMA
try:
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    warnings.warn("statsmodels not installed; ARIMA will be skipped.")

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    warnings.warn("Prophet not installed; Prophet model will be skipped.")

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models/saved_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class ModelTrainer:
    """
    Train, save, and load multiple weather forecasting models.

    After calling ``train_all()``, each fitted model is available in
    ``self.trained_models`` keyed by model name.

    Attributes:
        trained_models (dict): ``{name: fitted_model_or_result}``
        model_meta (dict): Metadata (hyperparameters, training size, etc.)
        test_size (float): Fraction of data held out for evaluation.
    """

    def __init__(
        self,
        test_size: float = 0.2,
        model_dir: str = "models/saved_models",
        random_state: int = 42,
    ) -> None:
        self.test_size = test_size
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.trained_models: Dict[str, Any] = {}
        self.model_meta: Dict[str, Any] = {}
        self._X_train: Optional[pd.DataFrame] = None
        self._X_test: Optional[pd.DataFrame] = None
        self._y_train: Optional[pd.Series] = None
        self._y_test: Optional[pd.Series] = None
        self._ts_train: Optional[pd.Series] = None
        self._ts_test: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare_splits(
        self, X: pd.DataFrame, y: pd.Series, date_series: Optional[pd.Series] = None
    ) -> None:
        """
        Create time-aware train/test splits.

        Args:
            X: Feature matrix.
            y: Target series.
            date_series: Date column (for time-series models).
        """
        split_idx = int(len(X) * (1 - self.test_size))
        self._X_train = X.iloc[:split_idx]
        self._X_test  = X.iloc[split_idx:]
        self._y_train = y.iloc[:split_idx]
        self._y_test  = y.iloc[split_idx:]

        if date_series is not None:
            self._ts_train = pd.Series(
                self._y_train.values,
                index=pd.DatetimeIndex(date_series.iloc[:split_idx].values),
            )
            self._ts_test = pd.Series(
                self._y_test.values,
                index=pd.DatetimeIndex(date_series.iloc[split_idx:].values),
            )

        logger.info(
            "Train size: %d | Test size: %d", split_idx, len(X) - split_idx
        )

    def train_all(self) -> Dict[str, Any]:
        """
        Train all available models and save them.

        Returns:
            Dictionary of ``{model_name: fitted_model}``.
        """
        if self._X_train is None:
            raise RuntimeError("Call prepare_splits() before train_all().")

        self._train_linear_regression()
        self._train_random_forest()
        if XGBOOST_AVAILABLE:
            self._train_xgboost()
        if STATSMODELS_AVAILABLE and self._ts_train is not None:
            self._train_arima()
        if PROPHET_AVAILABLE and self._ts_train is not None:
            self._train_prophet()

        logger.info("Trained models: %s", list(self.trained_models.keys()))
        return self.trained_models

    def get_test_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Return held-out test features and labels."""
        return self._X_test, self._y_test

    def get_ts_test(self) -> Optional[pd.Series]:
        """Return held-out time-series test (for ARIMA/Prophet eval)."""
        return self._ts_test

    def save_model(self, name: str) -> str:
        """Persist a trained model to disk and return its path."""
        model = self.trained_models.get(name)
        if model is None:
            raise ValueError(f"Model '{name}' not found in trained_models.")
        path = self.model_dir / f"{name}.pkl"
        joblib.dump(model, path)
        logger.info("Saved model '%s' → %s", name, path)
        return str(path)

    def save_all_models(self) -> Dict[str, str]:
        """Save all trained models. Returns ``{name: path}``."""
        paths = {}
        for name in self.trained_models:
            paths[name] = self.save_model(name)
        return paths

    @staticmethod
    def load_model(path: str) -> Any:
        """Load a persisted model from disk."""
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Individual trainers
    # ------------------------------------------------------------------

    def _train_linear_regression(self) -> None:
        logger.info("Training LinearRegression …")
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ])
        pipe.fit(self._X_train, self._y_train)
        self.trained_models["LinearRegression"] = pipe
        self.model_meta["LinearRegression"] = {"type": "sklearn_pipeline"}

    def _train_random_forest(self) -> None:
        logger.info("Training RandomForestRegressor …")
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=3,
                random_state=self.random_state,
                n_jobs=-1,
            )),
        ])
        pipe.fit(self._X_train, self._y_train)
        self.trained_models["RandomForest"] = pipe
        self.model_meta["RandomForest"] = {
            "type": "sklearn_pipeline",
            "n_estimators": 200,
            "max_depth": 12,
        }

    def _train_xgboost(self) -> None:
        logger.info("Training XGBoostRegressor …")
        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            verbosity=0,
            n_jobs=-1,
        )
        model.fit(
            self._X_train, self._y_train,
            eval_set=[(self._X_test, self._y_test)],
            verbose=False,
        )
        self.trained_models["XGBoost"] = model
        self.model_meta["XGBoost"] = {
            "type": "xgboost",
            "n_estimators": 300,
            "learning_rate": 0.05,
        }

    def _train_arima(self) -> None:
        """Fit ARIMA(5,1,0) on training time-series."""
        logger.info("Training ARIMA …")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arima_model = ARIMA(self._ts_train, order=(5, 1, 0))
                arima_result = arima_model.fit()
            self.trained_models["ARIMA"] = arima_result
            self.model_meta["ARIMA"] = {"type": "arima", "order": "(5,1,0)"}
        except Exception as exc:
            logger.warning("ARIMA training failed: %s", exc)

    def _train_prophet(self) -> None:
        """Fit Facebook Prophet on training time-series."""
        logger.info("Training Prophet …")
        try:
            prophet_df = pd.DataFrame({
                "ds": self._ts_train.index,
                "y": self._ts_train.values,
            })
            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.05,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(prophet_df)
            self.trained_models["Prophet"] = m
            self.model_meta["Prophet"] = {"type": "prophet"}
        except Exception as exc:
            logger.warning("Prophet training failed: %s", exc)
