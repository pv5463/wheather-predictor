"""
evaluate.py
===========
Evaluates trained models using regression and time-series metrics.

Classes:
    ModelEvaluator: Computes MAE, MSE, RMSE, R², MAPE and generates
                    comparison tables and visualisations.
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

logger = logging.getLogger(__name__)

REPORT_DIR = Path("reports/evaluation_reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error, ignoring zeros in y_true."""
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


class ModelEvaluator:
    """
    Computes and compares metrics across all trained models.

    Attributes:
        results (dict): ``{model_name: {metric: value}}``
        best_model_name (str): Name of the best-performing model by RMSE.
    """

    def __init__(self, report_dir: str = "reports/evaluation_reports") -> None:
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.results: Dict[str, Dict[str, float]] = {}
        self.best_model_name: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate_sklearn(
        self,
        name: str,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, float]:
        """
        Evaluate a scikit-learn compatible model (LinearRegression, RF, XGB).

        Returns:
            Dict of metric values.
        """
        y_pred = model.predict(X_test)
        metrics = self._compute_metrics(y_test.values, y_pred, name)
        self.results[name] = metrics
        return metrics

    def evaluate_arima(
        self,
        name: str,
        arima_result: Any,
        ts_test: pd.Series,
    ) -> Dict[str, float]:
        """
        Evaluate a fitted ARIMA result object.

        Args:
            arima_result: statsmodels ARIMAResultsWrapper.
            ts_test: Held-out time-series.
        """
        try:
            forecast = arima_result.forecast(steps=len(ts_test))
            metrics = self._compute_metrics(ts_test.values, forecast.values, name)
        except Exception as exc:
            logger.warning("ARIMA evaluation failed: %s", exc)
            metrics = self._null_metrics(name)
        self.results[name] = metrics
        return metrics

    def evaluate_prophet(
        self,
        name: str,
        prophet_model: Any,
        ts_test: pd.Series,
    ) -> Dict[str, float]:
        """
        Evaluate a fitted Prophet model on the test period.

        Args:
            prophet_model: Fitted Prophet instance.
            ts_test: Held-out time-series indexed by datetime.
        """
        try:
            future = pd.DataFrame({"ds": ts_test.index})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forecast = prophet_model.predict(future)
            y_pred = forecast["yhat"].values
            metrics = self._compute_metrics(ts_test.values, y_pred, name)
        except Exception as exc:
            logger.warning("Prophet evaluation failed: %s", exc)
            metrics = self._null_metrics(name)
        self.results[name] = metrics
        return metrics

    def evaluate_all(
        self,
        trained_models: Dict[str, Any],
        X_test: Optional[pd.DataFrame],
        y_test: Optional[pd.Series],
        ts_test: Optional[pd.Series] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all models in ``trained_models``.

        Args:
            trained_models: ``{name: fitted_model}`` from ModelTrainer.
            X_test: Feature test set (for sklearn models).
            y_test: Target test set (for sklearn models).
            ts_test: Time-series test (for ARIMA / Prophet).

        Returns:
            Dict of ``{model_name: metrics_dict}``.
        """
        for name, model in trained_models.items():
            if name == "ARIMA":
                if ts_test is not None:
                    self.evaluate_arima(name, model, ts_test)
            elif name == "Prophet":
                if ts_test is not None:
                    self.evaluate_prophet(name, model, ts_test)
            else:
                if X_test is not None and y_test is not None:
                    self.evaluate_sklearn(name, model, X_test, y_test)

        self._select_best_model()
        logger.info("Best model by RMSE: %s", self.best_model_name)
        return self.results

    def get_comparison_df(self) -> pd.DataFrame:
        """Return a sorted DataFrame comparing all models."""
        if not self.results:
            return pd.DataFrame()
        df = pd.DataFrame(self.results).T
        df.index.name = "Model"
        return df.sort_values("RMSE").reset_index()

    def save_report(self) -> Tuple[str, str]:
        """Save evaluation results as JSON and CSV. Returns (json_path, csv_path)."""
        json_path = str(self.report_dir / "evaluation_results.json")
        csv_path  = str(self.report_dir / "evaluation_results.csv")

        with open(json_path, "w") as f:
            json.dump(self.results, f, indent=2)

        self.get_comparison_df().to_csv(csv_path, index=False)
        logger.info("Evaluation report saved → %s, %s", json_path, csv_path)
        return json_path, csv_path

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_model_comparison(self, save: bool = True) -> str:
        """Bar chart comparing RMSE of all models."""
        df = self.get_comparison_df()
        if df.empty:
            return ""

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#EF4444" if m == self.best_model_name else "#6B7280"
                  for m in df["Model"]]
        bars = ax.bar(df["Model"], df["RMSE"], color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
        ax.set_title("Model Comparison – RMSE (lower is better)", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Model")
        ax.set_ylabel("RMSE (°C)")
        plt.tight_layout()

        path = "reports/figures/model_comparison_rmse.png"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plotly_comparison(self) -> go.Figure:
        """Interactive grouped bar chart of all metrics."""
        df = self.get_comparison_df()
        if df.empty:
            return go.Figure()

        metric_cols = ["MAE", "RMSE", "R2", "MAPE"]
        available = [c for c in metric_cols if c in df.columns]

        fig = go.Figure()
        for metric in available:
            fig.add_trace(go.Bar(
                name=metric, x=df["Model"], y=df[metric],
                text=df[metric].round(3), textposition="outside",
            ))

        fig.update_layout(
            barmode="group",
            title="📊 Model Performance Comparison",
            xaxis_title="Model", yaxis_title="Metric Value",
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        return fig

    def plotly_actual_vs_predicted(
        self,
        name: str,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        dates: Optional[pd.Series] = None,
    ) -> go.Figure:
        """Line chart overlaying actual vs predicted for a sklearn model."""
        y_pred = model.predict(X_test)
        x_axis = dates.values if dates is not None else np.arange(len(y_test))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_axis, y=y_test.values,
            mode="lines", name="Actual",
            line=dict(color="#3B82F6"),
        ))
        fig.add_trace(go.Scatter(
            x=x_axis, y=y_pred,
            mode="lines", name=f"Predicted ({name})",
            line=dict(color="#F59E0B", dash="dash"),
        ))
        fig.update_layout(
            title=f"🎯 Actual vs Predicted – {name}",
            xaxis_title="Date" if dates is not None else "Sample",
            yaxis_title="Temperature (°C)",
            template="plotly_dark",
            hovermode="x unified",
        )
        return fig

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, name: str
    ) -> Dict[str, float]:
        mae  = float(mean_absolute_error(y_true, y_pred))
        mse  = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2   = float(r2_score(y_true, y_pred))
        mape = _mape(y_true, y_pred)

        logger.info(
            "[%s] MAE=%.3f  RMSE=%.3f  R²=%.4f  MAPE=%.2f%%",
            name, mae, rmse, r2, mape,
        )
        return {
            "MAE": round(mae, 4),
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "MAPE": round(mape, 4),
        }

    def _null_metrics(self, name: str) -> Dict[str, float]:
        logger.warning("Returning null metrics for %s.", name)
        return {"MAE": float("nan"), "MSE": float("nan"),
                "RMSE": float("nan"), "R2": float("nan"), "MAPE": float("nan")}

    def _select_best_model(self) -> None:
        """Select best model by lowest RMSE (ignoring NaN)."""
        best_rmse = float("inf")
        for name, metrics in self.results.items():
            rmse = metrics.get("RMSE", float("inf"))
            if not np.isnan(rmse) and rmse < best_rmse:
                best_rmse = rmse
                self.best_model_name = name
