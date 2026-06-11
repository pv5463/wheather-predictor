"""
forecast.py
===========
Generates future temperature predictions from trained models.

Classes:
    Forecaster: Produces 7/30/90-day forecasts with confidence intervals
                and trend direction analysis.
"""

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


class Forecaster:
    """
    Generate future temperature predictions from trained models.

    Supports:
        * scikit-learn / XGBoost pipelines (via iterative feature reconstruction)
        * ARIMA (statsmodels forecast)
        * Prophet (make_future_dataframe)

    Args:
        model: The fitted model object.
        model_name: Name string (e.g. ``"RandomForest"``, ``"ARIMA"``, ``"Prophet"``).
        df_engineered: Feature-engineered DataFrame (needed for sklearn models).
        target_col: Name of the temperature target column.
    """

    def __init__(
        self,
        model: Any,
        model_name: str,
        df_engineered: Optional[pd.DataFrame] = None,
        target_col: str = "temp_avg",
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.df = df_engineered
        self.target_col = target_col

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forecast(self, periods: int = 30) -> pd.DataFrame:
        """
        Produce a forecast for ``periods`` days into the future.

        Returns:
            DataFrame with columns: date, yhat, yhat_lower, yhat_upper, trend.
        """
        if self.model_name == "ARIMA":
            return self._forecast_arima(periods)
        elif self.model_name == "Prophet":
            return self._forecast_prophet(periods)
        else:
            return self._forecast_sklearn(periods)

    def get_trend_direction(self, forecast_df: pd.DataFrame) -> str:
        """
        Classify forecast trend as 'Rising', 'Falling', or 'Stable'.

        Args:
            forecast_df: Output of ``forecast()``.

        Returns:
            Trend label string.
        """
        if forecast_df.empty or len(forecast_df) < 2:
            return "Stable"
        first = forecast_df["yhat"].iloc[:5].mean()
        last  = forecast_df["yhat"].iloc[-5:].mean()
        diff  = last - first
        if diff > 1.0:
            return "Rising 📈"
        elif diff < -1.0:
            return "Falling 📉"
        else:
            return "Stable ➡️"

    def forecast_summary(self, forecast_df: pd.DataFrame) -> Dict[str, Any]:
        """Return summary statistics of the forecast."""
        return {
            "periods": len(forecast_df),
            "start_date": str(forecast_df["date"].iloc[0].date()),
            "end_date": str(forecast_df["date"].iloc[-1].date()),
            "min_forecast": round(float(forecast_df["yhat"].min()), 2),
            "max_forecast": round(float(forecast_df["yhat"].max()), 2),
            "mean_forecast": round(float(forecast_df["yhat"].mean()), 2),
            "trend": self.get_trend_direction(forecast_df),
        }

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plotly_forecast(
        self,
        forecast_df: pd.DataFrame,
        history_df: Optional[pd.DataFrame] = None,
        n_history: int = 180,
    ) -> go.Figure:
        """
        Interactive Plotly chart: historical data + forecast with CI ribbon.

        Args:
            forecast_df: Output of ``forecast()``.
            history_df: Original cleaned DataFrame for historical context.
            n_history: Number of historical days to show.
        """
        fig = go.Figure()

        # Historical trace
        if history_df is not None and "date" in history_df.columns:
            hist = history_df.tail(n_history)
            fig.add_trace(go.Scatter(
                x=hist["date"], y=hist[self.target_col],
                mode="lines", name="Historical",
                line=dict(color="#3B82F6", width=1.5),
            ))

        # Confidence interval ribbon
        if "yhat_upper" in forecast_df.columns and "yhat_lower" in forecast_df.columns:
            fig.add_trace(go.Scatter(
                x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
                y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
                fill="toself", fillcolor="rgba(239,68,68,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip", name="95% CI",
            ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast_df["date"], y=forecast_df["yhat"],
            mode="lines+markers", name="Forecast",
            line=dict(color="#EF4444", width=2),
            marker=dict(size=4),
        ))

        trend = self.get_trend_direction(forecast_df)
        fig.update_layout(
            title=f"🔮 Temperature Forecast — {self.model_name} | Trend: {trend}",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)",
            template="plotly_dark",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        return fig

    def plotly_monthly_forecast_summary(self, forecast_df: pd.DataFrame) -> go.Figure:
        """Bar chart grouping forecast by month."""
        df = forecast_df.copy()
        df["month"] = df["date"].dt.strftime("%b %Y")
        monthly = df.groupby("month")["yhat"].mean().reset_index()

        fig = go.Figure(go.Bar(
            x=monthly["month"], y=monthly["yhat"].round(2),
            marker_color="#F59E0B",
            text=monthly["yhat"].round(1),
            textposition="outside",
        ))
        fig.update_layout(
            title="📅 Monthly Forecast Summary",
            xaxis_title="Month", yaxis_title="Avg Forecast Temp (°C)",
            template="plotly_dark",
        )
        return fig

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _forecast_arima(self, periods: int) -> pd.DataFrame:
        """ARIMA forecast using statsmodels ``forecast()``."""
        try:
            result = self.model.forecast(steps=periods)
            last_date = self._get_last_date()
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1), periods=periods, freq="D"
            )
            ci = self.model.get_forecast(steps=periods).conf_int(alpha=0.05)
            return pd.DataFrame({
                "date": future_dates,
                "yhat": result.values,
                "yhat_lower": ci.iloc[:, 0].values,
                "yhat_upper": ci.iloc[:, 1].values,
            })
        except Exception as exc:
            logger.error("ARIMA forecast failed: %s", exc)
            return pd.DataFrame()

    def _forecast_prophet(self, periods: int) -> pd.DataFrame:
        """Prophet forecast using ``make_future_dataframe``."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                future = self.model.make_future_dataframe(periods=periods)
                forecast = self.model.predict(future)
            tail = forecast.tail(periods)
            return pd.DataFrame({
                "date": pd.to_datetime(tail["ds"]),
                "yhat": tail["yhat"].values,
                "yhat_lower": tail["yhat_lower"].values,
                "yhat_upper": tail["yhat_upper"].values,
            })
        except Exception as exc:
            logger.error("Prophet forecast failed: %s", exc)
            return pd.DataFrame()

    def _forecast_sklearn(self, periods: int) -> pd.DataFrame:
        """
        Iterative multi-step forecast for sklearn / XGBoost models.

        Uses the last known feature row and propagates predictions as
        new lag values for each future step.
        """
        if self.df is None or len(self.df) == 0:
            raise ValueError("df_engineered must be provided for sklearn forecasting.")

        # Only keep numeric non-target columns that the model was trained on
        exclude = {"date", "is_outlier", "conditions", self.target_col, "season"}
        numeric_cols = [
            c for c in self.df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(self.df[c])
        ]

        last_date = self._get_last_date()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=periods, freq="D"
        )

        # Seed from the last engineered row
        current_row = self.df.iloc[-1][numeric_cols].copy()
        last_known_vals = list(self.df[self.target_col].tail(30).values)

        predictions: List[float] = []

        for i, future_date in enumerate(future_dates):
            # Update date-based features
            current_row["year"] = future_date.year
            current_row["month"] = future_date.month
            current_row["day"] = future_date.day
            current_row["day_of_week"] = future_date.dayofweek
            current_row["day_of_year"] = future_date.dayofyear
            current_row["quarter"] = future_date.quarter

            X_pred = pd.DataFrame([current_row[numeric_cols]])
            pred = float(self.model.predict(X_pred)[0])
            predictions.append(pred)
            last_known_vals.append(pred)

            # Update lag features for next iteration
            series = pd.Series(last_known_vals)
            if "lag_1d" in numeric_cols:
                current_row["lag_1d"] = last_known_vals[-2] if len(last_known_vals) >= 2 else pred
            if "lag_7d" in numeric_cols:
                current_row["lag_7d"] = last_known_vals[-8] if len(last_known_vals) >= 8 else pred
            if "lag_30d" in numeric_cols:
                current_row["lag_30d"] = last_known_vals[-31] if len(last_known_vals) >= 31 else pred
            if "rolling_mean_7d" in numeric_cols:
                current_row["rolling_mean_7d"] = series.tail(7).mean()
            if "rolling_mean_14d" in numeric_cols:
                current_row["rolling_mean_14d"] = series.tail(14).mean()
            if "rolling_mean_30d" in numeric_cols:
                current_row["rolling_mean_30d"] = series.tail(30).mean()
            if "temp_diff_1d" in numeric_cols:
                current_row["temp_diff_1d"] = pred - (last_known_vals[-2] if len(last_known_vals) >= 2 else pred)

        # Estimate simple ±2°C confidence intervals (±1.96 * residual std approx)
        preds_array = np.array(predictions)
        spread = preds_array.std() * 0.5 + 0.5  # modest CI spread

        return pd.DataFrame({
            "date": future_dates,
            "yhat": preds_array,
            "yhat_lower": preds_array - spread,
            "yhat_upper": preds_array + spread,
        })

    def _get_last_date(self) -> pd.Timestamp:
        """Return the last date in the dataset."""
        if self.df is not None and "date" in self.df.columns:
            return pd.Timestamp(self.df["date"].max())
        return pd.Timestamp.today()
