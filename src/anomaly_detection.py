"""
anomaly_detection.py
====================
Identifies unusual temperature spikes and drops in weather data.

Classes:
    AnomalyDetector: Uses Z-score and IQR methods to flag anomalies
                     and generates annotated Plotly visualizations.
"""

import logging
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    Detects anomalous temperature events using statistical methods.

    Methods:
        detect_zscore: Flag values where |z| > threshold.
        detect_iqr: Flag values outside IQR fences.
        detect_combined: Union of both methods.
        plot_anomalies: Annotated Plotly chart.
        get_report: Summary dict of detected anomalies.

    Args:
        target_col: Column to analyse (default: ``"temp_avg"``).
        z_threshold: Z-score cutoff for anomaly detection.
        iqr_multiplier: IQR fence multiplier.
    """

    def __init__(
        self,
        target_col: str = "temp_avg",
        z_threshold: float = 3.0,
        iqr_multiplier: float = 2.5,
    ) -> None:
        self.target_col = target_col
        self.z_threshold = z_threshold
        self.iqr_multiplier = iqr_multiplier
        self._df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a ``z_score`` column and flag anomalies where |z| > threshold.

        Returns:
            DataFrame with ``z_score`` and ``anomaly_z`` boolean columns.
        """
        df = df.copy()
        col = self.target_col
        mean = df[col].mean()
        std  = df[col].std()
        df["z_score"] = (df[col] - mean) / std
        df["anomaly_z"] = df["z_score"].abs() > self.z_threshold
        self._df = df
        logger.info(
            "Z-score anomalies detected: %d", df["anomaly_z"].sum()
        )
        return df

    def detect_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add IQR fence flags.

        Returns:
            DataFrame with ``anomaly_iqr`` boolean column.
        """
        df = df.copy()
        col = self.target_col
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lo  = q1 - self.iqr_multiplier * iqr
        hi  = q3 + self.iqr_multiplier * iqr
        df["anomaly_iqr"] = (df[col] < lo) | (df[col] > hi)
        logger.info(
            "IQR anomalies detected: %d  [fences: %.2f, %.2f]",
            df["anomaly_iqr"].sum(), lo, hi,
        )
        return df

    def detect_combined(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply both methods and produce a unified ``is_anomaly`` flag.

        Also classifies each anomaly as a *Spike* (high) or *Drop* (low).
        """
        df = self.detect_zscore(df)
        df = self.detect_iqr(df)
        df["is_anomaly"] = df["anomaly_z"] | df["anomaly_iqr"]

        # Classify direction
        median = df[self.target_col].median()
        df["anomaly_type"] = "Normal"
        df.loc[df["is_anomaly"] & (df[self.target_col] > median), "anomaly_type"] = "Spike"
        df.loc[df["is_anomaly"] & (df[self.target_col] <= median), "anomaly_type"] = "Drop"

        self._df = df
        return df

    def get_anomaly_df(self) -> pd.DataFrame:
        """Return only the anomalous rows."""
        if self._df is None or "is_anomaly" not in self._df.columns:
            raise RuntimeError("Run detect_combined() first.")
        return self._df[self._df["is_anomaly"]].copy()

    def get_report(self) -> Dict[str, Any]:
        """Return a summary of detected anomalies."""
        adf = self.get_anomaly_df()
        report: Dict[str, Any] = {
            "total_anomalies": len(adf),
            "spikes": int((adf["anomaly_type"] == "Spike").sum()),
            "drops":  int((adf["anomaly_type"] == "Drop").sum()),
        }
        if "date" in adf.columns and len(adf) > 0:
            report["most_extreme"] = {
                "date": str(
                    adf.loc[adf["z_score"].abs().idxmax(), "date"]
                    if "z_score" in adf.columns else adf["date"].iloc[0]
                ),
                "value": round(float(
                    adf.loc[adf[self.target_col].abs().idxmax(), self.target_col]
                ), 2),
            }
        return report

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plotly_anomalies(self) -> go.Figure:
        """
        Plotly chart with anomalies annotated as red/blue markers.
        """
        if self._df is None:
            raise RuntimeError("Run detect_combined() first.")
        df = self._df

        fig = go.Figure()

        # Normal time-series
        fig.add_trace(go.Scatter(
            x=df["date"], y=df[self.target_col],
            mode="lines", name="Temperature",
            line=dict(color="#3B82F6", width=1),
            opacity=0.7,
        ))

        # Spikes
        spikes = df[df["anomaly_type"] == "Spike"]
        if len(spikes):
            fig.add_trace(go.Scatter(
                x=spikes["date"], y=spikes[self.target_col],
                mode="markers", name="Spike",
                marker=dict(color="#EF4444", size=9, symbol="triangle-up"),
            ))

        # Drops
        drops = df[df["anomaly_type"] == "Drop"]
        if len(drops):
            fig.add_trace(go.Scatter(
                x=drops["date"], y=drops[self.target_col],
                mode="markers", name="Drop",
                marker=dict(color="#06B6D4", size=9, symbol="triangle-down"),
            ))

        fig.update_layout(
            title="🚨 Temperature Anomaly Detection",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)",
            template="plotly_dark",
            hovermode="x unified",
        )
        return fig
