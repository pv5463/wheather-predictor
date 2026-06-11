"""
preprocessing.py
================
Cleans and validates weather DataFrames after initial loading.

Classes:
    WeatherPreprocessor: Detects & removes outliers, validates ranges,
                         and produces preprocessing summary reports.
"""

import logging
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Physical plausibility bounds for each numeric field
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "temp_avg": (-60.0, 60.0),   # °C world extremes
    "temp_max": (-60.0, 65.0),
    "temp_min": (-70.0, 55.0),
    "humidity": (0.0, 100.0),    # %
    "wind_speed": (0.0, 400.0),  # km/h
    "pressure": (870.0, 1085.0), # hPa
    "rainfall": (0.0, 2000.0),   # mm/day extreme
    "visibility": (0.0, 100.0),  # km
}


class WeatherPreprocessor:
    """
    Advanced preprocessing pipeline for weather DataFrames.

    Methods apply sequentially:
        1. Physical bound clipping
        2. IQR-based outlier detection (flagging)
        3. Summary report generation
    """

    def __init__(self, iqr_multiplier: float = 3.0) -> None:
        """
        Args:
            iqr_multiplier: Multiplier for IQR fence; higher = fewer outliers flagged.
        """
        self.iqr_multiplier = iqr_multiplier
        self.report: Dict[str, Any] = {}
        self._df_before: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full preprocessing pipeline.

        Args:
            df: Cleaned DataFrame from DataLoader.

        Returns:
            Preprocessed DataFrame with outlier flags added.
        """
        self._df_before = df.copy()
        df = self._clip_physical_bounds(df)
        df = self._flag_iqr_outliers(df)
        self.report = self._build_report(df)
        logger.info(
            "Preprocessing complete. Outlier rows flagged: %d",
            int(df.get("is_outlier", pd.Series([False])).sum()),
        )
        return df

    def get_report(self) -> Dict[str, Any]:
        """Return the last preprocessing summary."""
        return self.report

    def get_clean_subset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return rows where ``is_outlier == False``."""
        if "is_outlier" in df.columns:
            return df[~df["is_outlier"]].copy()
        return df.copy()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _clip_physical_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clip numeric columns to physical plausibility bounds."""
        for col, (lo, hi) in PHYSICAL_BOUNDS.items():
            if col in df.columns:
                before_count = ((df[col] < lo) | (df[col] > hi)).sum()
                df[col] = df[col].clip(lower=lo, upper=hi)
                if before_count:
                    logger.debug(
                        "Clipped %d values in '%s' to [%s, %s]",
                        before_count, col, lo, hi,
                    )
        return df

    def _flag_iqr_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag rows where ANY numeric column falls outside IQR fences.
        Adds a boolean column ``is_outlier``.
        """
        numeric_cols = [c for c in PHYSICAL_BOUNDS if c in df.columns]
        outlier_mask = pd.Series(False, index=df.index)

        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lo_fence = q1 - self.iqr_multiplier * iqr
            hi_fence = q3 + self.iqr_multiplier * iqr
            col_outliers = (df[col] < lo_fence) | (df[col] > hi_fence)
            outlier_mask |= col_outliers

        df["is_outlier"] = outlier_mask
        return df

    def _build_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Build and return a preprocessing summary dict."""
        numeric_cols = [c for c in PHYSICAL_BOUNDS if c in df.columns]
        report: Dict[str, Any] = {
            "rows_before": len(self._df_before) if self._df_before is not None else len(df),
            "rows_after": len(df),
            "outlier_rows_flagged": int(df.get("is_outlier", pd.Series(dtype=bool)).sum()),
            "columns_processed": numeric_cols,
            "column_stats": {},
        }

        for col in numeric_cols:
            report["column_stats"][col] = {
                "mean": round(float(df[col].mean()), 3),
                "std": round(float(df[col].std()), 3),
                "min": round(float(df[col].min()), 3),
                "max": round(float(df[col].max()), 3),
                "skew": round(float(df[col].skew()), 3),
            }

        return report
