"""
feature_engineering.py
=======================
Creates date-based, rolling, lag, and trend features from cleaned weather data.

Classes:
    FeatureEngineer: Adds all ML-ready features to the DataFrame in place.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


class FeatureEngineer:
    """
    Generates date-based, rolling-window, lag, and trend features.

    All features are added to a copy of the input DataFrame. The original
    is never mutated.

    Attributes:
        target_col (str): Column used as the primary prediction target.
        feature_cols (list[str]): All engineered feature column names added.
    """

    def __init__(self, target_col: str = "temp_avg") -> None:
        """
        Args:
            target_col: Column name for the main prediction target variable.
        """
        self.target_col = target_col
        self.feature_cols: List[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the full feature engineering pipeline.

        Args:
            df: Preprocessed DataFrame with at least ``date`` and ``temp_avg`` columns.

        Returns:
            New DataFrame enriched with all engineered features.
        """
        df = df.copy()
        df = df.sort_values("date").reset_index(drop=True)

        df = self._add_date_features(df)
        df = self._add_rolling_features(df)
        df = self._add_lag_features(df)
        df = self._add_trend_features(df)

        # Drop rows that gained NaN from lag/rolling (head of series)
        initial = len(df)
        df.dropna(subset=[c for c in self.feature_cols if c in df.columns], inplace=True)
        df.reset_index(drop=True, inplace=True)
        dropped = initial - len(df)
        if dropped:
            logger.info(
                "Dropped %d warm-up rows after feature engineering.", dropped
            )

        logger.info(
            "Feature engineering complete. Added %d features.", len(self.feature_cols)
        )
        return df

    def get_feature_columns(self) -> List[str]:
        """Return list of all engineered feature column names."""
        return self.feature_cols.copy()

    def get_model_ready(
        self, df: pd.DataFrame, extra_exclude: Optional[List[str]] = None
    ) -> tuple:
        """
        Split DataFrame into X (features) and y (target).

        Args:
            df: Engineered DataFrame.
            extra_exclude: Additional columns to exclude from X.

        Returns:
            Tuple of (X: pd.DataFrame, y: pd.Series).
        """
        exclude = {"date", "is_outlier", "conditions", self.target_col}
        if extra_exclude:
            exclude.update(extra_exclude)

        # Only keep numeric, non-excluded columns
        feature_cols = [
            c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]
        X = df[feature_cols]
        y = df[self.target_col]
        return X, y

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _add_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract year, month, day, day-of-week, quarter, week, season."""
        dt = df["date"].dt
        features = {
            "year": dt.year,
            "month": dt.month,
            "day": dt.day,
            "day_of_week": dt.dayofweek,       # 0=Mon … 6=Sun
            "quarter": dt.quarter,
            "week_number": dt.isocalendar().week.astype(int),
            "day_of_year": dt.dayofyear,
            "season": dt.month.map(SEASON_MAP),
            "season_num": dt.month.map(
                {m: i for i, (m, _) in enumerate(
                    sorted({v: k for k, v in SEASON_MAP.items()}.items())
                )}
            ),
        }
        for name, series in features.items():
            df[name] = series
            if name not in ("season",):
                self.feature_cols.append(name)
        return df

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add 7-, 14-, 30-day rolling means and std of the target column."""
        windows = [7, 14, 30]
        for w in windows:
            col_mean = f"rolling_mean_{w}d"
            col_std  = f"rolling_std_{w}d"
            df[col_mean] = (
                df[self.target_col].rolling(window=w, min_periods=1).mean()
            )
            df[col_std] = (
                df[self.target_col].rolling(window=w, min_periods=1).std().fillna(0)
            )
            self.feature_cols += [col_mean, col_std]
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add 1-, 7-, 30-day lag values of the target column."""
        lags = [1, 7, 30]
        for lag in lags:
            col = f"lag_{lag}d"
            df[col] = df[self.target_col].shift(lag)
            self.feature_cols.append(col)
        return df

    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add temperature difference and rate-of-change features."""
        df["temp_diff_1d"] = df[self.target_col].diff(1)
        df["temp_diff_7d"] = df[self.target_col].diff(7)
        df["temp_pct_change"] = df[self.target_col].pct_change(1).replace(
            [np.inf, -np.inf], 0
        )
        self.feature_cols += ["temp_diff_1d", "temp_diff_7d", "temp_pct_change"]
        return df
