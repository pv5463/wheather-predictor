"""
data_loader.py
==============
Handles ingestion and initial validation of weather CSV datasets.

Classes:
    DataLoader: Manages loading, validation, and reporting of weather data.
"""

import os
import io
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name aliases: maps common alternative names → canonical column names
# ---------------------------------------------------------------------------
COLUMN_ALIASES: Dict[str, str] = {
    # Date
    "date": "date", "datetime": "date", "time": "date",
    "observation_date": "date", "obs_date": "date",
    # Temperature avg
    "meantemp": "temp_avg", "mean_temp": "temp_avg",
    "tavg": "temp_avg", "temp": "temp_avg",
    "temperature": "temp_avg", "avg_temp": "temp_avg",
    "average_temperature": "temp_avg",
    # Temperature max
    "maxtemp": "temp_max", "max_temp": "temp_max",
    "tmax": "temp_max", "temperaturemax": "temp_max",
    # Temperature min
    "mintemp": "temp_min", "min_temp": "temp_min",
    "tmin": "temp_min", "temperaturemin": "temp_min",
    # Humidity
    "humidity": "humidity", "relative_humidity": "humidity",
    "rh": "humidity", "dewpoint": "humidity",
    # Wind speed
    "wind_speed": "wind_speed", "windspeed": "wind_speed",
    "wind": "wind_speed", "wspd": "wind_speed",
    "wind_speed_kmh": "wind_speed",
    # Pressure
    "pressure": "pressure", "sealevelpressure": "pressure",
    "sea_level_pressure": "pressure", "atm_pressure": "pressure",
    "meanpressure": "pressure",
    # Rainfall / precipitation
    "rainfall": "rainfall", "rain": "rainfall",
    "precipitation": "rainfall", "precip": "rainfall",
    "prcp": "rainfall",
    # Visibility
    "visibility": "visibility", "vis": "visibility",
    # Weather condition
    "conditions": "conditions", "weather": "conditions",
    "weather_condition": "conditions", "description": "conditions",
}

REQUIRED_COLUMNS = ["date", "temp_avg"]
NUMERIC_COLUMNS = [
    "temp_avg", "temp_max", "temp_min",
    "humidity", "wind_speed", "pressure",
    "rainfall", "visibility",
]


class DataLoader:
    """
    Load, validate, and clean raw weather CSV datasets.

    Attributes:
        file_path (str | None): Path to the CSV file, if loaded from disk.
        raw_df (pd.DataFrame | None): The original, unmodified dataframe.
        df (pd.DataFrame | None): The processed/cleaned dataframe.
        report (dict): Data quality report generated after loading.
    """

    def __init__(self) -> None:
        self.file_path: Optional[str] = None
        self.raw_df: Optional[pd.DataFrame] = None
        self.df: Optional[pd.DataFrame] = None
        self.report: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_csv(
        self,
        source: "str | bytes | io.BytesIO",
        date_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load a weather CSV from a file path or an in-memory buffer.

        Args:
            source: File path string, raw bytes, or BytesIO buffer.
            date_col: Optional explicit name of the date column.

        Returns:
            Cleaned and validated DataFrame.

        Raises:
            ValueError: If required columns cannot be found.
        """
        logger.info("Loading dataset …")
        self.raw_df = self._read_source(source)
        self.df = self.raw_df.copy()

        # Pipeline
        self.df = self._normalize_columns(self.df)
        self.df = self._parse_dates(self.df, date_col)
        self.df = self._coerce_numerics(self.df)
        self.df = self.handle_missing()
        self.df = self.remove_duplicates()
        self.df = self._sort_chronologically(self.df)
        self.df = self._ensure_required_columns(self.df)
        self.report = self.generate_report()

        logger.info(
            "Dataset loaded: %d rows × %d columns",
            len(self.df), len(self.df.columns),
        )
        return self.df

    def handle_missing(self) -> pd.DataFrame:
        """
        Fill or drop missing values in the dataframe.

        Strategy:
            - Numeric columns: forward-fill then backward-fill; remaining NaN → column median
            - Categorical columns: fill with 'Unknown'
        Returns:
            DataFrame with missing values handled.
        """
        if self.df is None:
            raise RuntimeError("Call load_csv() first.")

        df = self.df.copy()
        for col in df.select_dtypes(include=np.number).columns:
            before = df[col].isna().sum()
            df[col] = df[col].ffill().bfill()
            # Fill remaining with median
            df[col] = df[col].fillna(df[col].median())
            after = df[col].isna().sum()
            if before:
                logger.debug("Column '%s': filled %d missing → %d remaining", col, before, after)

        for col in df.select_dtypes(include="object").columns:
            if col != "date":
                df[col] = df[col].fillna("Unknown")

        self.df = df
        return self.df

    def remove_duplicates(self) -> pd.DataFrame:
        """Remove duplicate rows, keeping the first occurrence."""
        if self.df is None:
            raise RuntimeError("Call load_csv() first.")

        before = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = before - len(self.df)
        if removed:
            logger.info("Removed %d duplicate rows.", removed)
        return self.df

    def generate_report(self) -> Dict[str, Any]:
        """
        Generate a data quality summary report.

        Returns:
            Dictionary containing quality metrics.
        """
        if self.df is None or self.raw_df is None:
            raise RuntimeError("Call load_csv() first.")

        report = {
            "total_rows_raw": len(self.raw_df),
            "total_rows_clean": len(self.df),
            "total_columns": len(self.df.columns),
            "columns": list(self.df.columns),
            "date_range": {
                "start": str(self.df["date"].min()) if "date" in self.df.columns else "N/A",
                "end": str(self.df["date"].max()) if "date" in self.df.columns else "N/A",
            },
            "missing_values_raw": int(self.raw_df.isna().sum().sum()),
            "missing_values_clean": int(self.df.isna().sum().sum()),
            "duplicates_removed": len(self.raw_df) - len(self.df),
            "numeric_stats": {},
        }

        for col in NUMERIC_COLUMNS:
            if col in self.df.columns:
                report["numeric_stats"][col] = {
                    "mean": round(float(self.df[col].mean()), 2),
                    "std": round(float(self.df[col].std()), 2),
                    "min": round(float(self.df[col].min()), 2),
                    "max": round(float(self.df[col].max()), 2),
                    "missing_pct": round(
                        self.df[col].isna().mean() * 100, 2
                    ),
                }
        return report

    def get_summary_df(self) -> pd.DataFrame:
        """Return a DataFrame summarising missing values and data types."""
        if self.df is None:
            raise RuntimeError("Call load_csv() first.")
        summary = pd.DataFrame({
            "dtype": self.df.dtypes,
            "non_null": self.df.notna().sum(),
            "null": self.df.isna().sum(),
            "null_pct": (self.df.isna().mean() * 100).round(2),
            "unique": self.df.nunique(),
        })
        return summary

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_source(self, source: "str | bytes | io.BytesIO") -> pd.DataFrame:
        """Read CSV from various source types."""
        encodings = ["utf-8", "latin-1", "iso-8859-1"]
        if isinstance(source, (bytes, io.BytesIO)):
            buf = io.BytesIO(source) if isinstance(source, bytes) else source
            for enc in encodings:
                try:
                    buf.seek(0)
                    return pd.read_csv(buf, encoding=enc, low_memory=False)
                except UnicodeDecodeError:
                    continue
            raise ValueError("Could not decode the uploaded file.")
        else:
            self.file_path = str(source)
            for enc in encodings:
                try:
                    return pd.read_csv(source, encoding=enc, low_memory=False)
                except UnicodeDecodeError:
                    continue
            raise ValueError(f"Could not decode file: {source}")

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace and lowercase column names, then apply aliases."""
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns}, inplace=True)
        return df

    def _parse_dates(self, df: pd.DataFrame, date_col: Optional[str] = None) -> pd.DataFrame:
        """Detect and parse the date column."""
        if date_col and date_col in df.columns:
            col = date_col
        elif "date" in df.columns:
            col = "date"
        else:
            # Heuristic: find first column parseable as date
            for c in df.columns:
                if df[c].dtype == object:
                    try:
                        pd.to_datetime(df[c].iloc[:5])
                        col = c
                        df.rename(columns={c: "date"}, inplace=True)
                        col = "date"
                        break
                    except Exception:
                        continue
            else:
                raise ValueError(
                    "No date column detected. Please ensure your CSV has a date column."
                )

        df["date"] = pd.to_datetime(df[col], errors="coerce")
        invalid = df["date"].isna().sum()
        if invalid:
            logger.warning("%d rows had unparseable dates and will be dropped.", invalid)
            df.dropna(subset=["date"], inplace=True)
        return df

    def _coerce_numerics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert numeric columns to float, coercing errors to NaN."""
        for col in NUMERIC_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _sort_chronologically(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort dataframe by date ascending and reset index."""
        return df.sort_values("date").reset_index(drop=True)

    def _ensure_required_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate that required columns exist; synthesise temp_avg if possible."""
        if "temp_avg" not in df.columns:
            if "temp_max" in df.columns and "temp_min" in df.columns:
                df["temp_avg"] = (df["temp_max"] + df["temp_min"]) / 2
                logger.info("Synthesised 'temp_avg' from temp_max and temp_min.")
            else:
                raise ValueError(
                    "Dataset must contain at least one temperature column "
                    "(temp_avg, meantemp, temperature, tmax+tmin, etc.)."
                )
        for col in REQUIRED_COLUMNS:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' is missing from the dataset.")
        return df
