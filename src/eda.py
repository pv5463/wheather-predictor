"""
eda.py
======
Exploratory Data Analysis module for weather datasets.

Classes:
    EDAAnalyzer: Generates statistical summaries and publication-quality plots.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/script use
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------
sns.set_theme(style="darkgrid", palette="husl")
FIGURE_DIR = Path("reports/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


class EDAAnalyzer:
    """
    Performs exploratory data analysis on cleaned weather DataFrames.

    All static matplotlib/seaborn figures are saved to ``reports/figures/``.
    Interactive Plotly figures are returned as ``plotly.graph_objects.Figure``
    objects for embedding in Streamlit or notebooks.

    Args:
        df: Cleaned and preprocessed weather DataFrame.
        figure_dir: Directory to save static figures.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        figure_dir: str = "reports/figures",
    ) -> None:
        self.df = df.copy()
        self.figure_dir = Path(figure_dir)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Statistical Summaries
    # ------------------------------------------------------------------

    def compute_statistics(self) -> Dict[str, Any]:
        """
        Compute descriptive weather statistics.

        Returns:
            Dictionary with mean/median/std/range and extreme days.
        """
        df = self.df
        stats: Dict[str, Any] = {}

        if "temp_avg" in df.columns:
            stats["temp_mean"]   = round(df["temp_avg"].mean(), 2)
            stats["temp_median"] = round(df["temp_avg"].median(), 2)
            stats["temp_std"]    = round(df["temp_avg"].std(), 2)
            stats["temp_min"]    = round(df["temp_avg"].min(), 2)
            stats["temp_max"]    = round(df["temp_avg"].max(), 2)
            stats["temp_range"]  = round(stats["temp_max"] - stats["temp_min"], 2)

            hottest_idx = df["temp_avg"].idxmax()
            coldest_idx = df["temp_avg"].idxmin()
            stats["hottest_day"]  = {
                "date": str(df.loc[hottest_idx, "date"].date()),
                "temp": stats["temp_max"],
            }
            stats["coldest_day"]  = {
                "date": str(df.loc[coldest_idx, "date"].date()),
                "temp": stats["temp_min"],
            }

        if "humidity" in df.columns:
            stats["humidity_mean"] = round(df["humidity"].mean(), 2)

        if "wind_speed" in df.columns:
            stats["wind_speed_mean"] = round(df["wind_speed"].mean(), 2)

        if "rainfall" in df.columns:
            stats["total_rainfall"] = round(df["rainfall"].sum(), 2)
            stats["avg_daily_rainfall"] = round(df["rainfall"].mean(), 2)

        # Monthly averages
        if "date" in df.columns:
            monthly = df.copy()
            monthly["month"] = monthly["date"].dt.to_period("M")
            monthly_avg = monthly.groupby("month")["temp_avg"].mean().round(2)
            stats["monthly_avg_temp"] = {
                str(k): float(v) for k, v in monthly_avg.items()
            }

        # Seasonal averages
        if "season" in df.columns and "temp_avg" in df.columns:
            seasonal = df.groupby("season")["temp_avg"].mean().round(2)
            stats["seasonal_avg_temp"] = {
                str(k): float(v) for k, v in seasonal.items()
            }

        return stats

    def compute_correlation_matrix(self) -> pd.DataFrame:
        """Return correlation matrix for all numeric columns."""
        numeric_df = self.df.select_dtypes(include=np.number)
        return numeric_df.corr()

    # ------------------------------------------------------------------
    # Static Matplotlib / Seaborn Plots
    # ------------------------------------------------------------------

    def plot_temperature_trend(self, save: bool = True) -> str:
        """Plot temperature over time with rolling average overlay."""
        fig, ax = plt.subplots(figsize=(14, 5))
        df = self.df.copy()

        ax.plot(df["date"], df["temp_avg"], alpha=0.4, color="#3B82F6", linewidth=0.8, label="Daily Avg")
        if "rolling_mean_30d" in df.columns:
            ax.plot(df["date"], df["rolling_mean_30d"], color="#EF4444", linewidth=2, label="30-day MA")
        elif len(df) >= 30:
            ma30 = df["temp_avg"].rolling(30).mean()
            ax.plot(df["date"], ma30, color="#EF4444", linewidth=2, label="30-day MA")

        ax.set_title("Temperature Trend Over Time", fontsize=16, fontweight="bold", pad=16)
        ax.set_xlabel("Date")
        ax.set_ylabel("Temperature (°C)")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.autofmt_xdate()
        plt.tight_layout()

        path = str(self.figure_dir / "temperature_trend.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_monthly_average(self, save: bool = True) -> str:
        """Bar chart of average temperature by month."""
        df = self.df.copy()
        df["month"] = df["date"].dt.month
        monthly = df.groupby("month")["temp_avg"].mean().reset_index()
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly["month_name"] = monthly["month"].apply(lambda m: month_labels[m - 1])

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(
            monthly["month_name"], monthly["temp_avg"],
            color=sns.color_palette("coolwarm", len(monthly)),
        )
        ax.set_title("Monthly Average Temperature", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Month")
        ax.set_ylabel("Avg Temperature (°C)")
        ax.bar_label(bars, fmt="%.1f°", padding=3, fontsize=9)
        plt.tight_layout()

        path = str(self.figure_dir / "monthly_avg_temp.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_yearly_change(self, save: bool = True) -> str:
        """Line chart showing yearly average temperature change."""
        df = self.df.copy()
        df["year"] = df["date"].dt.year
        yearly = df.groupby("year")["temp_avg"].mean().reset_index()

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(yearly["year"], yearly["temp_avg"], marker="o", linewidth=2, color="#8B5CF6")
        ax.fill_between(yearly["year"], yearly["temp_avg"], alpha=0.15, color="#8B5CF6")
        ax.set_title("Yearly Average Temperature", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Year")
        ax.set_ylabel("Avg Temperature (°C)")
        plt.tight_layout()

        path = str(self.figure_dir / "yearly_avg_temp.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_rainfall_distribution(self, save: bool = True) -> str:
        """Histogram + KDE of daily rainfall."""
        if "rainfall" not in self.df.columns:
            return ""
        fig, ax = plt.subplots(figsize=(9, 5))
        rain = self.df["rainfall"][self.df["rainfall"] > 0]
        sns.histplot(rain, bins=40, kde=True, color="#06B6D4", ax=ax)
        ax.set_title("Rainfall Distribution (Rainy Days Only)", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Rainfall (mm)")
        ax.set_ylabel("Frequency")
        plt.tight_layout()

        path = str(self.figure_dir / "rainfall_distribution.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_humidity_distribution(self, save: bool = True) -> str:
        """Histogram + KDE of humidity."""
        if "humidity" not in self.df.columns:
            return ""
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(self.df["humidity"].dropna(), bins=40, kde=True, color="#10B981", ax=ax)
        ax.set_title("Humidity Distribution", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Humidity (%)")
        ax.set_ylabel("Frequency")
        plt.tight_layout()

        path = str(self.figure_dir / "humidity_distribution.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_correlation_heatmap(self, save: bool = True) -> str:
        """Seaborn heatmap of feature correlations."""
        corr = self.compute_correlation_matrix()
        fig, ax = plt.subplots(figsize=(12, 9))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, square=True,
            linewidths=0.5, ax=ax, annot_kws={"size": 8},
        )
        ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold", pad=14)
        plt.tight_layout()

        path = str(self.figure_dir / "correlation_heatmap.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_temp_vs_humidity(self, save: bool = True) -> str:
        """Scatter plot of temperature vs humidity."""
        if "humidity" not in self.df.columns:
            return ""
        fig, ax = plt.subplots(figsize=(9, 5))
        sc = ax.scatter(
            self.df["humidity"], self.df["temp_avg"],
            alpha=0.35, s=10, c=self.df["temp_avg"], cmap="plasma",
        )
        plt.colorbar(sc, ax=ax, label="Temp (°C)")
        ax.set_title("Temperature vs Humidity", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Humidity (%)")
        ax.set_ylabel("Temperature (°C)")
        plt.tight_layout()

        path = str(self.figure_dir / "temp_vs_humidity.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_temp_vs_wind(self, save: bool = True) -> str:
        """Scatter plot of temperature vs wind speed."""
        if "wind_speed" not in self.df.columns:
            return ""
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(
            self.df["wind_speed"], self.df["temp_avg"],
            alpha=0.35, s=10, color="#F59E0B",
        )
        ax.set_title("Temperature vs Wind Speed", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Wind Speed (km/h)")
        ax.set_ylabel("Temperature (°C)")
        plt.tight_layout()

        path = str(self.figure_dir / "temp_vs_wind.png")
        if save:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def generate_all_static_plots(self) -> List[str]:
        """Generate and save all static plots. Returns list of saved file paths."""
        paths = [
            self.plot_temperature_trend(),
            self.plot_monthly_average(),
            self.plot_yearly_change(),
            self.plot_rainfall_distribution(),
            self.plot_humidity_distribution(),
            self.plot_correlation_heatmap(),
            self.plot_temp_vs_humidity(),
            self.plot_temp_vs_wind(),
        ]
        return [p for p in paths if p]

    # ------------------------------------------------------------------
    # Interactive Plotly Figures
    # ------------------------------------------------------------------

    def plotly_temperature_trend(self) -> go.Figure:
        """Interactive Plotly line chart of temperature trend."""
        df = self.df.copy()
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=df["date"], y=df["temp_avg"],
            mode="lines", name="Daily Avg Temp",
            line=dict(color="#3B82F6", width=1),
            opacity=0.6,
        ))

        if len(df) >= 30:
            ma30 = df["temp_avg"].rolling(30, min_periods=1).mean()
            fig.add_trace(go.Scatter(
                x=df["date"], y=ma30,
                mode="lines", name="30-day MA",
                line=dict(color="#EF4444", width=2.5),
            ))

        fig.update_layout(
            title="🌡️ Temperature Trend Over Time",
            xaxis_title="Date", yaxis_title="Temperature (°C)",
            hovermode="x unified", template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        return fig

    def plotly_monthly_boxplot(self) -> go.Figure:
        """Box plot of temperature distribution by month."""
        df = self.df.copy()
        df["month_name"] = df["date"].dt.strftime("%b")
        df["month_num"] = df["date"].dt.month
        df = df.sort_values("month_num")
        month_order = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig = px.box(
            df, x="month_name", y="temp_avg",
            category_orders={"month_name": month_order},
            color="month_name",
            title="📅 Monthly Temperature Distribution",
            labels={"temp_avg": "Temperature (°C)", "month_name": "Month"},
            template="plotly_dark",
        )
        fig.update_layout(showlegend=False)
        return fig

    def plotly_correlation_heatmap(self) -> go.Figure:
        """Interactive correlation heatmap."""
        corr = self.compute_correlation_matrix()
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="🔗 Feature Correlation Matrix",
            template="plotly_dark",
        )
        return fig

    def plotly_seasonal_radar(self) -> Optional[go.Figure]:
        """Radar chart of seasonal averages for temperature, humidity, wind."""
        if "season" not in self.df.columns:
            return None
        seasons = ["Spring", "Summer", "Autumn", "Winter"]
        metrics = [c for c in ["temp_avg", "humidity", "wind_speed"] if c in self.df.columns]
        if len(metrics) < 2:
            return None

        seasonal = self.df.groupby("season")[metrics].mean()
        seasonal = seasonal.reindex([s for s in seasons if s in seasonal.index])

        fig = go.Figure()
        for col in metrics:
            if col in seasonal.columns:
                vals = seasonal[col].tolist()
                vals += [vals[0]]  # close polygon
                fig.add_trace(go.Scatterpolar(
                    r=vals,
                    theta=[s for s in seasonal.index] + [seasonal.index[0]],
                    mode="lines+markers",
                    name=col.replace("_", " ").title(),
                ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            title="🌀 Seasonal Weather Patterns",
            template="plotly_dark",
        )
        return fig
