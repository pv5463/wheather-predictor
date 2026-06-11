"""
clustering.py
=============
K-Means weather pattern clustering and climate change trend analysis.

Classes:
    WeatherClusterer: Identifies weather regimes using K-Means.
    ClimateChangeAnalyzer: Long-term warming/cooling trend analysis.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

CLUSTER_LABELS = {
    0: "Cold & Dry",
    1: "Mild",
    2: "Hot & Humid",
    3: "Cool & Windy",
    4: "Extreme Heat",
}


class WeatherClusterer:
    """
    Clusters daily weather observations into weather regimes using K-Means.

    Attributes:
        k (int): Number of clusters (auto-selected or user-specified).
        cluster_labels (dict): ``{cluster_id: descriptive_label}``
        features_used (list[str]): Columns used for clustering.
    """

    DEFAULT_FEATURES = [
        "temp_avg", "humidity", "wind_speed", "pressure", "rainfall"
    ]

    def __init__(self, k: Optional[int] = None, random_state: int = 42) -> None:
        self.k = k
        self.random_state = random_state
        self.cluster_labels: Dict[int, str] = {}
        self.features_used: List[str] = []
        self._kmeans: Optional[KMeans] = None
        self._scaler = StandardScaler()
        self._df_clustered: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, k: Optional[int] = None) -> pd.DataFrame:
        """
        Fit K-Means and assign cluster labels to each row.

        Args:
            df: Cleaned or feature-engineered DataFrame.
            k: Number of clusters (overrides constructor if provided).

        Returns:
            DataFrame with ``cluster`` and ``cluster_name`` columns added.
        """
        self.features_used = [c for c in self.DEFAULT_FEATURES if c in df.columns]
        if len(self.features_used) < 2:
            logger.warning("Not enough features for clustering. Need ≥2 of: %s", self.DEFAULT_FEATURES)
            return df

        X = df[self.features_used].dropna()

        if k is not None:
            self.k = k
        if self.k is None:
            self.k = self._auto_select_k(X)

        X_scaled = self._scaler.fit_transform(X)
        self._kmeans = KMeans(
            n_clusters=self.k, random_state=self.random_state, n_init=10
        )
        labels = self._kmeans.fit_predict(X_scaled)

        df = df.copy()
        df.loc[X.index, "cluster"] = labels.astype(int)
        df["cluster"] = df["cluster"].fillna(-1).astype(int)

        # Auto-label clusters based on mean temperature
        cluster_temps = df.groupby("cluster")["temp_avg"].mean().sort_values()
        for rank, (cid, _) in enumerate(cluster_temps.items()):
            self.cluster_labels[int(cid)] = list(CLUSTER_LABELS.values())[
                min(rank, len(CLUSTER_LABELS) - 1)
            ]

        df["cluster_name"] = df["cluster"].map(self.cluster_labels).fillna("Unknown")
        self._df_clustered = df
        logger.info("Clustering complete. k=%d clusters found.", self.k)
        return df

    def get_cluster_summary(self) -> pd.DataFrame:
        """Return per-cluster mean statistics."""
        if self._df_clustered is None:
            raise RuntimeError("Call fit() first.")
        summary = self._df_clustered.groupby("cluster_name")[self.features_used].mean().round(2)
        summary["count"] = self._df_clustered.groupby("cluster_name").size()
        return summary.reset_index()

    def elbow_inertias(self, df: pd.DataFrame, max_k: int = 10) -> Dict[int, float]:
        """
        Compute inertia for k=2..max_k for the elbow method.

        Returns:
            ``{k: inertia}`` dictionary.
        """
        features = [c for c in self.DEFAULT_FEATURES if c in df.columns]
        X = df[features].dropna()
        X_scaled = self._scaler.fit_transform(X)
        inertias = {}
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            km.fit(X_scaled)
            inertias[k] = float(km.inertia_)
        return inertias

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plotly_clusters_2d(self) -> go.Figure:
        """PCA-reduced 2D scatter plot of clusters."""
        if self._df_clustered is None:
            raise RuntimeError("Call fit() first.")

        df = self._df_clustered.copy()
        X = df[self.features_used].dropna()
        X_scaled = self._scaler.transform(X)

        pca = PCA(n_components=2, random_state=self.random_state)
        components = pca.fit_transform(X_scaled)

        plot_df = pd.DataFrame({
            "PC1": components[:, 0],
            "PC2": components[:, 1],
            "cluster": df.loc[X.index, "cluster_name"],
        })

        fig = px.scatter(
            plot_df, x="PC1", y="PC2", color="cluster",
            title="🌤️ Weather Pattern Clusters (PCA)",
            template="plotly_dark",
            labels={"cluster": "Weather Pattern"},
        )
        fig.update_traces(marker=dict(size=5, opacity=0.6))
        return fig

    def plotly_elbow_chart(self, inertias: Dict[int, float]) -> go.Figure:
        """Interactive elbow method chart."""
        ks = list(inertias.keys())
        vals = list(inertias.values())

        fig = go.Figure(go.Scatter(
            x=ks, y=vals, mode="lines+markers",
            marker=dict(color="#F59E0B", size=8),
            line=dict(color="#F59E0B"),
        ))
        fig.update_layout(
            title="📐 K-Means Elbow Chart",
            xaxis_title="Number of Clusters (k)",
            yaxis_title="Inertia",
            template="plotly_dark",
        )
        return fig

    def plotly_cluster_distribution(self) -> go.Figure:
        """Pie chart of cluster sizes."""
        if self._df_clustered is None:
            raise RuntimeError("Call fit() first.")
        counts = self._df_clustered["cluster_name"].value_counts().reset_index()
        counts.columns = ["Cluster", "Count"]
        fig = px.pie(
            counts, names="Cluster", values="Count",
            title="🍰 Weather Pattern Distribution",
            template="plotly_dark",
            hole=0.4,
        )
        return fig

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _auto_select_k(self, X_scaled_ready: pd.DataFrame, max_k: int = 6) -> int:
        """Select k using the knee of the inertia curve."""
        X = self._scaler.fit_transform(X_scaled_ready)
        inertias = []
        ks = range(2, max_k + 1)
        for k in ks:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=5)
            km.fit(X)
            inertias.append(km.inertia_)

        # Simple second-derivative knee detection
        deltas = np.diff(inertias)
        second_deltas = np.diff(deltas)
        knee = int(np.argmax(second_deltas)) + 3  # +2 offset + 1 for 0-index
        return min(max(knee, 2), max_k)


class ClimateChangeAnalyzer:
    """
    Analyses long-term warming and cooling trends in historical temperature data.

    Methods:
        compute_trend: Linear regression over yearly means.
        plotly_climate_trend: Interactive chart with trend line.
    """

    def __init__(self, target_col: str = "temp_avg") -> None:
        self.target_col = target_col

    def compute_trend(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute linear trend over yearly average temperatures.

        Returns:
            Dict with slope (°C/year), intercept, R², and classification.
        """
        if "date" not in df.columns or self.target_col not in df.columns:
            return {}

        df = df.copy()
        df["year"] = df["date"].dt.year
        yearly = df.groupby("year")[self.target_col].mean().dropna()

        if len(yearly) < 3:
            return {"error": "Not enough years for trend analysis."}

        x = yearly.index.values.astype(float)
        y = yearly.values

        # Normalise x for numerical stability
        x_norm = x - x.mean()
        coeffs = np.polyfit(x_norm, y, 1)
        slope = float(coeffs[0])

        # R² calculation
        y_pred = np.polyval(coeffs, x_norm)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

        direction = (
            "Warming 🌡️🔺" if slope > 0.01
            else "Cooling ❄️🔻" if slope < -0.01
            else "Stable ↔️"
        )

        return {
            "slope_per_year": round(slope, 4),
            "total_change_c": round(slope * (x[-1] - x[0]), 3),
            "r_squared": round(r2, 4),
            "direction": direction,
            "years_analysed": int(len(yearly)),
            "year_start": int(x[0]),
            "year_end": int(x[-1]),
            "yearly_avg": {int(k): round(float(v), 2) for k, v in yearly.items()},
        }

    def plotly_climate_trend(self, df: pd.DataFrame) -> go.Figure:
        """Line chart of yearly averages with linear regression overlay."""
        df = df.copy()
        df["year"] = df["date"].dt.year
        yearly = df.groupby("year")[self.target_col].mean().reset_index()
        yearly.columns = ["Year", "Avg_Temp"]

        trend_info = self.compute_trend(df)
        slope = trend_info.get("slope_per_year", 0)
        direction = trend_info.get("direction", "")

        x_vals = yearly["Year"].values
        y_trend = slope * (x_vals - x_vals.mean()) + yearly["Avg_Temp"].mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=yearly["Year"], y=yearly["Avg_Temp"],
            mode="lines+markers", name="Yearly Avg Temp",
            line=dict(color="#3B82F6", width=2),
            marker=dict(size=7),
        ))
        fig.add_trace(go.Scatter(
            x=yearly["Year"], y=y_trend,
            mode="lines", name=f"Trend ({slope:+.3f}°C/yr)",
            line=dict(color="#EF4444", width=2, dash="dash"),
        ))
        fig.update_layout(
            title=f"🌍 Climate Change Analysis | {direction}",
            xaxis_title="Year",
            yaxis_title="Average Temperature (°C)",
            template="plotly_dark",
            hovermode="x unified",
        )
        return fig
