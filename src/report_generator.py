"""
report_generator.py
===================
Generates professional PDF reports from analysis results.

Classes:
    ReportGenerator: Produces PDF documents containing statistics,
                     visualizations, and forecast summaries using fpdf2.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from fpdf import FPDF, XPos, YPos
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False
    logger.warning("fpdf2 not installed. PDF report generation unavailable.")


class ReportGenerator:
    """
    Generates PDF reports combining weather analysis, model evaluation,
    and forecast results.

    Args:
        output_dir: Directory to save generated PDF reports.
    """

    PAGE_WIDTH = 210   # A4 mm
    PAGE_HEIGHT = 297

    def __init__(self, output_dir: str = "reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        stats: Dict[str, Any],
        eval_df: Optional[pd.DataFrame] = None,
        forecast_df: Optional[pd.DataFrame] = None,
        figure_paths: Optional[List[str]] = None,
        best_model: Optional[str] = None,
        dataset_name: str = "Weather Dataset",
    ) -> str:
        """
        Generate and save a complete PDF report.

        Args:
            stats: Output of ``EDAAnalyzer.compute_statistics()``.
            eval_df: Model comparison DataFrame from ``ModelEvaluator.get_comparison_df()``.
            forecast_df: Forecast DataFrame from ``Forecaster.forecast()``.
            figure_paths: List of .png file paths to embed.
            best_model: Name of the best-performing model.
            dataset_name: Display name for the dataset.

        Returns:
            Path of the saved PDF file.
        """
        if not FPDF_AVAILABLE:
            logger.error("fpdf2 is not installed. Cannot generate PDF.")
            return ""

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_margins(15, 15, 15)

        self._add_cover_page(pdf, dataset_name)
        self._add_statistics_section(pdf, stats)

        if eval_df is not None and not eval_df.empty:
            self._add_evaluation_section(pdf, eval_df, best_model)

        if forecast_df is not None and not forecast_df.empty:
            self._add_forecast_section(pdf, forecast_df)

        if figure_paths:
            self._add_visualizations_section(pdf, figure_paths)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"weather_analysis_report_{timestamp}.pdf"
        path = str(self.output_dir / filename)
        pdf.output(path)
        logger.info("PDF report saved → %s", path)
        return path

    # ------------------------------------------------------------------
    # Private section builders
    # ------------------------------------------------------------------

    def _add_cover_page(self, pdf: "FPDF", dataset_name: str) -> None:
        pdf.add_page()
        pdf.set_fill_color(15, 23, 42)   # dark navy
        pdf.rect(0, 0, 210, 297, "F")

        # Title
        pdf.set_font("Helvetica", "B", 28)
        pdf.set_text_color(248, 250, 252)
        pdf.set_xy(15, 80)
        pdf.cell(180, 14, "Weather Data Analysis", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.cell(180, 14, "& Temperature Prediction", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Subtitle
        pdf.set_font("Helvetica", "", 14)
        pdf.set_text_color(148, 163, 184)
        pdf.set_xy(15, 120)
        pdf.cell(180, 8, f"Dataset: {dataset_name}", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Date
        pdf.set_font("Helvetica", "", 11)
        pdf.set_xy(15, 135)
        pdf.cell(180, 8, f"Generated: {datetime.now().strftime('%B %d, %Y %H:%M')}", align="C")

    def _add_statistics_section(self, pdf: "FPDF", stats: Dict[str, Any]) -> None:
        pdf.add_page()
        self._section_header(pdf, "1. Weather Statistics")

        rows = [
            ("Mean Temperature",    f"{stats.get('temp_mean', 'N/A')} °C"),
            ("Median Temperature",  f"{stats.get('temp_median', 'N/A')} °C"),
            ("Std Deviation",       f"{stats.get('temp_std', 'N/A')} °C"),
            ("Min Temperature",     f"{stats.get('temp_min', 'N/A')} °C"),
            ("Max Temperature",     f"{stats.get('temp_max', 'N/A')} °C"),
            ("Temperature Range",   f"{stats.get('temp_range', 'N/A')} °C"),
            ("Mean Humidity",       f"{stats.get('humidity_mean', 'N/A')} %"),
            ("Mean Wind Speed",     f"{stats.get('wind_speed_mean', 'N/A')} km/h"),
            ("Total Rainfall",      f"{stats.get('total_rainfall', 'N/A')} mm"),
        ]

        if "hottest_day" in stats:
            hd = stats["hottest_day"]
            rows.append(("Hottest Day", f"{hd['date']}  ({hd['temp']} °C)"))
        if "coldest_day" in stats:
            cd = stats["coldest_day"]
            rows.append(("Coldest Day", f"{cd['date']}  ({cd['temp']} °C)"))

        self._table(pdf, ["Metric", "Value"], rows)

    def _add_evaluation_section(
        self, pdf: "FPDF", eval_df: pd.DataFrame, best_model: Optional[str]
    ) -> None:
        pdf.add_page()
        self._section_header(pdf, "2. Model Evaluation Results")

        if best_model:
            pdf.set_font("Helvetica", "", 11)
            pdf.set_text_color(34, 197, 94)
            pdf.cell(0, 8, f"✔  Best Model: {best_model}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
            pdf.set_text_color(30, 41, 59)

        headers = list(eval_df.columns)
        rows = [list(map(str, row)) for row in eval_df.values.tolist()]
        self._table(pdf, headers, rows)

    def _add_forecast_section(self, pdf: "FPDF", forecast_df: pd.DataFrame) -> None:
        pdf.add_page()
        self._section_header(pdf, "3. Forecast Results (Sample)")

        sample = forecast_df.head(15).copy()
        if "date" in sample.columns:
            sample["date"] = sample["date"].dt.strftime("%Y-%m-%d")

        headers = list(sample.columns)
        rows = [list(map(lambda x: f"{x:.2f}" if isinstance(x, float) else str(x), row))
                for row in sample.values.tolist()]
        self._table(pdf, headers, rows)

    def _add_visualizations_section(self, pdf: "FPDF", figure_paths: List[str]) -> None:
        pdf.add_page()
        self._section_header(pdf, "4. Visualizations")

        for path in figure_paths:
            if not os.path.exists(path):
                continue
            pdf.add_page()
            title = Path(path).stem.replace("_", " ").title()
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 8, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
            try:
                pdf.image(path, x=15, y=None, w=180)
            except Exception as exc:
                logger.warning("Could not embed image %s: %s", path, exc)

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    def _section_header(self, pdf: "FPDF", title: str) -> None:
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(30, 41, 59)
        pdf.set_fill_color(226, 232, 240)
        pdf.cell(0, 10, title, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

    def _table(
        self, pdf: "FPDF", headers: List[str], rows: List[List[str]]
    ) -> None:
        col_w = min(55, int((self.PAGE_WIDTH - 30) / max(len(headers), 1)))
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(51, 65, 85)
        pdf.set_text_color(248, 250, 252)

        for h in headers:
            pdf.cell(col_w, 7, str(h)[:20], border=1, fill=True, align="C")
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        for i, row in enumerate(rows):
            fill = i % 2 == 0
            pdf.set_fill_color(241, 245, 249) if fill else pdf.set_fill_color(255, 255, 255)
            pdf.set_text_color(30, 41, 59)
            for cell in row:
                pdf.cell(col_w, 6, str(cell)[:20], border=1, fill=fill, align="C")
            pdf.ln()
        pdf.ln(4)
