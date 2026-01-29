"""Export QC reports to various formats."""
import json
from pathlib import Path

import pandas as pd

from .qc_report import QCReport


class ReportExporter:
    """Export QC reports to CSV and JSON formats."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_csv(self, report: QCReport) -> Path:
        """
        Export detailed flags to CSV.

        CSV contains date-level data with all detection flags.
        """
        df = report.to_dataframe()
        filename = f"{report.ticker}_qc_report.csv"
        path = self.output_dir / filename
        df.to_csv(path)
        return path

    def export_json(self, report: QCReport) -> Path:
        """
        Export summary report to JSON.

        JSON contains summary statistics and metadata.
        """
        summary = report.summary()

        # Add flagged dates for each detection type
        summary["flagged_dates"] = {}

        for name, result in report.outlier_results.items():
            dates = result.flagged_dates()
            summary["flagged_dates"][name] = [d.strftime("%Y-%m-%d") for d in dates]

        if report.stale_result:
            dates = report.stale_result.flagged_dates()
            summary["flagged_dates"]["stale_price"] = [d.strftime("%Y-%m-%d") for d in dates]

        if report.variance_result:
            dates = report.variance_result.flagged_dates()
            summary["flagged_dates"]["variance_break"] = [d.strftime("%Y-%m-%d") for d in dates]

        filename = f"{report.ticker}_qc_report.json"
        path = self.output_dir / filename

        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        return path

    def export(
        self, report: QCReport, formats: list[str] | None = None
    ) -> dict[str, Path]:
        """
        Export report in specified formats.

        Parameters
        ----------
        report : QCReport
            The report to export
        formats : list[str], optional
            Formats to export ("csv", "json"). Default: both.

        Returns
        -------
        dict[str, Path]
            Mapping of format to output file path
        """
        if formats is None:
            formats = ["csv", "json"]

        paths = {}
        if "csv" in formats:
            paths["csv"] = self.export_csv(report)
        if "json" in formats:
            paths["json"] = self.export_json(report)

        return paths


def export_aggregated_summary(
    reports: list[QCReport],
    output_dir: str = "output",
) -> Path:
    """
    Export aggregated summary across all instruments.

    Creates a single CSV with one row per instrument.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    rows = []
    for report in reports:
        row = {
            "ticker": report.ticker,
            "data_points": report.data_points,
            "start_date": report.start_date.strftime("%Y-%m-%d"),
            "end_date": report.end_date.strftime("%Y-%m-%d"),
        }

        # Add detection counts
        total_outliers = 0
        for name, result in report.outlier_results.items():
            row[f"{name}_flagged"] = result.flagged_count
            row[f"{name}_pct"] = round(result.flagged_pct, 2)
            total_outliers += result.flagged_count

        row["total_outliers"] = total_outliers

        if report.stale_result:
            row["stale_flagged"] = report.stale_result.flagged_count
            row["stale_pct"] = round(report.stale_result.flagged_pct, 2)

        if report.variance_result:
            row["variance_breaks"] = report.variance_result.flagged_count

        if report.missingness_result:
            profile = report.missingness_result.metadata.get("profile")
            if profile:
                row["missing_count"] = profile.total_missing
                row["missing_pct"] = round(profile.missing_pct, 2)

        if report.imputation_metrics:
            row["vol_before"] = round(report.imputation_metrics.volatility_before, 4)
            row["vol_after"] = round(report.imputation_metrics.volatility_after, 4)
            row["vol_change_pct"] = round(
                report.imputation_metrics.volatility_change_pct, 2
            )

        rows.append(row)

    df = pd.DataFrame(rows)
    path = output_path / "aggregated_qc_summary.csv"
    df.to_csv(path, index=False)
    return path
