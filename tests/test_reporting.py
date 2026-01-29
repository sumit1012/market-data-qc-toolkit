"""Tests for reporting module."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.qc_toolkit.detectors import MADOutlierDetector
from src.qc_toolkit.reporting import QCReport, ReportExporter


class TestQCReport:
    """Tests for QCReport class."""

    def test_summary_generation(self, sample_price_series):
        """Should generate valid summary."""
        detector = MADOutlierDetector()
        result = detector.detect(sample_price_series)

        report = QCReport(
            ticker="TEST",
            start_date=sample_price_series.index[0].to_pydatetime(),
            end_date=sample_price_series.index[-1].to_pydatetime(),
            data_points=len(sample_price_series),
            outlier_results={"mad": result},
            price_data=sample_price_series,
        )

        summary = report.summary()

        assert summary["ticker"] == "TEST"
        assert "detections" in summary
        assert "mad" in summary["detections"]

    def test_to_dataframe(self, sample_price_series):
        """Should convert to DataFrame."""
        detector = MADOutlierDetector()
        result = detector.detect(sample_price_series)

        report = QCReport(
            ticker="TEST",
            start_date=sample_price_series.index[0].to_pydatetime(),
            end_date=sample_price_series.index[-1].to_pydatetime(),
            data_points=len(sample_price_series),
            outlier_results={"mad": result},
            price_data=sample_price_series,
        )

        df = report.to_dataframe()

        assert "Close" in df.columns
        assert "flag_mad" in df.columns
        assert "flag_any" in df.columns


class TestReportExporter:
    """Tests for ReportExporter class."""

    def test_export_csv(self, sample_price_series, tmp_path):
        """Should export to CSV."""
        detector = MADOutlierDetector()
        result = detector.detect(sample_price_series)

        report = QCReport(
            ticker="TEST",
            start_date=sample_price_series.index[0].to_pydatetime(),
            end_date=sample_price_series.index[-1].to_pydatetime(),
            data_points=len(sample_price_series),
            outlier_results={"mad": result},
            price_data=sample_price_series,
        )

        exporter = ReportExporter(output_dir=str(tmp_path))
        path = exporter.export_csv(report)

        assert path.exists()
        assert path.suffix == ".csv"

    def test_export_json(self, sample_price_series, tmp_path):
        """Should export to JSON."""
        detector = MADOutlierDetector()
        result = detector.detect(sample_price_series)

        report = QCReport(
            ticker="TEST",
            start_date=sample_price_series.index[0].to_pydatetime(),
            end_date=sample_price_series.index[-1].to_pydatetime(),
            data_points=len(sample_price_series),
            outlier_results={"mad": result},
            price_data=sample_price_series,
        )

        exporter = ReportExporter(output_dir=str(tmp_path))
        path = exporter.export_json(report)

        assert path.exists()

        # Verify JSON is valid
        with open(path) as f:
            data = json.load(f)
        assert data["ticker"] == "TEST"
