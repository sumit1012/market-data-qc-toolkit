"""End-to-end smoke tests."""
from pathlib import Path

import pytest

from src.qc_toolkit.config import QCConfig
from src.qc_toolkit.data.adapters import get_adapter
from src.qc_toolkit.detectors import (
    MADOutlierDetector,
    MissingnessDetector,
    StalePriceDetector,
    VarianceBreakDetector,
)
from src.qc_toolkit.imputation import ImpactEvaluator, get_imputer
from src.qc_toolkit.reporting import QCReport, ReportExporter


class TestEndToEnd:
    """End-to-end pipeline tests."""

    @pytest.fixture
    def config(self):
        """Test configuration."""
        return QCConfig(
            tickers=["SPY"],
            start_date="2024-01-01",
            end_date="2024-03-01",  # Short period for speed
            cache_enabled=False,
        )

    @pytest.mark.slow
    def test_full_pipeline_single_ticker(self, config, tmp_path):
        """Run full pipeline for single ticker."""
        # Fetch data
        adapter = get_adapter(config.data_source)
        data = adapter.fetch_multiple(
            config.tickers,
            config.start_date,
            config.end_date,
            show_progress=False,
        )

        assert len(data) == 1
        assert "SPY" in data

        df = data["SPY"]
        close = df["Close"]

        # Run detectors
        mad = MADOutlierDetector()
        stale = StalePriceDetector()
        variance = VarianceBreakDetector()
        missingness = MissingnessDetector()

        mad_result = mad.detect(close)
        stale_result = stale.detect(close)
        variance_result = variance.detect(close)
        miss_result = missingness.detect(close)

        # Run imputation
        imputer = get_imputer("linear")
        imp_result = imputer.impute(close)

        # Evaluate impact
        evaluator = ImpactEvaluator()
        impact = evaluator.evaluate(close, imp_result.imputed)

        # Create report
        report = QCReport(
            ticker="SPY",
            start_date=df.index[0].to_pydatetime(),
            end_date=df.index[-1].to_pydatetime(),
            data_points=len(df),
            outlier_results={"mad": mad_result},
            stale_result=stale_result,
            variance_result=variance_result,
            missingness_result=miss_result,
            imputation_method="linear",
            imputation_metrics=impact,
            price_data=close,
            imputed_data=imp_result.imputed,
        )

        # Export
        exporter = ReportExporter(output_dir=str(tmp_path))
        paths = exporter.export(report)

        assert (tmp_path / "SPY_qc_report.csv").exists()
        assert (tmp_path / "SPY_qc_report.json").exists()

        # Verify summary
        summary = report.summary()
        assert summary["ticker"] == "SPY"
        assert "detections" in summary

    def test_config_loading(self, tmp_path):
        """Test config file loading."""
        config_content = """
tickers:
  - AAPL
  - MSFT
start_date: "2024-01-01"
end_date: "2024-06-01"
outlier_mad_threshold: 4.0
"""
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(config_content)

        config = QCConfig.from_yaml(config_path)

        assert config.tickers == ["AAPL", "MSFT"]
        assert config.outlier_mad_threshold == 4.0
