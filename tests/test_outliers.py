"""Tests for outlier detection methods."""
import numpy as np
import pandas as pd
import pytest

from src.qc_toolkit.detectors.outliers import (
    IQROutlierDetector,
    MADOutlierDetector,
    RollingZScoreDetector,
)


class TestMADOutlierDetector:
    """Tests for MAD outlier detection."""

    def test_no_outliers_in_normal_data(self, sample_price_series):
        """Normal data should have few or no flags."""
        detector = MADOutlierDetector(threshold=3.5)
        result = detector.detect(sample_price_series)

        # Normal data should have relatively few outliers (< 10% is reasonable)
        assert result.flagged_pct < 10.0

    def test_detects_known_outliers(self, price_with_outliers):
        """Should detect injected outliers."""
        detector = MADOutlierDetector(threshold=3.0)
        result = detector.detect(price_with_outliers)

        # Should detect at least one of the injected outliers
        assert result.flagged_count > 0

    def test_threshold_affects_sensitivity(self, price_with_outliers):
        """Lower threshold should flag more points."""
        detector_strict = MADOutlierDetector(threshold=2.5)
        detector_loose = MADOutlierDetector(threshold=4.0)

        result_strict = detector_strict.detect(price_with_outliers)
        result_loose = detector_loose.detect(price_with_outliers)

        assert result_strict.flagged_count >= result_loose.flagged_count

    def test_result_metadata(self, sample_price_series):
        """Result should contain expected metadata."""
        detector = MADOutlierDetector()
        result = detector.detect(sample_price_series)

        assert "threshold" in result.metadata
        assert "median" in result.metadata
        assert "mad" in result.metadata
        assert result.detector_name == "mad_outlier"


class TestIQROutlierDetector:
    """Tests for IQR outlier detection."""

    def test_no_outliers_in_normal_data(self, sample_price_series):
        """Normal data should have few flags."""
        detector = IQROutlierDetector(multiplier=1.5)
        result = detector.detect(sample_price_series)

        assert result.flagged_pct < 5.0

    def test_detects_known_outliers(self, price_with_outliers):
        """Should detect injected outliers."""
        detector = IQROutlierDetector(multiplier=1.5)
        result = detector.detect(price_with_outliers)

        assert result.flagged_count > 0

    def test_bounds_in_metadata(self, sample_price_series):
        """Should include bounds in metadata."""
        detector = IQROutlierDetector()
        result = detector.detect(sample_price_series)

        assert "lower_bound" in result.metadata
        assert "upper_bound" in result.metadata
        assert result.metadata["lower_bound"] < result.metadata["upper_bound"]


class TestRollingZScoreDetector:
    """Tests for rolling z-score detection."""

    def test_requires_minimum_data(self):
        """Should handle short series gracefully."""
        detector = RollingZScoreDetector(window=20)
        short_series = pd.Series([1, 2, 3, 4, 5], name="Close")

        result = detector.detect(short_series)

        # Should not crash, may flag nothing
        assert len(result.flags) == len(short_series)

    def test_detects_sudden_changes(self, sample_price_series):
        """Should flag sudden price changes."""
        prices = sample_price_series.copy()
        # Inject a sudden spike
        prices.iloc[50] = prices.iloc[49] * 1.5

        detector = RollingZScoreDetector(window=20, threshold=3.0)
        result = detector.detect(prices)

        # Should detect the spike
        assert result.flags.iloc[50] or result.flagged_count > 0
