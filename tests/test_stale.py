"""Tests for stale price detection."""
import numpy as np
import pandas as pd
import pytest

from src.qc_toolkit.detectors.stale import StalePriceDetector


class TestStalePriceDetector:
    """Tests for stale price detection."""

    def test_no_stale_in_normal_data(self, sample_price_series):
        """Normal varying prices should not be flagged."""
        detector = StalePriceDetector(min_consecutive=3)
        result = detector.detect(sample_price_series)

        # Random walk should have no stale prices
        assert result.flagged_count == 0

    def test_detects_stale_periods(self, price_with_stale):
        """Should detect consecutive unchanged prices."""
        detector = StalePriceDetector(min_consecutive=3)
        result = detector.detect(price_with_stale)

        # Should flag the stale periods
        assert result.flagged_count > 0
        assert result.metadata["total_stale_days"] > 0

    def test_respects_min_consecutive(self, sample_price_series):
        """Should only flag if minimum consecutive days met."""
        prices = sample_price_series.copy()
        # Add 2 consecutive unchanged (below threshold of 3)
        prices.iloc[20:22] = prices.iloc[19]

        detector = StalePriceDetector(min_consecutive=3)
        result = detector.detect(prices)

        # 2 consecutive should not be flagged with min_consecutive=3
        assert not (result.flags.iloc[20] and result.flags.iloc[21])

    def test_tolerance_parameter(self):
        """Small changes within tolerance should be flagged as stale."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        # Values differ by tiny amount
        prices = pd.Series(
            [100.0, 100.0, 100.0, 100.0, 100.0, 100.1, 100.1, 100.1, 100.1, 100.1],
            index=dates,
            name="Close",
        )

        # With default tolerance, these should be flagged
        detector = StalePriceDetector(tolerance=1e-8, min_consecutive=3)
        result = detector.detect(prices)

        assert result.flagged_count > 0
