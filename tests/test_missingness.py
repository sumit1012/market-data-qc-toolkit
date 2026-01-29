"""Tests for missingness profiling."""
import numpy as np
import pandas as pd
import pytest

from src.qc_toolkit.detectors.missingness import MissingnessDetector, analyze_missingness


class TestMissingnessDetector:
    """Tests for missingness detection."""

    def test_no_missing_data(self, sample_price_series):
        """Complete data should show 0% missing."""
        detector = MissingnessDetector(expected_freq="B")
        result = detector.detect(sample_price_series)

        profile = result.metadata["profile"]
        assert profile.missing_pct < 1.0  # Allow tiny tolerance

    def test_detects_missing_days(self, price_with_gaps):
        """Should detect missing business days."""
        detector = MissingnessDetector(expected_freq="B")

        # Drop NaN rows to simulate missing data
        clean_series = price_with_gaps.dropna()
        result = detector.detect(clean_series)

        profile = result.metadata["profile"]
        assert profile.total_missing > 0

    def test_streak_detection(self):
        """Should identify missing streaks."""
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        prices = pd.Series(range(20), index=dates, name="Close")

        # Remove consecutive dates to create a streak
        prices = prices.drop(dates[5:10])  # 5-day gap

        detector = MissingnessDetector(expected_freq="B")
        result = detector.detect(prices)

        profile = result.metadata["profile"]
        assert profile.longest_streak >= 5
