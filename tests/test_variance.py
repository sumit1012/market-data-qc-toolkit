"""Tests for variance break detection."""
import numpy as np
import pandas as pd
import pytest

from src.qc_toolkit.detectors.variance import CUSUMVarianceDetector, VarianceBreakDetector


class TestVarianceBreakDetector:
    """Tests for variance ratio detection."""

    def test_stable_variance_not_flagged(self, sample_price_series):
        """Stable variance should have few flags."""
        detector = VarianceBreakDetector(window=20, ratio_threshold=2.0)
        result = detector.detect(sample_price_series)

        # Stable series should have few variance breaks
        assert result.flagged_pct < 10.0

    def test_detects_variance_regime_change(self):
        """Should detect transition to high volatility."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=200, freq="B")

        # Low vol regime then high vol regime
        low_vol = np.cumsum(np.random.randn(100) * 0.5)
        high_vol = low_vol[-1] + np.cumsum(np.random.randn(100) * 2.0)  # 4x volatility

        prices = pd.Series(
            np.concatenate([100 + low_vol, 100 + high_vol]),
            index=dates,
            name="Close",
        )

        detector = VarianceBreakDetector(window=20, ratio_threshold=2.0)
        result = detector.detect(prices)

        # Should flag the regime change
        assert result.flagged_count > 0


class TestCUSUMVarianceDetector:
    """Tests for CUSUM variance detection."""

    def test_stable_series(self, sample_price_series):
        """Stable series should have few CUSUM flags."""
        detector = CUSUMVarianceDetector(threshold=5.0)
        result = detector.detect(sample_price_series)

        # Not too many flags for stable data
        assert result.flagged_pct < 20.0
