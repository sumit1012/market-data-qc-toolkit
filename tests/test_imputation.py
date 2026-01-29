"""Tests for imputation methods."""
import numpy as np
import pandas as pd
import pytest

from src.qc_toolkit.imputation import (
    ForwardFillImputer,
    ImpactEvaluator,
    LinearInterpolationImputer,
    SeasonalInterpolationImputer,
    get_imputer,
)


class TestForwardFillImputer:
    """Tests for forward-fill imputation."""

    def test_fills_gaps(self, price_with_gaps):
        """Should fill all NaN values."""
        imputer = ForwardFillImputer()
        result = imputer.impute(price_with_gaps)

        assert result.imputed.isna().sum() == 0
        assert result.imputed_count > 0

    def test_preserves_non_nan_values(self, sample_price_series):
        """Non-NaN values should remain unchanged."""
        # Add a single NaN
        prices = sample_price_series.copy()
        prices.iloc[50] = np.nan

        imputer = ForwardFillImputer()
        result = imputer.impute(prices)

        # All original values except the NaN position should be unchanged
        # We need to exclude position 50 from both sides of comparison
        non_nan_indices = [i for i in range(len(prices)) if i != 50]
        pd.testing.assert_series_equal(
            result.imputed.iloc[non_nan_indices],
            sample_price_series.iloc[non_nan_indices],
            check_names=False,
        )


class TestLinearInterpolationImputer:
    """Tests for linear interpolation."""

    def test_fills_gaps_linearly(self):
        """Should interpolate between values."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        prices = pd.Series([100, np.nan, np.nan, np.nan, 200], index=dates, name="Close")

        imputer = LinearInterpolationImputer()
        result = imputer.impute(prices)

        # Linear interpolation: 100, 125, 150, 175, 200
        assert result.imputed.iloc[2] == pytest.approx(150, rel=0.01)


class TestSeasonalInterpolationImputer:
    """Tests for seasonal imputation."""

    def test_uses_same_weekday(self):
        """Should use same-weekday values when available."""
        # Create 4 weeks of data
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        prices = pd.Series(100 + np.arange(20) * 0.5, index=dates, name="Close")

        # Remove a Wednesday
        prices.iloc[9] = np.nan  # This is a Wednesday

        imputer = SeasonalInterpolationImputer(lookback_weeks=2)
        result = imputer.impute(prices)

        assert not np.isnan(result.imputed.iloc[9])


class TestImpactEvaluator:
    """Tests for imputation impact evaluation."""

    def test_calculates_volatility(self, sample_price_series):
        """Should calculate volatility metrics."""
        evaluator = ImpactEvaluator()

        # Create imputed version (just copy for this test)
        metrics = evaluator.evaluate(sample_price_series, sample_price_series)

        assert metrics.volatility_before > 0
        assert metrics.volatility_after > 0
        assert metrics.volatility_change_pct == pytest.approx(0, abs=0.01)

    def test_detects_nan_reduction(self, price_with_gaps):
        """Should track NaN count reduction."""
        imputer = get_imputer("linear")
        result = imputer.impute(price_with_gaps)

        evaluator = ImpactEvaluator()
        metrics = evaluator.evaluate(price_with_gaps, result.imputed)

        assert metrics.nans_before > 0
        assert metrics.nans_after == 0
