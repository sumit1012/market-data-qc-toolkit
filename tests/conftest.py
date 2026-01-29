"""Pytest fixtures for QC Toolkit tests."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_price_series():
    """Generate a sample price series for testing."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    prices = pd.Series(
        100 + np.cumsum(np.random.randn(100) * 0.5),
        index=dates,
        name="Close",
    )
    return prices


@pytest.fixture
def price_with_outliers(sample_price_series):
    """Price series with known outliers injected."""
    prices = sample_price_series.copy()
    # Inject outliers at known positions
    prices.iloc[25] = prices.iloc[24] * 1.15  # 15% spike
    prices.iloc[50] = prices.iloc[49] * 0.85  # 15% drop
    prices.iloc[75] = prices.iloc[74] * 1.20  # 20% spike
    return prices


@pytest.fixture
def price_with_stale(sample_price_series):
    """Price series with stale (unchanged) values."""
    prices = sample_price_series.copy()
    # Create stale periods
    prices.iloc[30:35] = prices.iloc[29]  # 5 consecutive unchanged
    prices.iloc[60:64] = prices.iloc[59]  # 4 consecutive unchanged
    return prices


@pytest.fixture
def price_with_gaps(sample_price_series):
    """Price series with missing values."""
    prices = sample_price_series.copy()
    prices.iloc[10:13] = np.nan  # 3-day gap
    prices.iloc[40:45] = np.nan  # 5-day gap
    return prices


@pytest.fixture
def sample_ohlcv_df():
    """Generate sample OHLCV DataFrame."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    close = 100 + np.cumsum(np.random.randn(100) * 0.5)

    df = pd.DataFrame(
        {
            "Open": close + np.random.randn(100) * 0.2,
            "High": close + np.abs(np.random.randn(100) * 0.3),
            "Low": close - np.abs(np.random.randn(100) * 0.3),
            "Close": close,
            "Volume": np.random.randint(1000000, 10000000, 100),
        },
        index=dates,
    )

    return df
