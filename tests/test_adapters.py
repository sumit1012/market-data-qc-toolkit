"""Tests for data adapters."""
import pandas as pd
import pytest

from src.qc_toolkit.data.adapters import YFinanceAdapter, get_adapter


class TestYFinanceAdapter:
    """Tests for YFinance adapter."""

    @pytest.mark.slow
    def test_fetch_single_ticker(self):
        """Should fetch data for a single ticker."""
        adapter = YFinanceAdapter()
        df = adapter.fetch("SPY", "2024-01-01", "2024-01-31")

        assert not df.empty
        assert "Close" in df.columns
        assert "Open" in df.columns
        assert "High" in df.columns
        assert "Low" in df.columns
        assert "Volume" in df.columns

    @pytest.mark.slow
    def test_fetch_multiple_tickers(self):
        """Should fetch data for multiple tickers."""
        adapter = YFinanceAdapter()
        data = adapter.fetch_multiple(
            ["SPY", "QQQ"], "2024-01-01", "2024-01-31", show_progress=False
        )

        assert len(data) == 2
        assert "SPY" in data
        assert "QQQ" in data


class TestGetAdapter:
    """Tests for adapter factory."""

    def test_get_yfinance_adapter(self):
        """Should return YFinance adapter."""
        adapter = get_adapter("yfinance")
        assert isinstance(adapter, YFinanceAdapter)

    def test_unknown_adapter_raises(self):
        """Should raise for unknown adapter."""
        with pytest.raises(ValueError):
            get_adapter("unknown")
