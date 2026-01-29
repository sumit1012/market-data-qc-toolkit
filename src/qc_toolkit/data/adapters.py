"""Data source adapters for fetching market data."""
from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd
import yfinance as yf
from tqdm import tqdm


class DataSourceAdapter(ABC):
    """Abstract base class for data source adapters."""

    @abstractmethod
    def fetch(
        self,
        ticker: str,
        start_date: str | datetime,
        end_date: str | datetime,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a single ticker.

        Parameters
        ----------
        ticker : str
            Ticker symbol (e.g., "AAPL", "SPY")
        start_date : str or datetime
            Start date for data fetch
        end_date : str or datetime
            End date for data fetch

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: Open, High, Low, Close, Volume
            Index: DatetimeIndex
        """
        pass

    def fetch_multiple(
        self,
        tickers: list[str],
        start_date: str | datetime,
        end_date: str | datetime,
        show_progress: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch OHLCV data for multiple tickers.

        Returns
        -------
        dict[str, pd.DataFrame]
            Dictionary mapping ticker to its DataFrame
        """
        results = {}
        iterator = tqdm(tickers, desc="Fetching data") if show_progress else tickers
        for ticker in iterator:
            try:
                df = self.fetch(ticker, start_date, end_date)
                if not df.empty:
                    results[ticker] = df
            except Exception as e:
                print(f"Warning: Failed to fetch {ticker}: {e}")
        return results


class YFinanceAdapter(DataSourceAdapter):
    """Adapter for Yahoo Finance data via yfinance."""

    def fetch(
        self,
        ticker: str,
        start_date: str | datetime,
        end_date: str | datetime,
    ) -> pd.DataFrame:
        """Fetch data from Yahoo Finance."""
        tk = yf.Ticker(ticker)
        df = tk.history(start=start_date, end=end_date, auto_adjust=True)

        if df.empty:
            return pd.DataFrame()

        # Standardize column names
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"

        return df


class StooqAdapter(DataSourceAdapter):
    """Adapter for Stooq data (free, no API key needed)."""

    BASE_URL = "https://stooq.com/q/d/l/?s={ticker}&d1={start}&d2={end}&i=d"

    def fetch(
        self,
        ticker: str,
        start_date: str | datetime,
        end_date: str | datetime,
    ) -> pd.DataFrame:
        """Fetch data from Stooq."""
        # Convert dates to Stooq format (YYYYMMDD)
        start = pd.to_datetime(start_date).strftime("%Y%m%d")
        end = pd.to_datetime(end_date).strftime("%Y%m%d")

        # Stooq uses .US suffix for US stocks
        stooq_ticker = f"{ticker}.US" if "." not in ticker else ticker
        url = self.BASE_URL.format(ticker=stooq_ticker, start=start, end=end)

        try:
            df = pd.read_csv(url)
            if df.empty or "Date" not in df.columns:
                return pd.DataFrame()

            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date").sort_index()
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            return df
        except Exception:
            return pd.DataFrame()


def get_adapter(source: str = "yfinance") -> DataSourceAdapter:
    """Factory function to get appropriate adapter."""
    adapters = {
        "yfinance": YFinanceAdapter,
        "stooq": StooqAdapter,
    }
    if source not in adapters:
        raise ValueError(f"Unknown data source: {source}. Choose from {list(adapters.keys())}")
    return adapters[source]()
