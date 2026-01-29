"""Local caching utilities for market data."""
from hashlib import md5
from pathlib import Path

import pandas as pd


class DataCache:
    """Simple file-based cache for market data."""

    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, ticker: str, start: str, end: str) -> Path:
        """Generate cache file path."""
        key = f"{ticker}_{start}_{end}"
        hash_key = md5(key.encode()).hexdigest()[:12]
        return self.cache_dir / f"{ticker}_{hash_key}.parquet"

    def get(self, ticker: str, start: str, end: str) -> pd.DataFrame | None:
        """Retrieve cached data if available."""
        path = self._get_cache_path(ticker, start, end)
        if path.exists():
            return pd.read_parquet(path)
        return None

    def put(self, ticker: str, start: str, end: str, df: pd.DataFrame) -> None:
        """Store data in cache."""
        path = self._get_cache_path(ticker, start, end)
        df.to_parquet(path)

    def clear(self) -> int:
        """Clear all cached data. Returns number of files removed."""
        count = 0
        for f in self.cache_dir.glob("*.parquet"):
            f.unlink()
            count += 1
        return count
