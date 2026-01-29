"""Configuration management for QC Toolkit."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class QCConfig:
    """Configuration for QC pipeline run."""

    tickers: list[str] = field(default_factory=lambda: ["SPY", "AAPL"])
    start_date: str = "2020-01-01"
    end_date: str = "2024-01-01"
    data_source: str = "yfinance"  # or "stooq"
    cache_enabled: bool = True
    cache_dir: str = "data/cache"

    # Outlier detection params
    outlier_mad_threshold: float = 3.5
    outlier_iqr_multiplier: float = 1.5
    outlier_zscore_window: int = 20
    outlier_zscore_threshold: float = 3.0

    # Stale detection params
    stale_tolerance: float = 1e-8
    stale_min_consecutive: int = 3

    # Variance break params
    variance_window: int = 20
    variance_ratio_threshold: float = 2.0

    # Imputation params
    imputation_method: str = "ffill"  # ffill, linear, seasonal

    # Output params
    output_dir: str = "output"
    output_formats: list[str] = field(default_factory=lambda: ["csv", "json"])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QCConfig":
        """Load configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        # Filter to valid fields and coerce types
        filtered = {}
        for k, v in data.items():
            if k in cls.__dataclass_fields__:
                field_type = cls.__dataclass_fields__[k].type
                # Handle float fields that might be parsed as strings
                if field_type == float and isinstance(v, str):
                    v = float(v)
                elif field_type == int and isinstance(v, str):
                    v = int(v)
                filtered[k] = v

        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}
