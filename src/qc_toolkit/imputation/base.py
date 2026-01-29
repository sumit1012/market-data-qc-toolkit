"""Base classes for imputation methods."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class ImputationResult:
    """Result from imputation operation."""

    original: pd.Series
    imputed: pd.Series
    mask: pd.Series  # True where values were imputed
    method: str
    metadata: dict[str, Any]

    @property
    def imputed_count(self) -> int:
        """Number of imputed values."""
        return int(self.mask.sum())

    @property
    def imputed_pct(self) -> float:
        """Percentage of imputed values."""
        return (self.mask.sum() / len(self.mask)) * 100 if len(self.mask) > 0 else 0.0


class BaseImputer(ABC):
    """Abstract base class for imputation methods."""

    name: str = "base"

    @abstractmethod
    def impute(self, series: pd.Series, mask: pd.Series | None = None) -> ImputationResult:
        """
        Impute missing values in a series.

        Parameters
        ----------
        series : pd.Series
            Series with missing values (NaN or flagged)
        mask : pd.Series, optional
            Boolean mask indicating which values to impute.
            If None, imputes all NaN values.

        Returns
        -------
        ImputationResult
            Original, imputed series, and metadata
        """
        pass
