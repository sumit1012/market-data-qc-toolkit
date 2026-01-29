"""Base classes for QC detectors."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class DetectionResult:
    """Result from a QC detector."""

    flags: pd.Series  # Boolean series indicating flagged points
    metadata: dict[str, Any]  # Additional info (thresholds used, etc.)
    detector_name: str
    column_analyzed: str

    @property
    def flagged_count(self) -> int:
        """Number of flagged data points."""
        return int(self.flags.sum())

    @property
    def flagged_pct(self) -> float:
        """Percentage of flagged data points."""
        return (self.flags.sum() / len(self.flags)) * 100 if len(self.flags) > 0 else 0.0

    def flagged_dates(self) -> pd.DatetimeIndex:
        """Return dates of flagged points."""
        return self.flags[self.flags].index


class BaseDetector(ABC):
    """Abstract base class for all QC detectors."""

    name: str = "base"

    @abstractmethod
    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """
        Run detection on a time series.

        Parameters
        ----------
        series : pd.Series
            Time series data to analyze (e.g., Close prices)
        **kwargs
            Detector-specific parameters

        Returns
        -------
        DetectionResult
            Detection results with flags and metadata
        """
        pass

    def detect_dataframe(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        **kwargs,
    ) -> dict[str, DetectionResult]:
        """Run detection on multiple columns."""
        if columns is None:
            columns = ["Close"]  # Default to Close price

        results = {}
        for col in columns:
            if col in df.columns:
                results[col] = self.detect(df[col], **kwargs)

        return results
