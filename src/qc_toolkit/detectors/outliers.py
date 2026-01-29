"""Outlier detection methods: MAD, IQR, Rolling Z-Score."""
import numpy as np
import pandas as pd

from .base import BaseDetector, DetectionResult


class MADOutlierDetector(BaseDetector):
    """
    Median Absolute Deviation (MAD) based outlier detection.

    MAD is robust to outliers unlike standard deviation.
    Default threshold of 3.5 corresponds to ~3 sigma for normal data.
    """

    name = "mad_outlier"

    def __init__(self, threshold: float = 3.5):
        self.threshold = threshold

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Detect outliers using MAD method."""
        threshold = kwargs.get("threshold", self.threshold)

        median = series.median()
        mad = np.median(np.abs(series - median))

        # Avoid division by zero
        if mad == 0:
            flags = pd.Series(False, index=series.index)
        else:
            # Modified z-score
            modified_z = 0.6745 * (series - median) / mad
            flags = np.abs(modified_z) > threshold

        return DetectionResult(
            flags=flags,
            metadata={
                "threshold": threshold,
                "median": median,
                "mad": mad,
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )


class IQROutlierDetector(BaseDetector):
    """
    Interquartile Range (IQR) based outlier detection.

    Classic box-plot method. Points outside [Q1 - k*IQR, Q3 + k*IQR] are flagged.
    Default k=1.5 for standard outliers, k=3.0 for extreme outliers.
    """

    name = "iqr_outlier"

    def __init__(self, multiplier: float = 1.5):
        self.multiplier = multiplier

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Detect outliers using IQR method."""
        multiplier = kwargs.get("multiplier", self.multiplier)

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        flags = (series < lower_bound) | (series > upper_bound)

        return DetectionResult(
            flags=flags,
            metadata={
                "multiplier": multiplier,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )


class RollingZScoreDetector(BaseDetector):
    """
    Rolling Z-Score outlier detection.

    Computes z-score relative to a rolling window, useful for
    detecting outliers in non-stationary time series.
    """

    name = "rolling_zscore"

    def __init__(self, window: int = 20, threshold: float = 3.0):
        self.window = window
        self.threshold = threshold

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Detect outliers using rolling z-score."""
        window = kwargs.get("window", self.window)
        threshold = kwargs.get("threshold", self.threshold)

        rolling_mean = series.rolling(window=window, min_periods=1).mean()
        rolling_std = series.rolling(window=window, min_periods=1).std()

        # Avoid division by zero
        rolling_std = rolling_std.replace(0, np.nan)

        z_scores = (series - rolling_mean) / rolling_std
        flags = np.abs(z_scores) > threshold

        # Fill NaN with False (can't determine at start of series)
        flags = flags.fillna(False)

        return DetectionResult(
            flags=flags,
            metadata={
                "window": window,
                "threshold": threshold,
                "z_scores": z_scores,
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )


def get_outlier_detectors(config=None) -> list[BaseDetector]:
    """Get all configured outlier detectors."""
    if config is None:
        return [
            MADOutlierDetector(),
            IQROutlierDetector(),
            RollingZScoreDetector(),
        ]

    return [
        MADOutlierDetector(threshold=config.outlier_mad_threshold),
        IQROutlierDetector(multiplier=config.outlier_iqr_multiplier),
        RollingZScoreDetector(
            window=config.outlier_zscore_window,
            threshold=config.outlier_zscore_threshold,
        ),
    ]
