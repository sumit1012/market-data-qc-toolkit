"""Variance break detection - identifies volatility regime changes."""
import numpy as np
import pandas as pd

from .base import BaseDetector, DetectionResult


class VarianceBreakDetector(BaseDetector):
    """
    Detects variance regime changes using rolling variance ratio.

    Flags points where the ratio of short-term to long-term variance
    exceeds a threshold, indicating potential regime change.
    """

    name = "variance_break"

    def __init__(self, window: int = 20, ratio_threshold: float = 2.0):
        """
        Parameters
        ----------
        window : int
            Rolling window size for variance calculation
        ratio_threshold : float
            Threshold for variance ratio to flag a break
        """
        self.window = window
        self.ratio_threshold = ratio_threshold

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Detect variance breaks."""
        window = kwargs.get("window", self.window)
        ratio_threshold = kwargs.get("ratio_threshold", self.ratio_threshold)

        # Calculate returns for variance analysis
        returns = series.pct_change().dropna()

        # Short-term (recent) variance
        short_var = returns.rolling(window=window, min_periods=window // 2).var()

        # Long-term (historical) variance - using 3x window
        long_window = window * 3
        long_var = returns.rolling(window=long_window, min_periods=window).var()

        # Variance ratio
        variance_ratio = short_var / long_var.replace(0, np.nan)

        # Flag regime changes (both increases and decreases)
        flags_returns = (variance_ratio > ratio_threshold) | (
            variance_ratio < 1 / ratio_threshold
        )
        flags_returns = flags_returns.fillna(False)

        # Map back to original index
        flags = pd.Series(False, index=series.index)
        flags.loc[flags_returns.index] = flags_returns

        # Store variance ratio for analysis
        full_variance_ratio = pd.Series(np.nan, index=series.index)
        full_variance_ratio.loc[variance_ratio.index] = variance_ratio

        return DetectionResult(
            flags=flags,
            metadata={
                "window": window,
                "ratio_threshold": ratio_threshold,
                "variance_ratio": full_variance_ratio,
                "breaks_detected": int(flags.sum()),
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )


class CUSUMVarianceDetector(BaseDetector):
    """
    CUSUM-based variance change detection.

    Cumulative sum control chart for detecting shifts in variance.
    More sensitive to gradual changes than ratio methods.
    """

    name = "cusum_variance"

    def __init__(self, threshold: float = 5.0, drift: float = 0.5):
        """
        Parameters
        ----------
        threshold : float
            CUSUM threshold for signaling a change
        drift : float
            Allowable drift before accumulating
        """
        self.threshold = threshold
        self.drift = drift

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Detect variance changes using CUSUM."""
        threshold = kwargs.get("threshold", self.threshold)
        drift = kwargs.get("drift", self.drift)

        returns = series.pct_change().dropna()

        # Standardize squared returns
        squared_returns = returns**2
        mean_sq = squared_returns.mean()
        std_sq = squared_returns.std()

        if std_sq == 0:
            flags = pd.Series(False, index=series.index)
            return DetectionResult(
                flags=flags,
                metadata={"threshold": threshold, "drift": drift},
                detector_name=self.name,
                column_analyzed=series.name or "unknown",
            )

        standardized = (squared_returns - mean_sq) / std_sq

        # CUSUM calculation
        cusum_pos = pd.Series(0.0, index=standardized.index)
        cusum_neg = pd.Series(0.0, index=standardized.index)

        for i in range(1, len(standardized)):
            cusum_pos.iloc[i] = max(
                0, cusum_pos.iloc[i - 1] + standardized.iloc[i] - drift
            )
            cusum_neg.iloc[i] = max(
                0, cusum_neg.iloc[i - 1] - standardized.iloc[i] - drift
            )

        # Flag where CUSUM exceeds threshold
        flags_returns = (cusum_pos > threshold) | (cusum_neg > threshold)

        # Map back to original index
        flags = pd.Series(False, index=series.index)
        flags.loc[flags_returns.index] = flags_returns

        return DetectionResult(
            flags=flags,
            metadata={
                "threshold": threshold,
                "drift": drift,
                "cusum_positive": cusum_pos,
                "cusum_negative": cusum_neg,
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )
