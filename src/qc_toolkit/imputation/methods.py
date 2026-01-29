"""Imputation methods: forward-fill, interpolation, seasonal."""
import numpy as np
import pandas as pd

from .base import BaseImputer, ImputationResult


class ForwardFillImputer(BaseImputer):
    """
    Forward-fill imputation.

    Carries the last valid observation forward. Simple and
    commonly used for market data (assumes price stays same).
    """

    name = "ffill"

    def __init__(self, limit: int | None = None):
        """
        Parameters
        ----------
        limit : int, optional
            Maximum consecutive NaNs to fill. None = no limit.
        """
        self.limit = limit

    def impute(self, series: pd.Series, mask: pd.Series | None = None) -> ImputationResult:
        """Forward-fill missing values."""
        original = series.copy()

        # If mask provided, set those positions to NaN first
        if mask is not None:
            work_series = series.copy()
            work_series[mask] = np.nan
        else:
            work_series = series.copy()

        # Track what will be imputed
        impute_mask = work_series.isna()

        # Perform imputation
        imputed = work_series.ffill(limit=self.limit)

        # For any remaining NaN at start, backfill
        imputed = imputed.bfill(limit=self.limit)

        return ImputationResult(
            original=original,
            imputed=imputed,
            mask=impute_mask,
            method=self.name,
            metadata={"limit": self.limit},
        )


class LinearInterpolationImputer(BaseImputer):
    """
    Linear interpolation imputation.

    Interpolates missing values linearly between valid points.
    Better than ffill when gaps are small and trend matters.
    """

    name = "linear"

    def __init__(self, limit: int | None = None, limit_direction: str = "both"):
        """
        Parameters
        ----------
        limit : int, optional
            Maximum consecutive NaNs to interpolate
        limit_direction : str
            Direction to limit: 'forward', 'backward', or 'both'
        """
        self.limit = limit
        self.limit_direction = limit_direction

    def impute(self, series: pd.Series, mask: pd.Series | None = None) -> ImputationResult:
        """Linearly interpolate missing values."""
        original = series.copy()

        if mask is not None:
            work_series = series.copy()
            work_series[mask] = np.nan
        else:
            work_series = series.copy()

        impute_mask = work_series.isna()

        # Perform interpolation
        imputed = work_series.interpolate(
            method="linear",
            limit=self.limit,
            limit_direction=self.limit_direction,
        )

        # Handle edges with bfill/ffill
        imputed = imputed.ffill().bfill()

        return ImputationResult(
            original=original,
            imputed=imputed,
            mask=impute_mask,
            method=self.name,
            metadata={
                "limit": self.limit,
                "limit_direction": self.limit_direction,
            },
        )


class SeasonalInterpolationImputer(BaseImputer):
    """
    Seasonal-aware interpolation (lightweight version).

    Uses same-weekday values from adjacent weeks for imputation.
    This is a simplified approach that doesn't require heavy compute
    like SARIMA or STL decomposition.

    Note: For production, consider using statsmodels STL if compute allows.
    """

    name = "seasonal"

    def __init__(self, lookback_weeks: int = 4):
        """
        Parameters
        ----------
        lookback_weeks : int
            Number of weeks to look back for same-weekday values
        """
        self.lookback_weeks = lookback_weeks

    def impute(self, series: pd.Series, mask: pd.Series | None = None) -> ImputationResult:
        """Impute using seasonal (same-weekday) averaging."""
        original = series.copy()

        if mask is not None:
            work_series = series.copy()
            work_series[mask] = np.nan
        else:
            work_series = series.copy()

        impute_mask = work_series.isna()
        imputed = work_series.copy()

        # For each missing value, find same-weekday values
        for idx in imputed[imputed.isna()].index:
            same_weekday_values = []

            # Look back and forward for same-weekday values
            for week_offset in range(-self.lookback_weeks, self.lookback_weeks + 1):
                if week_offset == 0:
                    continue
                check_date = idx + pd.Timedelta(weeks=week_offset)
                if check_date in work_series.index and pd.notna(work_series[check_date]):
                    same_weekday_values.append(work_series[check_date])

            if same_weekday_values:
                imputed[idx] = np.mean(same_weekday_values)

        # Fill any remaining with linear interpolation
        imputed = imputed.interpolate(method="linear").ffill().bfill()

        return ImputationResult(
            original=original,
            imputed=imputed,
            mask=impute_mask,
            method=self.name,
            metadata={"lookback_weeks": self.lookback_weeks},
        )


def get_imputer(method: str = "ffill", **kwargs) -> BaseImputer:
    """Factory function to get imputer by name."""
    imputers = {
        "ffill": ForwardFillImputer,
        "linear": LinearInterpolationImputer,
        "seasonal": SeasonalInterpolationImputer,
    }
    if method not in imputers:
        raise ValueError(
            f"Unknown imputation method: {method}. Choose from {list(imputers.keys())}"
        )
    return imputers[method](**kwargs)
