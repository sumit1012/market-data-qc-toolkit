"""Missingness profiling - analyzes missing data patterns."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import BaseDetector, DetectionResult


@dataclass
class MissingnessProfile:
    """Complete missingness profile for a time series."""

    total_expected: int
    total_present: int
    total_missing: int
    missing_pct: float
    missing_streaks: list[dict]
    longest_streak: int
    weekday_distribution: dict[str, float]


class MissingnessDetector(BaseDetector):
    """
    Profiles missing data in time series.

    Identifies:
    - Overall missingness percentage
    - Missing data streaks (consecutive missing days)
    - Patterns by day of week (to separate weekends from real gaps)
    """

    name = "missingness"

    def __init__(self, expected_freq: str = "B"):
        """
        Parameters
        ----------
        expected_freq : str
            Expected data frequency. "B" for business days, "D" for calendar days.
        """
        self.expected_freq = expected_freq

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Profile missingness in the series."""
        expected_freq = kwargs.get("expected_freq", self.expected_freq)

        # Create expected date range
        if len(series) == 0:
            flags = pd.Series(dtype=bool)
            return DetectionResult(
                flags=flags,
                metadata={"error": "Empty series"},
                detector_name=self.name,
                column_analyzed=series.name or "unknown",
            )

        expected_index = pd.date_range(
            start=series.index.min(),
            end=series.index.max(),
            freq=expected_freq,
        )

        # Find missing dates
        present_dates = set(series.index)
        expected_dates = set(expected_index)
        missing_dates = expected_dates - present_dates

        # Create flags for expected dates
        flags = pd.Series(
            [date in missing_dates for date in expected_index],
            index=expected_index,
        )

        # Calculate missing streaks
        streaks = self._find_streaks(flags)

        # Weekday distribution of missing data
        weekday_dist = self._weekday_distribution(missing_dates)

        # Create profile
        profile = MissingnessProfile(
            total_expected=len(expected_index),
            total_present=len(present_dates & expected_dates),
            total_missing=len(missing_dates),
            missing_pct=(len(missing_dates) / len(expected_index) * 100)
            if len(expected_index) > 0
            else 0.0,
            missing_streaks=streaks,
            longest_streak=max([s["length"] for s in streaks], default=0),
            weekday_distribution=weekday_dist,
        )

        return DetectionResult(
            flags=flags,
            metadata={
                "profile": profile,
                "expected_freq": expected_freq,
                "missing_dates": sorted(missing_dates),
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )

    def _find_streaks(self, flags: pd.Series) -> list[dict]:
        """Find consecutive missing data streaks."""
        streaks = []
        current_streak_start = None
        current_length = 0

        for idx, is_missing in flags.items():
            if is_missing:
                if current_streak_start is None:
                    current_streak_start = idx
                current_length += 1
            else:
                if current_streak_start is not None and current_length > 1:
                    streaks.append(
                        {
                            "start": current_streak_start,
                            "end": flags.index[flags.index.get_loc(idx) - 1],
                            "length": current_length,
                        }
                    )
                current_streak_start = None
                current_length = 0

        # Handle streak at end of series
        if current_streak_start is not None and current_length > 1:
            streaks.append(
                {
                    "start": current_streak_start,
                    "end": flags.index[-1],
                    "length": current_length,
                }
            )

        return sorted(streaks, key=lambda x: x["length"], reverse=True)

    def _weekday_distribution(self, missing_dates: set) -> dict[str, float]:
        """Calculate distribution of missing data by weekday."""
        if not missing_dates:
            return {}

        weekdays = [d.strftime("%A") for d in missing_dates]
        total = len(weekdays)

        distribution = {}
        for day in [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]:
            count = weekdays.count(day)
            distribution[day] = (count / total * 100) if total > 0 else 0.0

        return distribution


def analyze_missingness(
    df: pd.DataFrame,
    expected_freq: str = "B",
) -> dict[str, MissingnessProfile]:
    """
    Analyze missingness for all columns in a DataFrame.

    Returns
    -------
    dict[str, MissingnessProfile]
        Missingness profile per column
    """
    detector = MissingnessDetector(expected_freq=expected_freq)
    profiles = {}

    for col in df.columns:
        result = detector.detect(df[col])
        profiles[col] = result.metadata.get("profile")

    return profiles
