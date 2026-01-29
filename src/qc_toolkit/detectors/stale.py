"""Stale price detection - identifies periods of unchanged prices."""
import pandas as pd

from .base import BaseDetector, DetectionResult


class StalePriceDetector(BaseDetector):
    """
    Detects stale (unchanged) prices over consecutive periods.

    Stale prices often indicate data feed issues, illiquidity,
    or market closures not properly handled.
    """

    name = "stale_price"

    def __init__(self, tolerance: float = 1e-8, min_consecutive: int = 3):
        """
        Parameters
        ----------
        tolerance : float
            Maximum difference to consider prices as "same"
        min_consecutive : int
            Minimum consecutive unchanged periods to flag as stale
        """
        self.tolerance = tolerance
        self.min_consecutive = min_consecutive

    def detect(self, series: pd.Series, **kwargs) -> DetectionResult:
        """Detect stale prices."""
        tolerance = kwargs.get("tolerance", self.tolerance)
        min_consecutive = kwargs.get("min_consecutive", self.min_consecutive)

        # Check if price changed from previous day
        price_diff = series.diff().abs()
        is_unchanged = price_diff <= tolerance

        # Find consecutive unchanged streaks
        flags = pd.Series(False, index=series.index)
        streak_lengths = pd.Series(0, index=series.index)

        # Calculate streak lengths
        streak = 0
        for i, (idx, unchanged) in enumerate(is_unchanged.items()):
            if unchanged:
                streak += 1
            else:
                streak = 0
            streak_lengths.iloc[i] = streak

        # Flag points that are part of a stale streak
        # Look ahead to mark entire streak
        for i in range(len(streak_lengths)):
            if streak_lengths.iloc[i] >= min_consecutive:
                # Mark this point and the preceding points in the streak
                for j in range(max(0, i - streak_lengths.iloc[i] + 1), i + 1):
                    flags.iloc[j] = True

        # Count actual stale streaks
        stale_streaks = []
        current_streak_start = None
        for i, (idx, flag) in enumerate(flags.items()):
            if flag and current_streak_start is None:
                current_streak_start = idx
            elif not flag and current_streak_start is not None:
                stale_streaks.append(
                    {
                        "start": current_streak_start,
                        "end": series.index[i - 1],
                        "length": i - series.index.get_loc(current_streak_start),
                    }
                )
                current_streak_start = None

        return DetectionResult(
            flags=flags,
            metadata={
                "tolerance": tolerance,
                "min_consecutive": min_consecutive,
                "stale_streaks": stale_streaks,
                "total_stale_days": int(flags.sum()),
            },
            detector_name=self.name,
            column_analyzed=series.name or "unknown",
        )
