"""QC Report data structure and generation."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from ..detectors.base import DetectionResult
from ..imputation.evaluator import ImpactMetrics


@dataclass
class QCReport:
    """
    Complete QC report for a single instrument.

    Contains all detection results, imputation impact,
    and summary statistics.
    """

    ticker: str
    start_date: datetime
    end_date: datetime
    data_points: int
    generated_at: datetime = field(default_factory=datetime.now)

    # Detection results
    outlier_results: dict[str, DetectionResult] = field(default_factory=dict)
    stale_result: DetectionResult | None = None
    variance_result: DetectionResult | None = None
    missingness_result: DetectionResult | None = None

    # Imputation impact
    imputation_method: str | None = None
    imputation_metrics: ImpactMetrics | None = None

    # Raw data for charts
    price_data: pd.Series | None = None
    imputed_data: pd.Series | None = None

    def summary(self) -> dict[str, Any]:
        """Generate summary statistics."""
        summary = {
            "ticker": self.ticker,
            "period": f"{self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}",
            "data_points": self.data_points,
            "generated_at": self.generated_at.isoformat(),
            "detections": {},
        }

        # Outlier summaries
        for name, result in self.outlier_results.items():
            summary["detections"][name] = {
                "flagged_count": result.flagged_count,
                "flagged_pct": round(result.flagged_pct, 2),
            }

        # Stale price summary
        if self.stale_result:
            summary["detections"]["stale_price"] = {
                "flagged_count": self.stale_result.flagged_count,
                "flagged_pct": round(self.stale_result.flagged_pct, 2),
                "streak_count": len(self.stale_result.metadata.get("stale_streaks", [])),
            }

        # Variance break summary
        if self.variance_result:
            summary["detections"]["variance_break"] = {
                "flagged_count": self.variance_result.flagged_count,
                "flagged_pct": round(self.variance_result.flagged_pct, 2),
            }

        # Missingness summary
        if self.missingness_result:
            profile = self.missingness_result.metadata.get("profile")
            if profile:
                summary["detections"]["missingness"] = {
                    "total_missing": profile.total_missing,
                    "missing_pct": round(profile.missing_pct, 2),
                    "longest_streak": profile.longest_streak,
                }

        # Imputation summary
        if self.imputation_metrics:
            summary["imputation"] = {
                "method": self.imputation_method,
                "volatility_before": round(self.imputation_metrics.volatility_before, 4),
                "volatility_after": round(self.imputation_metrics.volatility_after, 4),
                "volatility_change_pct": round(
                    self.imputation_metrics.volatility_change_pct, 2
                ),
                "var_95_before": round(self.imputation_metrics.var_95_before, 6),
                "var_95_after": round(self.imputation_metrics.var_95_after, 6),
            }

        return summary

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert flags to a DataFrame for detailed export.

        Returns DataFrame with date index and boolean columns for each detection.
        """
        if self.price_data is None:
            return pd.DataFrame()

        df = pd.DataFrame(index=self.price_data.index)
        df["Close"] = self.price_data

        # Add outlier flags
        for name, result in self.outlier_results.items():
            df[f"flag_{name}"] = result.flags.reindex(df.index, fill_value=False)

        # Add stale flag
        if self.stale_result:
            df["flag_stale"] = self.stale_result.flags.reindex(df.index, fill_value=False)

        # Add variance break flag
        if self.variance_result:
            df["flag_variance_break"] = self.variance_result.flags.reindex(
                df.index, fill_value=False
            )

        # Add any flag (union of all)
        flag_cols = [c for c in df.columns if c.startswith("flag_")]
        if flag_cols:
            df["flag_any"] = df[flag_cols].any(axis=1)

        # Add imputed data if available
        if self.imputed_data is not None:
            df["Close_imputed"] = self.imputed_data

        return df
