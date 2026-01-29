#!/usr/bin/env python3
"""Generate sample QC reports using synthetic data for demonstration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.qc_toolkit.detectors import (
    IQROutlierDetector,
    MADOutlierDetector,
    MissingnessDetector,
    RollingZScoreDetector,
    StalePriceDetector,
    VarianceBreakDetector,
)
from src.qc_toolkit.imputation import ImpactEvaluator, get_imputer
from src.qc_toolkit.reporting import QCReport, ReportExporter, export_aggregated_summary


def generate_synthetic_ohlcv(ticker: str, start: str, end: str, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data with realistic characteristics."""
    np.random.seed(seed)
    dates = pd.date_range(start=start, end=end, freq="B")
    n = len(dates)

    # Generate price with random walk + drift
    returns = np.random.randn(n) * 0.015 + 0.0003  # ~24% annualized vol, slight upward drift
    price = 100 * np.exp(np.cumsum(returns))

    # Generate OHLCV
    df = pd.DataFrame(
        {
            "Open": price * (1 + np.random.randn(n) * 0.002),
            "High": price * (1 + np.abs(np.random.randn(n) * 0.01)),
            "Low": price * (1 - np.abs(np.random.randn(n) * 0.01)),
            "Close": price,
            "Volume": np.random.randint(1_000_000, 50_000_000, n),
        },
        index=dates,
    )

    # Inject some anomalies for demonstration
    # Outlier spikes
    df.iloc[50, df.columns.get_loc("Close")] *= 1.08  # 8% spike
    df.iloc[120, df.columns.get_loc("Close")] *= 0.93  # 7% drop

    # Stale period
    df.iloc[200:205, df.columns.get_loc("Close")] = df.iloc[199, df.columns.get_loc("Close")]

    return df


def main():
    """Generate sample reports."""
    print("Generating sample QC reports with synthetic data...")

    # Tickers with different seeds for variety
    tickers = {
        "SPY": 42,
        "AAPL": 123,
    }

    reports = []
    output_dir = Path("examples/reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    for ticker, seed in tickers.items():
        print(f"\nProcessing {ticker}...")

        # Generate synthetic data
        df = generate_synthetic_ohlcv(ticker, "2023-01-01", "2024-06-30", seed=seed)
        close = df["Close"]

        # Run detectors
        outlier_results = {
            "mad": MADOutlierDetector(threshold=3.5).detect(close),
            "iqr": IQROutlierDetector(multiplier=1.5).detect(close),
            "zscore": RollingZScoreDetector(window=20, threshold=3.0).detect(close),
        }
        stale_result = StalePriceDetector(min_consecutive=3).detect(close)
        variance_result = VarianceBreakDetector(window=20, ratio_threshold=2.0).detect(close)
        miss_result = MissingnessDetector().detect(close)

        # Print summary
        total_outliers = sum(r.flagged_count for r in outlier_results.values())
        print(f"  Outliers: {total_outliers}")
        print(f"  Stale: {stale_result.flagged_count}")
        print(f"  Variance breaks: {variance_result.flagged_count}")

        # Run imputation
        imputer = get_imputer("linear")
        imp_result = imputer.impute(close)

        # Evaluate impact
        evaluator = ImpactEvaluator()
        impact = evaluator.evaluate(close, imp_result.imputed)
        print(f"  Vol change: {impact.volatility_change_pct:+.2f}%")

        # Create report
        report = QCReport(
            ticker=ticker,
            start_date=df.index[0].to_pydatetime(),
            end_date=df.index[-1].to_pydatetime(),
            data_points=len(df),
            outlier_results=outlier_results,
            stale_result=stale_result,
            variance_result=variance_result,
            missingness_result=miss_result,
            imputation_method="linear",
            imputation_metrics=impact,
            price_data=close,
            imputed_data=imp_result.imputed,
        )
        reports.append(report)

        # Export individual report
        exporter = ReportExporter(output_dir=str(output_dir))
        paths = exporter.export(report)
        print(f"  Saved: {', '.join(str(p) for p in paths.values())}")

    # Export aggregated summary
    agg_path = export_aggregated_summary(reports, output_dir=str(output_dir))
    print(f"\nAggregated summary: {agg_path}")
    print("\nSample reports generated successfully!")


if __name__ == "__main__":
    main()
