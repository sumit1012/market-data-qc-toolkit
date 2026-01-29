#!/usr/bin/env python3
"""
Market Data QC Toolkit - Main Pipeline Runner

Usage:
    python run_pipeline.py                           # Use default config
    python run_pipeline.py --config my_config.yaml   # Use custom config
    python run_pipeline.py --tickers SPY,QQQ,AAPL    # Override tickers
"""
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.qc_toolkit.config import QCConfig
from src.qc_toolkit.data.adapters import get_adapter
from src.qc_toolkit.data.cache import DataCache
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


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Market Data QC Toolkit - Run quality control pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_config.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        help="Override tickers (comma-separated, e.g., SPY,QQQ,AAPL)",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        help="Override start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        help="Override end date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Override output directory",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable data caching",
    )
    return parser.parse_args()


def run_pipeline(config: QCConfig) -> list[QCReport]:
    """
    Run the full QC pipeline.

    Returns list of QCReport objects for all tickers.
    """
    print("\n" + "=" * 60)
    print("  Market Data QC Toolkit")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Tickers: {', '.join(config.tickers)}")
    print(f"  Period: {config.start_date} to {config.end_date}")
    print(f"  Data source: {config.data_source}")
    print(f"  Imputation: {config.imputation_method}")
    print(f"  Output: {config.output_dir}")

    # Initialize components
    adapter = get_adapter(config.data_source)
    cache = DataCache(config.cache_dir) if config.cache_enabled else None

    # Fetch data
    print("\n[1/5] Fetching market data...")
    data = {}
    for ticker in config.tickers:
        # Check cache first
        if cache:
            cached = cache.get(ticker, config.start_date, config.end_date)
            if cached is not None:
                print(f"  {ticker}: loaded from cache ({len(cached)} rows)")
                data[ticker] = cached
                continue

        # Fetch from source
        df = adapter.fetch(ticker, config.start_date, config.end_date)
        if not df.empty:
            print(f"  {ticker}: fetched {len(df)} rows")
            data[ticker] = df
            if cache:
                cache.put(ticker, config.start_date, config.end_date, df)
        else:
            print(f"  {ticker}: NO DATA")

    if not data:
        print("\nError: No data fetched for any ticker!")
        return []

    # Initialize detectors
    print("\n[2/5] Running QC detectors...")
    detectors = {
        "mad": MADOutlierDetector(threshold=config.outlier_mad_threshold),
        "iqr": IQROutlierDetector(multiplier=config.outlier_iqr_multiplier),
        "zscore": RollingZScoreDetector(
            window=config.outlier_zscore_window,
            threshold=config.outlier_zscore_threshold,
        ),
        "stale": StalePriceDetector(
            tolerance=config.stale_tolerance,
            min_consecutive=config.stale_min_consecutive,
        ),
        "variance": VarianceBreakDetector(
            window=config.variance_window,
            ratio_threshold=config.variance_ratio_threshold,
        ),
        "missingness": MissingnessDetector(),
    }

    # Process each ticker
    reports = []
    for ticker, df in data.items():
        print(f"\n  Processing {ticker}...")
        close = df["Close"]

        # Run detections
        outlier_results = {
            "mad": detectors["mad"].detect(close),
            "iqr": detectors["iqr"].detect(close),
            "zscore": detectors["zscore"].detect(close),
        }
        stale_result = detectors["stale"].detect(close)
        variance_result = detectors["variance"].detect(close)
        miss_result = detectors["missingness"].detect(close)

        # Print summary
        total_outliers = sum(r.flagged_count for r in outlier_results.values())
        print(
            f"    Outliers: {total_outliers} (MAD:{outlier_results['mad'].flagged_count}, "
            f"IQR:{outlier_results['iqr'].flagged_count}, "
            f"Z:{outlier_results['zscore'].flagged_count})"
        )
        print(f"    Stale: {stale_result.flagged_count}")
        print(f"    Variance breaks: {variance_result.flagged_count}")

        profile = miss_result.metadata.get("profile")
        if profile:
            print(f"    Missing: {profile.total_missing} ({profile.missing_pct:.1f}%)")

        # Run imputation
        imputer = get_imputer(config.imputation_method)
        imp_result = imputer.impute(close)

        # Evaluate impact
        evaluator = ImpactEvaluator()
        impact = evaluator.evaluate(close, imp_result.imputed)

        print(f"    Vol change: {impact.volatility_change_pct:+.2f}%")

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
            imputation_method=config.imputation_method,
            imputation_metrics=impact,
            price_data=close,
            imputed_data=imp_result.imputed,
        )
        reports.append(report)

    # Export reports
    print("\n[3/5] Exporting reports...")
    exporter = ReportExporter(output_dir=config.output_dir)
    for report in reports:
        paths = exporter.export(report, formats=config.output_formats)
        print(f"  {report.ticker}: {', '.join(str(p) for p in paths.values())}")

    # Export aggregated summary
    print("\n[4/5] Creating aggregated summary...")
    agg_path = export_aggregated_summary(reports, output_dir=config.output_dir)
    print(f"  Saved: {agg_path}")

    # Final summary
    print("\n[5/5] Pipeline complete!")
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Tickers processed: {len(reports)}")
    print(f"  Total data points: {sum(r.data_points for r in reports):,}")
    print(f"  Reports saved to: {config.output_dir}/")
    print(f"\nTo view interactive dashboard:")
    print(f"  streamlit run src/qc_toolkit/dashboard/app.py")
    print("=" * 60 + "\n")

    return reports


def main():
    """Main entry point."""
    args = parse_args()

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = QCConfig.from_yaml(config_path)
    else:
        print(f"Config file not found: {config_path}")
        print("Using default configuration...")
        config = QCConfig()

    # Apply overrides
    if args.tickers:
        config.tickers = [t.strip().upper() for t in args.tickers.split(",")]
    if args.start_date:
        config.start_date = args.start_date
    if args.end_date:
        config.end_date = args.end_date
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.no_cache:
        config.cache_enabled = False

    # Run pipeline
    reports = run_pipeline(config)

    return 0 if reports else 1


if __name__ == "__main__":
    sys.exit(main())
