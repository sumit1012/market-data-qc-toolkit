# Market Data Time Series QC Toolkit

> **Outliers • Variance Breaks • Stale Prices • Missingness Detection**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/license-MIT%20(modified)-blue.svg)](LICENSE)

A config-driven Python toolkit for quality control of market data time series. Implements 6 detection methods, 3 imputation strategies, and quantifies impact on downstream risk metrics (volatility, VaR). Generates per-instrument QC reports and provides an interactive Streamlit dashboard.

![Dashboard Overview](assets/screenshots/dashboard_overview.png)

## Sample Results

| Ticker | Data Points | Outliers | Variance Breaks | Missing % | Annualized Vol |
|--------|-------------|----------|-----------------|-----------|----------------|
| SPY    | 1,509       | 5        | 310             | 3.5%      | 19.84%         |
| QQQ    | 1,509       | 2        | 258             | 3.5%      | 24.34%         |
| AAPL   | 1,509       | 8        | 180             | 3.5%      | 30.85%         |

*6 years of daily data (2019-2024), 4,527 total observations analyzed*

## Features

| Category | Methods |
|----------|---------|
| **Outlier Detection** | MAD, IQR, Rolling Z-Score |
| **Stale Price Detection** | Consecutive unchanged values |
| **Variance Breaks** | Rolling variance ratio, CUSUM |
| **Missingness Profiling** | Gap detection, streak analysis, weekday patterns |
| **Imputation** | Forward-fill, Linear interpolation, Seasonal (weekday-based) |
| **Impact Metrics** | Volatility change, VaR shift, max drawdown |

## Quick Start

```bash
# 1. Setup (30 seconds)
git clone https://github.com/sumit-thakkar/market-data-qc-toolkit.git
cd market-data-qc-toolkit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run QC Pipeline (uses cached sample data)
python run_pipeline.py --tickers SPY,QQQ,AAPL

# 3. Launch Dashboard
streamlit run src/qc_toolkit/dashboard/app.py
```

## Project Structure

```
market-data-qc-toolkit/
├── src/qc_toolkit/
│   ├── data/           # Data adapters (yfinance/Stooq) + caching
│   ├── detectors/      # MAD, IQR, Z-Score, Stale, Variance, Missingness
│   ├── imputation/     # ffill, linear, seasonal + impact evaluator
│   ├── reporting/      # QCReport class, CSV/JSON exporters
│   └── dashboard/      # Streamlit app with Plotly charts
├── tests/              # 29 pytest tests
├── config/             # YAML configuration
├── docs/               # Methodology, assumptions, limitations
├── examples/reports/   # Sample QC outputs (committed)
└── run_pipeline.py     # CLI entry point
```

## Configuration

Edit `config/default_config.yaml`:

```yaml
tickers:
  - SPY
  - QQQ
  - AAPL

start_date: "2019-01-01"
end_date: "2024-12-31"

# Detection thresholds
outlier_mad_threshold: 3.5
outlier_zscore_window: 20
variance_ratio_threshold: 2.0

# Imputation
imputation_method: "linear"
```

**Add a new instrument**: Just add the ticker symbol and re-run the pipeline.

## Output Files

| File | Description |
|------|-------------|
| `output/{TICKER}_qc_report.csv` | Date-level flags for all detectors |
| `output/{TICKER}_qc_report.json` | Summary statistics + flagged dates |
| `output/aggregated_qc_summary.csv` | Cross-instrument comparison |

## Documentation

- [Methodology](docs/methodology.md) — Detection algorithms, formulas, references
- [Assumptions](docs/assumptions.md) — Data, statistical, and market conventions
- [Limitations](docs/limitations.md) — Known constraints and edge cases

## Testing

```bash
# Run all tests
pytest tests/ -v

# Expected: 29 passed
```

## Technical Details

### Detection Methods

| Method | Formula/Approach | Default Threshold |
|--------|------------------|-------------------|
| MAD | Modified Z = 0.6745 × (x - median) / MAD | 3.5 |
| IQR | Flag if x < Q1 - k×IQR or x > Q3 + k×IQR | k = 1.5 |
| Rolling Z-Score | Z = (x - rolling_mean) / rolling_std | 3.0, window=20 |
| Stale | Consecutive |Δprice| < tolerance | 3 days min |
| Variance Ratio | short_var / long_var | > 2.0 or < 0.5 |

### Impact Evaluation

Compares before/after imputation:
- **Volatility**: σ_annual = σ_daily × √252
- **VaR (95%)**: Parametric, μ + z₀.₀₅ × σ
- **Max Drawdown**: Worst peak-to-trough decline

## Limitations

- MAD/IQR may flag legitimate large moves during earnings or Fed announcements
- Variance break detection has inherent lag at regime boundaries
- VaR assumes normal distribution (underestimates tail risk)
- US market holidays appear as "missing" data

See [docs/limitations.md](docs/limitations.md) for full details.

## License

Modified MIT License — free for personal use. Commercial use (>5 users or within an organization) requires permission. See [LICENSE](LICENSE).

**Contact**: thakkarsumit972@gmail.com
