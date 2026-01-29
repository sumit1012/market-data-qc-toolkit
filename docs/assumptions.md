# Assumptions

## Data Assumptions

| Assumption | Description |
|------------|-------------|
| **Data Source** | Yahoo Finance (yfinance) provides reliable daily OHLCV data |
| **Adjustment** | Prices are adjusted for splits and dividends (`auto_adjust=True`) |
| **Timezone** | All timestamps normalized to naive datetime (timezone removed) |
| **Frequency** | Daily data only; no intraday support |

## Market Conventions

| Convention | Value | Rationale |
|------------|-------|-----------|
| **Trading Days/Year** | 252 | US equity market standard |
| **Weekend Handling** | Excluded | Business day frequency ('B') used |
| **Holidays** | Not explicitly handled | Appear as "missing" data |

## Statistical Assumptions

| Assumption | Impact |
|------------|--------|
| **Returns Calculation** | Simple percentage change: (P_t - P_{t-1}) / P_{t-1} |
| **Volatility Annualization** | √252 multiplier |
| **VaR Distribution** | Normal (Gaussian) — known limitation |
| **Stationarity** | Rolling windows assume local stationarity |

## Scope Limitations

- **Single-Asset Analysis**: No cross-asset correlation or portfolio-level QC
- **No Real-Time**: Batch processing only; no streaming capability
- **Historical Data**: Designed for backtesting/analysis, not live trading
- **US Markets Focus**: Holiday calendar and conventions assume US equities
