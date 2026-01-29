# Known Limitations

## Detection Methods

| Method | Limitation | Mitigation |
|--------|-----------|------------|
| **MAD/IQR Outliers** | May flag legitimate large moves (earnings, Fed decisions) | Cross-reference flagged dates with event calendar |
| **Rolling Z-Score** | First N points have limited history; lag at regime boundaries | Set appropriate `min_periods`; exclude warmup |
| **Stale Detection** | Cannot distinguish true staleness from low-liquidity instruments | Cross-reference with volume data |
| **Variance Breaks** | Many flags during volatile periods; sensitive to window size | Increase `ratio_threshold` (e.g., 3.0) for fewer flags |
| **Missingness** | US holidays counted as "missing" | Implement holiday calendar for production |

## Imputation Limitations

| Method | Limitation |
|--------|-----------|
| **Forward-Fill** | Introduces autocorrelation; understates volatility during gaps |
| **Linear Interpolation** | Assumes linear price path; unrealistic for multi-day gaps |
| **Seasonal** | Simplified weekday averaging; not full STL decomposition |

## Risk Metrics

| Metric | Limitation | Production Recommendation |
|--------|-----------|---------------------------|
| **VaR (95%)** | Parametric method assumes normality; underestimates tail risk | Use historical simulation or Monte Carlo |
| **Volatility** | Uses simple returns; may differ from log-return conventions | Document convention; be consistent |

## Data Source Limitations

- **Yahoo Finance**: Occasional outages, rate limits on free tier
- **Retroactive Adjustments**: Corporate actions may cause spurious flags if data re-pulled
- **Data Quality**: No guarantee of accuracy; always validate critical analysis

## Not Implemented (Future Enhancements)

- [ ] Cross-asset correlation analysis
- [ ] Real-time streaming ingestion
- [ ] Custom holiday calendars per exchange
- [ ] Confidence intervals on detection flags
- [ ] Machine learning-based anomaly detection
- [ ] Multi-frequency support (intraday, weekly)
