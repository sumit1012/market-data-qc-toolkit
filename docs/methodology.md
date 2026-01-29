# QC Detection Methodology

## Outlier Detection

### Median Absolute Deviation (MAD)
- **Formula**: Modified Z-score = 0.6745 × (x - median) / MAD
- **Default Threshold**: 3.5 (approximately 3σ for normal data)
- **Rationale**: Robust to outliers unlike standard deviation
- **Reference**: Iglewicz & Hoaglin (1993), "How to Detect and Handle Outliers"

### Interquartile Range (IQR)
- **Formula**: Flag if x < Q1 - k×IQR or x > Q3 + k×IQR
- **Default Threshold**: k=1.5 (standard), k=3.0 (extreme only)
- **Rationale**: Classic box-plot method, distribution-free

### Rolling Z-Score
- **Formula**: Z = (x - rolling_mean) / rolling_std
- **Default Window**: 20 trading days
- **Default Threshold**: 3.0
- **Rationale**: Adapts to non-stationary time series; detects local anomalies

## Stale Price Detection

- **Definition**: Consecutive unchanged closing prices exceeding a threshold
- **Tolerance**: 1e-8 (handles floating-point precision)
- **Minimum Streak**: 3 consecutive days (configurable)
- **Use Case**: Identifies data feed issues, illiquid instruments, or weekends not properly filtered

## Variance Break Detection

### Rolling Variance Ratio
- **Method**: Compare short-term variance to long-term variance
- **Short Window**: 20 trading days
- **Long Window**: 60 trading days (3× short)
- **Threshold**: Ratio > 2.0 or < 0.5 indicates regime change
- **Interpretation**: Detects volatility regime transitions (e.g., calm → crisis)

### CUSUM (Cumulative Sum)
- **Method**: Cumulative sum control chart on squared returns
- **Threshold**: 5.0 (default)
- **Drift**: 0.5 (allowable deviation before accumulation)
- **Use Case**: More sensitive to gradual variance shifts

## Missingness Analysis

- **Expected Frequency**: Business days (pandas 'B' frequency)
- **Metrics Computed**:
  - Total missing percentage
  - Consecutive missing streak lengths
  - Weekday distribution of missing data
- **Note**: US market holidays appear as "missing" in current implementation

## Imputation Methods

### Forward-Fill (ffill)
- Carries last valid observation forward
- Pros: Simple, preserves recent price level
- Cons: Understates volatility during gaps

### Linear Interpolation
- Interpolates linearly between valid endpoints
- Pros: Better for short gaps, maintains trend
- Cons: Assumes linear price path (unrealistic for multi-day gaps)

### Seasonal (Weekday-Based)
- Uses same-weekday values from adjacent weeks
- Lookback: ±4 weeks by default
- Pros: Captures day-of-week effects
- Cons: Simplified; not full STL decomposition

## Impact Evaluation

### Volatility
- **Formula**: σ_annual = σ_daily × √252
- **Comparison**: Before vs. after imputation

### Value at Risk (VaR)
- **Method**: Parametric (assumes normal distribution)
- **Confidence**: 95%
- **Formula**: VaR = μ + z_0.05 × σ
- **Limitation**: Underestimates tail risk; for production use historical/Monte Carlo

### Maximum Drawdown
- **Formula**: max((cummax - price) / cummax)
- **Interpretation**: Worst peak-to-trough decline
