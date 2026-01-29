"""Evaluate impact of imputation on returns and risk metrics."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class ImpactMetrics:
    """Metrics comparing before/after imputation."""

    # Returns metrics
    returns_mean_before: float
    returns_mean_after: float
    returns_std_before: float
    returns_std_after: float

    # Volatility (annualized)
    volatility_before: float
    volatility_after: float
    volatility_change_pct: float

    # Drawdown metrics
    max_drawdown_before: float
    max_drawdown_after: float

    # VaR (95% parametric)
    var_95_before: float
    var_95_after: float

    # Data quality
    nans_before: int
    nans_after: int


class ImpactEvaluator:
    """
    Evaluates the impact of imputation on returns and risk metrics.

    Compares statistics before and after imputation to ensure
    imputation doesn't distort key financial metrics significantly.
    """

    TRADING_DAYS_PER_YEAR = 252

    def evaluate(
        self,
        original: pd.Series,
        imputed: pd.Series,
        mask: pd.Series | None = None,
    ) -> ImpactMetrics:
        """
        Evaluate impact of imputation.

        Parameters
        ----------
        original : pd.Series
            Original price series (may have NaNs or flagged values)
        imputed : pd.Series
            Imputed price series
        mask : pd.Series, optional
            Mask of imputed values (for analysis)

        Returns
        -------
        ImpactMetrics
            Comparison metrics
        """
        # Calculate returns
        returns_before = original.pct_change().dropna()
        returns_after = imputed.pct_change().dropna()

        # Basic statistics
        returns_mean_before = float(returns_before.mean()) if len(returns_before) > 0 else 0.0
        returns_mean_after = float(returns_after.mean()) if len(returns_after) > 0 else 0.0
        returns_std_before = float(returns_before.std()) if len(returns_before) > 0 else 0.0
        returns_std_after = float(returns_after.std()) if len(returns_after) > 0 else 0.0

        # Annualized volatility
        vol_before = returns_std_before * np.sqrt(self.TRADING_DAYS_PER_YEAR)
        vol_after = returns_std_after * np.sqrt(self.TRADING_DAYS_PER_YEAR)
        vol_change = ((vol_after - vol_before) / vol_before * 100) if vol_before != 0 else 0.0

        # Maximum drawdown
        dd_before = self._max_drawdown(original.dropna())
        dd_after = self._max_drawdown(imputed)

        # VaR (95% parametric - assumes normal distribution)
        var_before = self._parametric_var(returns_before, confidence=0.95)
        var_after = self._parametric_var(returns_after, confidence=0.95)

        return ImpactMetrics(
            returns_mean_before=returns_mean_before,
            returns_mean_after=returns_mean_after,
            returns_std_before=returns_std_before,
            returns_std_after=returns_std_after,
            volatility_before=vol_before,
            volatility_after=vol_after,
            volatility_change_pct=vol_change,
            max_drawdown_before=dd_before,
            max_drawdown_after=dd_after,
            var_95_before=var_before,
            var_95_after=var_after,
            nans_before=int(original.isna().sum()),
            nans_after=int(imputed.isna().sum()),
        )

    def _max_drawdown(self, prices: pd.Series) -> float:
        """Calculate maximum drawdown."""
        if len(prices) == 0:
            return 0.0
        cummax = prices.cummax()
        drawdown = (prices - cummax) / cummax
        return float(drawdown.min())

    def _parametric_var(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """
        Calculate parametric VaR assuming normal distribution.

        Returns negative number representing potential loss.
        """
        if len(returns) == 0:
            return 0.0
        z_score = stats.norm.ppf(1 - confidence)
        return float(returns.mean() + z_score * returns.std())

    def generate_comparison_table(self, metrics: ImpactMetrics) -> pd.DataFrame:
        """Generate a comparison table for display."""
        data = {
            "Metric": [
                "Daily Returns Mean",
                "Daily Returns Std",
                "Annualized Volatility",
                "Maximum Drawdown",
                "VaR (95%)",
                "NaN Count",
            ],
            "Before": [
                f"{metrics.returns_mean_before:.6f}",
                f"{metrics.returns_std_before:.6f}",
                f"{metrics.volatility_before:.2%}",
                f"{metrics.max_drawdown_before:.2%}",
                f"{metrics.var_95_before:.4f}",
                str(metrics.nans_before),
            ],
            "After": [
                f"{metrics.returns_mean_after:.6f}",
                f"{metrics.returns_std_after:.6f}",
                f"{metrics.volatility_after:.2%}",
                f"{metrics.max_drawdown_after:.2%}",
                f"{metrics.var_95_after:.4f}",
                str(metrics.nans_after),
            ],
            "Change": [
                f"{(metrics.returns_mean_after - metrics.returns_mean_before):.6f}",
                f"{(metrics.returns_std_after - metrics.returns_std_before):.6f}",
                f"{metrics.volatility_change_pct:+.2f}%",
                f"{(metrics.max_drawdown_after - metrics.max_drawdown_before):.2%}",
                f"{(metrics.var_95_after - metrics.var_95_before):.4f}",
                f"{metrics.nans_after - metrics.nans_before}",
            ],
        }
        return pd.DataFrame(data)
