# QRS Timing Signal

## Overview

**Source:** Chinese quantitative research
**Original Application:** A-Share index timing
**Adaptation:** Futures support/resistance analysis

QRS (Quantitative Resistance-Support) measures the relative strength between support and resistance levels using the slope of High~Low regression. It's closely related to RSRS but with enhanced penalty terms.

---

## Core Concept

### The Intuition

The signal focuses on **how market participants perceive support vs resistance**:

- **High beta (steep slope)**: Support is strong relative to resistance - bullish
- **Low beta (flat slope)**: Resistance dominates support - bearish

### Mathematical Foundation

Using linear regression:
```
High_t = alpha + beta * Low_t + epsilon
```

Where:
- **beta** = std(High) / std(Low) * corr(High, Low)
- **R-squared** = corr(High, Low)^2

### QRS Formula

```
QRS = zscore(beta) * R^n

Where:
- zscore(beta) = (beta - mean(beta)) / std(beta)
- R^n = correlation^n (penalty term, typically n=2)
```

The penalty term filters out periods where High/Low have weak correlation (unreliable beta).

---

## Implementation

### Basic QRS Calculator

```python
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

class QRSCalculator:
    """
    QRS (Quantitative Resistance-Support) Signal Calculator

    Measures support/resistance relative strength via High~Low regression
    """

    def __init__(self, high: pd.Series, low: pd.Series):
        """
        Parameters:
        -----------
        high : High price series
        low : Low price series
        """
        self.high = high
        self.low = low
        self.beta = None
        self.r_squared = None
        self.signal = None

    def calculate_beta(self, window: int = 18) -> pd.DataFrame:
        """
        Calculate rolling regression beta (High ~ Low)

        Parameters:
        -----------
        window : Lookback period for regression

        Returns:
        --------
        DataFrame with beta and R-squared
        """
        betas = []
        r_squareds = []

        for i in range(window, len(self.high)):
            h = self.high.iloc[i-window:i].values
            l = self.low.iloc[i-window:i].values

            # Linear regression
            slope, intercept, r_value, p_value, std_err = scipy_stats.linregress(l, h)

            betas.append(slope)
            r_squareds.append(r_value ** 2)

        # Pad beginning
        betas = [np.nan] * window + betas
        r_squareds = [np.nan] * window + r_squareds

        result = pd.DataFrame({
            'beta': betas,
            'r_squared': r_squareds
        }, index=self.high.index)

        self.beta = result['beta']
        self.r_squared = result['r_squared']

        return result

    def calculate_qrs(self,
                      beta_window: int = 18,
                      zscore_window: int = 600,
                      penalty_power: int = 2,
                      adjust_penalty: bool = False) -> pd.Series:
        """
        Calculate QRS signal

        Parameters:
        -----------
        beta_window : Window for beta calculation
        zscore_window : Window for z-score standardization
        penalty_power : Power for R-squared penalty (0, 1, 2, or 3)
        adjust_penalty : Normalize penalty by rolling mean

        Returns:
        --------
        QRS signal series
        """
        # Calculate beta if not done
        if self.beta is None:
            self.calculate_beta(beta_window)

        # Z-score of beta
        beta_mean = self.beta.rolling(zscore_window).mean()
        beta_std = self.beta.rolling(zscore_window).std()
        zscore_beta = (self.beta - beta_mean) / beta_std

        # Penalty term
        penalty = self.r_squared ** penalty_power

        if adjust_penalty:
            # Normalize penalty by rolling mean to maintain scale
            penalty_mean = penalty.rolling(zscore_window).mean()
            penalty = penalty / penalty_mean

        # QRS signal
        self.signal = zscore_beta * penalty
        self.signal.name = 'QRS'

        return self.signal

    def calculate_simple_beta(self, window: int = 18) -> pd.Series:
        """
        Simplified beta without correlation term

        beta_simple = std(High) / std(Low)

        This removes the correlation component for comparison
        """
        simple_betas = []

        for i in range(window, len(self.high)):
            h = self.high.iloc[i-window:i]
            l = self.low.iloc[i-window:i]

            beta = h.std() / l.std()
            simple_betas.append(beta)

        simple_betas = [np.nan] * window + simple_betas

        return pd.Series(simple_betas, index=self.high.index, name='simple_beta')
```

### Vectorized Implementation (Faster)

```python
def qrs_vectorized(high: pd.Series,
                   low: pd.Series,
                   beta_window: int = 18,
                   zscore_window: int = 600,
                   penalty_power: int = 2) -> pd.DataFrame:
    """
    Vectorized QRS calculation for better performance

    Parameters:
    -----------
    high, low : Price series
    beta_window : Regression lookback
    zscore_window : Z-score lookback
    penalty_power : R^n penalty

    Returns:
    --------
    DataFrame with beta, r_squared, and QRS signal
    """
    # Rolling stats
    high_std = high.rolling(beta_window).std()
    low_std = low.rolling(beta_window).std()
    correlation = high.rolling(beta_window).corr(low)

    # Beta = (std_high / std_low) * correlation
    beta = (high_std / low_std) * correlation

    # R-squared = correlation^2
    r_squared = correlation ** 2

    # Z-score of beta
    beta_mean = beta.rolling(zscore_window).mean()
    beta_std = beta.rolling(zscore_window).std()
    zscore_beta = (beta - beta_mean) / beta_std

    # QRS signal
    qrs_signal = zscore_beta * (r_squared ** penalty_power)

    return pd.DataFrame({
        'beta': beta,
        'r_squared': r_squared,
        'zscore_beta': zscore_beta,
        'QRS': qrs_signal
    })
```

---

## Trading Strategy

```python
class QRSStrategy:
    """
    QRS-based market timing strategy

    Uses threshold crossover with hysteresis
    """

    def __init__(self,
                 upper_threshold: float = 0.7,
                 lower_threshold: float = -0.7,
                 use_dynamic_bounds: bool = False,
                 dynamic_window: int = 252):
        """
        Parameters:
        -----------
        upper_threshold : Go long above this level
        lower_threshold : Exit below this level
        use_dynamic_bounds : Use rolling std for thresholds
        dynamic_window : Window for dynamic threshold calculation
        """
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.use_dynamic_bounds = use_dynamic_bounds
        self.dynamic_window = dynamic_window

    def generate_signals(self, qrs: pd.Series) -> pd.DataFrame:
        """
        Generate trading signals from QRS

        Returns DataFrame with:
        - upper_bound: Dynamic or fixed upper threshold
        - lower_bound: Dynamic or fixed lower threshold
        - signal: 1 (long), 0 (flat), -1 (short)
        - position: Actual position accounting for hysteresis
        """
        result = pd.DataFrame(index=qrs.index)
        result['qrs'] = qrs

        if self.use_dynamic_bounds:
            # Dynamic bounds based on rolling statistics
            rolling_mean = qrs.rolling(self.dynamic_window).mean()
            rolling_std = qrs.rolling(self.dynamic_window).std()
            result['upper_bound'] = rolling_mean + rolling_std
            result['lower_bound'] = rolling_mean - rolling_std
        else:
            result['upper_bound'] = self.upper_threshold
            result['lower_bound'] = self.lower_threshold

        # Generate positions with hysteresis
        positions = np.zeros(len(qrs))

        for i in range(1, len(qrs)):
            value = qrs.iloc[i]
            upper = result['upper_bound'].iloc[i]
            lower = result['lower_bound'].iloc[i]

            if pd.isna(value) or pd.isna(upper) or pd.isna(lower):
                positions[i] = positions[i-1]
            elif value > upper:
                positions[i] = 1  # Go long
            elif value < lower:
                positions[i] = 0  # Exit (or -1 for short)
            else:
                positions[i] = positions[i-1]  # Hold

        result['position'] = positions

        return result

    def backtest(self, df: pd.DataFrame, qrs: pd.Series) -> pd.DataFrame:
        """
        Backtest QRS strategy

        Parameters:
        -----------
        df : DataFrame with 'close' prices
        qrs : QRS signal series

        Returns:
        --------
        DataFrame with backtest results
        """
        signals = self.generate_signals(qrs)
        result = signals.copy()

        # Align close prices
        result['close'] = df['close']
        result['returns'] = df['close'].pct_change()

        # Strategy returns (position from previous day)
        result['strategy_returns'] = result['position'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns'].fillna(0)).cumprod()
        result['benchmark'] = (1 + result['returns'].fillna(0)).cumprod()

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        sharpe = (result['strategy_returns'].mean() /
                  result['strategy_returns'].std() * np.sqrt(252))
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        # Trade statistics
        position_changes = result['position'].diff().fillna(0)
        num_trades = (position_changes != 0).sum()

        print(f"=== QRS Backtest Results ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")
        print(f"Number of Trades: {num_trades}")

        return result
```

---

## Penalty Power Analysis

The penalty power `n` in `R^n` controls how much noise filtering occurs:

| Power | Effect | Use Case |
|-------|--------|----------|
| **n=0** | No penalty | Maximum signals, more noise |
| **n=1** | Linear | Moderate filtering |
| **n=2** | Quadratic (default) | Good balance |
| **n=3** | Cubic | Heavy filtering, fewer signals |

### Adjusted Penalty

To maintain consistent signal magnitude across different penalty powers:

```python
def adjusted_qrs(beta_zscore: pd.Series,
                 r_squared: pd.Series,
                 penalty_power: int,
                 lookback: int = 600) -> pd.Series:
    """
    QRS with scale-adjusted penalty term

    Divides penalty by its rolling mean to maintain scale
    """
    penalty = r_squared ** penalty_power
    penalty_normalized = penalty / penalty.rolling(lookback).mean()

    return beta_zscore * penalty_normalized
```

---

## Adapting for Futures

### Key Modifications

1. **Higher frequency** - Use hourly instead of daily
2. **Intraday high/low** - Use session highs/lows
3. **Shorter windows** - 10-18 bars for beta, 100-200 for z-score
4. **Bidirectional signals** - Allow short positions

### Futures QRS

```python
def futures_qrs(df: pd.DataFrame,
                beta_window: int = 14,
                zscore_window: int = 100,
                penalty_power: int = 2) -> pd.DataFrame:
    """
    QRS adapted for futures trading

    Parameters:
    -----------
    df : DataFrame with high, low columns
    beta_window : Shorter for intraday
    zscore_window : Shorter normalization window
    penalty_power : R^n penalty

    Returns:
    --------
    DataFrame with QRS and trading signals
    """
    result = df.copy()

    # Calculate QRS
    qrs_df = qrs_vectorized(
        df['high'],
        df['low'],
        beta_window=beta_window,
        zscore_window=zscore_window,
        penalty_power=penalty_power
    )

    result['QRS'] = qrs_df['QRS']
    result['beta'] = qrs_df['beta']
    result['r_squared'] = qrs_df['r_squared']

    # Bidirectional signals for futures
    result['signal'] = np.where(
        result['QRS'] > 0.7, 1,
        np.where(result['QRS'] < -0.7, -1, 0)
    )

    return result
```

---

## Recommended Parameters

### Equities (Daily)

| Parameter | Value | Notes |
|-----------|-------|-------|
| beta_window | 18 | Original research |
| zscore_window | 600 | ~2.5 years |
| penalty_power | 2 | R-squared |
| upper_threshold | 0.7 | ~1 std |
| lower_threshold | -0.7 | ~-1 std |

### Futures (Hourly)

| Instrument | beta_window | zscore_window | threshold |
|------------|-------------|---------------|-----------|
| ES/MES | 14 | 100 | 0.8 |
| NQ/MNQ | 12 | 80 | 1.0 |
| GC/MGC | 18 | 120 | 0.7 |
| CL/MCL | 14 | 100 | 0.8 |

---

## Comparison: QRS vs RSRS

| Aspect | QRS | RSRS |
|--------|-----|------|
| Core metric | beta * R^n | beta (slope only) |
| Noise filtering | Built-in penalty | Optional R^2 filter |
| Signal scale | Normalized | May need adjustment |
| Complexity | More complex | Simpler |

### When to Use Which

- **RSRS**: Quick implementation, clearer interpretation
- **QRS**: Better noise filtering, more robust in choppy markets

---

## Dynamic Threshold Variant

Research shows dynamic thresholds can reduce drawdowns:

```python
def qrs_dynamic_threshold(qrs: pd.Series,
                          window: int = 252) -> pd.DataFrame:
    """
    QRS with dynamic upper/lower bounds

    Bounds = rolling_mean +/- rolling_std

    Reduces drawdown but may reduce returns
    """
    result = pd.DataFrame(index=qrs.index)
    result['qrs'] = qrs

    rolling_mean = qrs.rolling(window).mean()
    rolling_std = qrs.rolling(window).std()

    result['upper_bound'] = rolling_mean + rolling_std
    result['lower_bound'] = rolling_mean - rolling_std

    # Performance trade-off:
    # Fixed bounds: Higher returns, higher drawdown (~50%)
    # Dynamic bounds: Lower returns (~1% less), lower drawdown (~40%)

    return result
```

---

## References

1. Original RSRS research - Guotai Junan Securities

2. QRS enhancement research - Chinese quantitative papers

3. High-Low correlation analysis - Support/resistance dynamics

4. Penalty term optimization - Noise filtering in technical indicators
