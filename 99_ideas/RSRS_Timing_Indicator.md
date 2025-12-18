# RSRS (Resistance Support Relative Strength) Timing Indicator

## Overview

**Source:** Everbright Securities Research (2017, 2019)
**Original Application:** A-Share market timing
**Adaptation:** Futures markets (ES, NQ, GC, CL, etc.)

RSRS is a market timing indicator that measures the **relative strength between support and resistance** using linear regression of High vs Low prices. Unlike traditional technical analysis that treats support/resistance as fixed price levels, RSRS treats them as dynamic variables.

---

## Core Concept

### The Key Insight

Traditional technical analysis treats support/resistance as **fixed price levels**. RSRS flips this - it treats them as **dynamic variables** and measures their *relative strength*.

> When support is stronger than resistance → bullish (price has room to rise)
> When resistance is stronger than support → bearish (price is capped)

### How It Works

**Step 1: Measure Support/Resistance Relationship**

Instead of drawing lines on a chart, RSRS uses **linear regression** of High vs Low prices over N days:

```
High = α + β × Low + ε
```

The **slope (β)** captures the support/resistance dynamic:

| β Value | Meaning | Market Implication |
|---------|---------|-------------------|
| **β > 1** (High) | Highs moving faster than lows | Support strong, resistance weak → Bullish |
| **β < 1** (Low) | Lows moving faster than highs | Resistance strong, support weak → Bearish |
| **β ≈ 1** | Moving together | Neutral/consolidation |

**Visual Intuition:**

```
HIGH β (Bullish):          LOW β (Bearish):
    High ↑↑↑                   High ↑
    Low  ↑                     Low  ↑↑↑

    Resistance giving way      Support breaking down
```

### Market State Interpretation

1. **In an uptrend (bull market):**
   - If support >> resistance: Bull market continues, price accelerates up
   - If resistance >> support: Bull market may end, price topping

2. **In consolidation:**
   - If support >> resistance: Bull market may start
   - If resistance >> support: Bear market may start

3. **In a downtrend (bear market):**
   - If support >> resistance: Bear market may end, price bottoming
   - If resistance >> support: Bear market continues, price accelerates down

---

## Implementation

### Basic RSRS Calculation

```python
import numpy as np
import pandas as pd
from scipy import stats

def calculate_rsrs(df: pd.DataFrame, N: int = 18) -> pd.Series:
    """
    Calculate RSRS slope using N-day rolling regression of High ~ Low

    Parameters:
    -----------
    df : DataFrame with 'high' and 'low' columns
    N : Lookback period for regression (default 18 days/bars)

    Returns:
    --------
    Series of RSRS slope values
    """
    rsrs_values = []

    for i in range(N, len(df)):
        high = df['high'].iloc[i-N:i].values
        low = df['low'].iloc[i-N:i].values

        # Linear regression: High = α + β*Low
        slope, intercept, r_value, p_value, std_err = stats.linregress(low, high)
        rsrs_values.append(slope)

    # Pad beginning with NaN
    rsrs = pd.Series([np.nan]*N + rsrs_values, index=df.index)
    return rsrs
```

### Standardized RSRS (Z-Score Version)

The raw slope varies over time (mean drifts between 0.8-1.0), so standardizing improves signals:

```python
def calculate_rsrs_zscore(df: pd.DataFrame, N: int = 18, M: int = 600) -> pd.Series:
    """
    Calculate standardized RSRS (z-score of slope)

    Parameters:
    -----------
    N : Regression window (default 18)
    M : Standardization lookback (default 600 ~2.5 years for daily)

    Returns:
    --------
    Series of RSRS z-score values
    """
    rsrs = calculate_rsrs(df, N)

    # Z-score: (value - rolling_mean) / rolling_std
    rsrs_mean = rsrs.rolling(M).mean()
    rsrs_std = rsrs.rolling(M).std()
    rsrs_z = (rsrs - rsrs_mean) / rsrs_std

    return rsrs_z
```

### Trading Strategy

**Basic Rules:**

```python
def rsrs_signals(rsrs_z: pd.Series, threshold: float = 0.7) -> pd.Series:
    """
    Generate trading signals from RSRS z-score

    Buy:  RSRS_z > +threshold
    Sell: RSRS_z < -threshold
    Hold: Otherwise

    Parameters:
    -----------
    rsrs_z : Series of RSRS z-score values
    threshold : Signal threshold (default 0.7)

    Returns:
    --------
    Series of signals (1 = long, -1 = exit/short, 0 = hold)
    """
    signals = pd.Series(0, index=rsrs_z.index)
    signals[rsrs_z > threshold] = 1   # Long
    signals[rsrs_z < -threshold] = -1  # Exit/Short
    return signals
```

---

## Enhanced Versions

The improved RSRS research (2019) introduces several refinements:

### 1. R² Adjustment (Confidence Weighting)

When the regression fit is poor (low R²), the signal is less reliable:

```python
def rsrs_r2_adjusted(df: pd.DataFrame, N: int = 18, M: int = 600) -> pd.Series:
    """
    RSRS adjusted by R² - weight by regression fit quality

    Formula: RSRS_adj = z_score(β) × R²
    """
    rsrs_z = calculate_rsrs_zscore(df, N, M)

    # Calculate R² for each regression
    r_squared = []
    for i in range(N, len(df)):
        high = df['high'].iloc[i-N:i].values
        low = df['low'].iloc[i-N:i].values
        slope, intercept, r_value, p_value, std_err = stats.linregress(low, high)
        r_squared.append(r_value ** 2)

    r2_series = pd.Series([np.nan]*N + r_squared, index=df.index)

    return rsrs_z * r2_series
```

### 2. Volatility Dampening (Reduce Whipsaws)

In high-volatility regimes, dampen the signal to reduce false signals:

```python
def rsrs_dampened(df: pd.DataFrame, N: int = 18, M: int = 600) -> pd.Series:
    """
    Dampen RSRS in high-volatility regimes to reduce false signals

    Formula: RSRS_damp = z_score(β) × R²^(4 × vol_quantile)

    When volatility is high (high quantile), the exponent increases,
    pushing R² closer to 0, dampening the signal.
    """
    rsrs_z = calculate_rsrs_zscore(df, N, M)

    # Calculate R²
    r_squared = []
    for i in range(N, len(df)):
        high = df['high'].iloc[i-N:i].values
        low = df['low'].iloc[i-N:i].values
        _, _, r_value, _, _ = stats.linregress(low, high)
        r_squared.append(r_value ** 2)
    r2_series = pd.Series([np.nan]*N + r_squared, index=df.index)

    # Calculate return volatility quantile
    returns = df['close'].pct_change()
    ret_std = returns.rolling(N).std()
    vol_quantile = ret_std.rolling(M).apply(
        lambda x: stats.percentileofscore(x.dropna(), x.iloc[-1]) / 100
        if len(x.dropna()) > 0 else 0.5,
        raw=False
    )

    # Dampen: R² ^ (4 * vol_percentile)
    dampening = r2_series ** (4 * vol_quantile)

    return rsrs_z * dampening
```

### 3. Volume-Weighted Regression

High-volume days carry more information - weight them higher:

```python
import statsmodels.api as sm

def rsrs_volume_weighted(df: pd.DataFrame, N: int = 18, M: int = 600) -> pd.Series:
    """
    RSRS using volume-weighted least squares regression

    High volume days are more informative about true support/resistance
    """
    slopes = []

    for i in range(N, len(df)):
        high = df['high'].iloc[i-N:i].values
        low = df['low'].iloc[i-N:i].values
        volume = df['volume'].iloc[i-N:i].values

        # Normalize weights
        weights = volume / volume.sum()

        # Weighted least squares
        X = sm.add_constant(low)
        model = sm.WLS(high, X, weights=weights).fit()

        slopes.append(model.params[1])  # slope coefficient

    rsrs = pd.Series([np.nan]*N + slopes, index=df.index)

    # Standardize
    rsrs_mean = rsrs.rolling(M).mean()
    rsrs_std = rsrs.rolling(M).std()
    rsrs_z = (rsrs - rsrs_mean) / rsrs_std

    return rsrs_z
```

---

## Complete Implementation Class

```python
import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, Optional
import statsmodels.api as sm


class RSRSIndicator:
    """
    RSRS (Resistance Support Relative Strength) Indicator

    Adapted from Everbright Securities research for futures markets.

    Parameters:
    -----------
    N : int - Regression lookback period (default 18)
    M : int - Z-score standardization period (default 250)
    threshold : float - Signal threshold (default 0.7)

    Methods:
    --------
    fit(df) : Calculate all RSRS variants
    get_signals(df) : Get trading signals only
    backtest(df) : Run simple backtest

    Example:
    --------
    >>> rsrs = RSRSIndicator(N=18, M=250, threshold=0.7)
    >>> result = rsrs.fit(df)
    >>> signals = result['signal']
    """

    def __init__(self, N: int = 18, M: int = 250, threshold: float = 0.7):
        self.N = N
        self.M = M
        self.threshold = threshold

    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all RSRS variants

        Parameters:
        -----------
        df : DataFrame with 'high', 'low', 'close', 'volume' columns

        Returns:
        --------
        DataFrame with columns:
        - rsrs_slope: Raw regression slope
        - rsrs_r2: R-squared of regression
        - rsrs_z: Standardized RSRS (z-score)
        - rsrs_adjusted: R²-adjusted RSRS
        - rsrs_dampened: Volatility-dampened RSRS
        - signal: Trading signal (1, 0, -1)
        """
        result = df.copy()

        # Basic RSRS slope and R²
        result['rsrs_slope'], result['rsrs_r2'] = self._calculate_rsrs(df)

        # Standardized (z-score)
        result['rsrs_z'] = self._standardize(result['rsrs_slope'])

        # R² adjusted
        result['rsrs_adjusted'] = result['rsrs_z'] * result['rsrs_r2']

        # Volatility dampened
        result['rsrs_dampened'] = self._dampen(result, df)

        # Generate signals (using dampened version)
        result['signal'] = self._generate_signals(result['rsrs_dampened'])

        return result

    def _calculate_rsrs(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """Calculate raw RSRS slope and R²"""
        slopes = []
        r_squared = []

        for i in range(len(df)):
            if i < self.N:
                slopes.append(np.nan)
                r_squared.append(np.nan)
                continue

            high = df['high'].iloc[i-self.N:i].values
            low = df['low'].iloc[i-self.N:i].values

            # Handle edge cases
            if np.std(low) == 0:
                slopes.append(np.nan)
                r_squared.append(np.nan)
                continue

            slope, intercept, r, p, se = stats.linregress(low, high)
            slopes.append(slope)
            r_squared.append(r ** 2)

        return pd.Series(slopes, index=df.index), pd.Series(r_squared, index=df.index)

    def _standardize(self, series: pd.Series) -> pd.Series:
        """Convert to z-score"""
        rolling_mean = series.rolling(self.M, min_periods=self.N).mean()
        rolling_std = series.rolling(self.M, min_periods=self.N).std()
        return (series - rolling_mean) / rolling_std

    def _dampen(self, result: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
        """Apply volatility dampening"""
        returns = df['close'].pct_change()
        ret_std = returns.rolling(self.N).std()

        # Percentile rank of current volatility
        def percentile_rank(x):
            if len(x.dropna()) < 2:
                return 0.5
            return stats.percentileofscore(x.dropna(), x.iloc[-1]) / 100

        vol_pct = ret_std.rolling(self.M, min_periods=self.N).apply(
            percentile_rank, raw=False
        )

        # Dampen: R² ^ (4 * vol_percentile)
        # When vol is high, exponent is high, R² gets pushed toward 0
        dampening = result['rsrs_r2'] ** (4 * vol_pct.clip(0.1, 0.9))

        return result['rsrs_z'] * dampening

    def _generate_signals(self, indicator: pd.Series) -> pd.Series:
        """Generate trading signals"""
        signals = pd.Series(0, index=indicator.index)
        signals[indicator > self.threshold] = 1
        signals[indicator < -self.threshold] = -1
        return signals

    def get_signals(self, df: pd.DataFrame) -> pd.Series:
        """Get trading signals only"""
        result = self.fit(df)
        return result['signal']

    def backtest(self, df: pd.DataFrame,
                 use_indicator: str = 'rsrs_dampened') -> pd.DataFrame:
        """
        Run simple backtest

        Parameters:
        -----------
        df : OHLCV DataFrame
        use_indicator : Which RSRS variant to use for signals

        Returns:
        --------
        DataFrame with backtest results
        """
        result = self.fit(df)

        # Calculate returns
        result['returns'] = df['close'].pct_change()

        # Strategy returns (signal from previous bar)
        result['strategy_returns'] = result['signal'].shift(1) * result['returns']

        # Cumulative returns
        result['cumulative_market'] = (1 + result['returns']).cumprod()
        result['cumulative_strategy'] = (1 + result['strategy_returns']).cumprod()

        # Calculate metrics
        total_return = result['cumulative_strategy'].iloc[-1] - 1
        sharpe = (result['strategy_returns'].mean() /
                  result['strategy_returns'].std() * np.sqrt(252))
        max_dd = (result['cumulative_strategy'] /
                  result['cumulative_strategy'].cummax() - 1).min()

        print(f"=== RSRS Backtest Results ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")
        print(f"Win Rate: {(result['strategy_returns'] > 0).mean():.2%}")

        return result
```

---

## Adapting RSRS for Futures

### Key Modifications

| Aspect | A-Shares (Original) | Futures (Adapted) |
|--------|---------------------|-------------------|
| **Timeframe** | Daily bars | 15-min to 4-hour bars |
| **N (regression)** | 18 days | 18-50 bars |
| **M (z-score)** | 600 days | 200-500 bars |
| **Threshold** | ±0.7 | Tune per instrument |
| **Volume weighting** | Trade value | Tick volume or contracts |

### Recommended Parameters by Instrument

| Instrument | N | M | Threshold | Timeframe | Notes |
|------------|---|---|-----------|-----------|-------|
| **ES/MES** | 18 | 250 | 0.7 | 1H | Most liquid, standard params |
| **NQ/MNQ** | 15 | 200 | 0.8 | 1H | More volatile, tighter threshold |
| **GC/MGC** | 20 | 300 | 0.6 | 1H | Trending, lower threshold |
| **CL/MCL** | 18 | 250 | 0.7 | 30min | High vol, faster timeframe |
| **YM/MYM** | 18 | 250 | 0.7 | 1H | Similar to ES |
| **SI/SIL** | 20 | 300 | 0.6 | 1H | Similar to gold |

### Usage Example for Futures

```python
import pandas as pd

# Load your futures data (must have: high, low, close, volume)
df = pd.read_csv('MGC_1h.csv', parse_dates=['datetime'], index_col='datetime')

# Initialize RSRS for gold futures
rsrs = RSRSIndicator(N=20, M=300, threshold=0.6)

# Run backtest
results = rsrs.backtest(df)

# Plot
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# Price with signals
axes[0].plot(results['close'], label='Price', alpha=0.7)
buy_signals = results[results['signal'] == 1].index
sell_signals = results[results['signal'] == -1].index
axes[0].scatter(buy_signals, results.loc[buy_signals, 'close'],
                marker='^', color='green', s=50, label='Buy')
axes[0].scatter(sell_signals, results.loc[sell_signals, 'close'],
                marker='v', color='red', s=50, label='Sell')
axes[0].set_title('Price with RSRS Signals')
axes[0].legend()

# RSRS indicator
axes[1].plot(results['rsrs_dampened'], label='RSRS Dampened')
axes[1].axhline(y=0.6, color='green', linestyle='--', alpha=0.5)
axes[1].axhline(y=-0.6, color='red', linestyle='--', alpha=0.5)
axes[1].axhline(y=0, color='gray', linestyle='-', alpha=0.3)
axes[1].set_title('RSRS Dampened Indicator')
axes[1].legend()

# Cumulative returns
axes[2].plot(results['cumulative_market'], label='Buy & Hold')
axes[2].plot(results['cumulative_strategy'], label='RSRS Strategy')
axes[2].set_title('Cumulative Returns')
axes[2].legend()

plt.tight_layout()
plt.savefig('rsrs_backtest.png', dpi=150)
plt.show()
```

---

## Why RSRS Works

1. **Measures Market Structure** - Not just price levels, but how highs and lows *relate*

2. **Adaptive** - Z-score adjusts to current market regime automatically

3. **Filters Noise** - Regression over N bars smooths single-bar anomalies

4. **Dampening Reduces Whipsaws** - Volatility adjustment reduces false signals in choppy markets

5. **Intuitive Logic** - When support strengthens faster than resistance, bulls are winning

---

## Combining with Other Indicators

RSRS works well as a **regime filter** combined with other signals:

```python
def combined_strategy(df, rsrs_threshold=0.7, ma_period=20):
    """
    Example: RSRS regime filter + MA crossover entries

    - Only take long signals when RSRS > threshold (bullish regime)
    - Only take short signals when RSRS < -threshold (bearish regime)
    """
    rsrs = RSRSIndicator(threshold=rsrs_threshold)
    result = rsrs.fit(df)

    # Add MA for entry timing
    result['ma_fast'] = df['close'].rolling(ma_period).mean()
    result['ma_slow'] = df['close'].rolling(ma_period * 2).mean()

    # Combined signal
    result['combined_signal'] = 0

    # Long: RSRS bullish AND price > fast MA
    long_cond = (result['rsrs_dampened'] > rsrs_threshold) & \
                (df['close'] > result['ma_fast'])
    result.loc[long_cond, 'combined_signal'] = 1

    # Short: RSRS bearish AND price < fast MA
    short_cond = (result['rsrs_dampened'] < -rsrs_threshold) & \
                 (df['close'] < result['ma_fast'])
    result.loc[short_cond, 'combined_signal'] = -1

    return result
```

---

## References

1. Everbright Securities (2017) - "Timing Series Report 1: Market Timing Based on Resistance Support Relative Strength (RSRS)"

2. Everbright Securities (2019) - "Technical Indicator Series Report 6: RSRS Timing Review and Improvement"

3. CICC (2021) - "Quantitative Timing Series (1): The Art of Technical Timing from a Financial Engineering Perspective" (QRS variant)

---

## Next Steps

1. **Backtest on your futures data** - Start with default params, then optimize
2. **Combine with session analysis** - RSRS may work better during RTH vs overnight
3. **Add position sizing** - Scale position by RSRS magnitude or volatility
4. **Multi-timeframe** - Use daily RSRS for bias, intraday for entries
