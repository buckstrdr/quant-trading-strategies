# ICU Moving Average (Robust Moving Average)

## Overview

**Source:** Zhongtai Securities
**Original Application:** A-Share index timing
**Adaptation:** Futures trend following with outlier resistance

ICU Moving Average uses **Repeated Median (Siegel) Regression** instead of simple averaging, making it more robust to outliers and sudden price spikes. It follows trends more accurately during volatile periods.

---

## Core Concept

### The Problem with Simple Moving Averages

Traditional SMAs have weaknesses:
- **Sensitive to outliers**: One spike affects the entire window
- **Lag**: Slow to respond to trend changes
- **Equal weighting**: Old data weighted same as recent

### ICU Solution

The Repeated Median estimator (Siegel 1982) is highly robust:
- **Breakdown point of 50%**: Can tolerate up to 50% outliers
- **Less lag**: Responds faster to genuine trend changes
- **Robust slope**: Ignores noise, captures true direction

### Mathematical Foundation

For price series P[0], P[1], ..., P[n-1]:

```
For each point i:
    median_slope_i = median{ (P[j] - P[i]) / (j - i) for all j != i }

Final slope = median{ median_slope_i for all i }

ICU_MA = intercept + slope * (n - 1)
```

---

## Implementation

### Basic ICU Moving Average

```python
import numpy as np
import pandas as pd
from scipy import stats

def siegel_slopes_ma(prices: np.ndarray, method: str = "hierarchical") -> float:
    """
    Calculate Repeated Median (Siegel 1982) robust regression endpoint

    Parameters:
    -----------
    prices : Array of prices in the window
    method : 'hierarchical' or 'separate' (scipy methods)

    Returns:
    --------
    Predicted value at the end of the window (robust MA value)
    """
    n = len(prices)
    x = np.arange(n)

    # Siegel slopes returns slope and intercept
    result = stats.siegelslopes(prices, x, method=method)

    # Return the fitted value at the last point
    return result.intercept + result.slope * (n - 1)


def calc_icu_ma(price: pd.Series, window: int) -> pd.Series:
    """
    Calculate ICU (Robust) Moving Average

    Parameters:
    -----------
    price : Price series (index=date, values=price)
    window : Lookback window

    Returns:
    --------
    ICU moving average series
    """
    if len(price) <= window:
        raise ValueError(f"Price length ({len(price)}) must be greater than window ({window})")

    return price.rolling(window).apply(siegel_slopes_ma, raw=True)
```

### Comparison with Simple MA

```python
def compare_ma_types(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Compare ICU MA with Simple MA and EMA

    Shows how ICU handles outliers better
    """
    result = df.copy()

    # Simple Moving Average
    result['SMA'] = df['close'].rolling(window).mean()

    # Exponential Moving Average
    result['EMA'] = df['close'].ewm(span=window, adjust=False).mean()

    # ICU Moving Average
    result['ICU'] = calc_icu_ma(df['close'], window)

    return result
```

### Optimized Implementation (Faster)

```python
from numba import jit

@jit(nopython=True)
def siegel_slope_fast(y: np.ndarray) -> float:
    """
    Fast Siegel slope calculation using Numba

    Optimized for rolling window calculations
    """
    n = len(y)
    x = np.arange(n, dtype=np.float64)

    # Calculate all pairwise slopes
    median_slopes = np.empty(n)

    for i in range(n):
        slopes = np.empty(n - 1)
        k = 0
        for j in range(n):
            if i != j:
                slopes[k] = (y[j] - y[i]) / (x[j] - x[i])
                k += 1
        median_slopes[i] = np.median(slopes)

    slope = np.median(median_slopes)

    # Calculate intercept using median
    intercepts = y - slope * x
    intercept = np.median(intercepts)

    return intercept + slope * (n - 1)


def calc_icu_ma_fast(price: pd.Series, window: int) -> pd.Series:
    """
    Fast ICU MA calculation using Numba

    Significantly faster for large datasets
    """
    values = price.values
    result = np.full(len(values), np.nan)

    for i in range(window - 1, len(values)):
        result[i] = siegel_slope_fast(values[i - window + 1:i + 1])

    return pd.Series(result, index=price.index, name='ICU_MA')
```

---

## Trading Strategy

### Single MA Crossover

```python
class ICUMACrossover:
    """
    ICU Moving Average Crossover Strategy

    Buy when price crosses above ICU MA
    Sell when price crosses below ICU MA
    """

    def __init__(self, window: int = 10):
        """
        Parameters:
        -----------
        window : ICU MA lookback period
        """
        self.window = window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate crossover signals

        Signal logic:
        - Buy: Price > ICU_MA and Price[-1] < ICU_MA[-1]
        - Sell: Price < ICU_MA and Price[-1] > ICU_MA[-1]
        """
        result = df.copy()
        price = df['close']

        # Calculate ICU MA
        result['icu_ma'] = calc_icu_ma(price, self.window)

        # Price vs MA
        result['above_ma'] = price > result['icu_ma']

        # Crossover detection
        result['cross_up'] = result['above_ma'] & ~result['above_ma'].shift(1)
        result['cross_down'] = ~result['above_ma'] & result['above_ma'].shift(1)

        # Position: 1 = long, 0 = flat
        positions = np.zeros(len(result))
        for i in range(1, len(result)):
            if result['cross_up'].iloc[i]:
                positions[i] = 1
            elif result['cross_down'].iloc[i]:
                positions[i] = 0
            else:
                positions[i] = positions[i-1]

        result['position'] = positions

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run backtest
        """
        result = self.generate_signals(df)

        result['returns'] = df['close'].pct_change()
        result['strategy_returns'] = result['position'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns'].fillna(0)).cumprod()
        result['benchmark'] = (1 + result['returns'].fillna(0)).cumprod()

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        sharpe = (result['strategy_returns'].mean() /
                  result['strategy_returns'].std() * np.sqrt(252))
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== ICU MA Backtest (Window={self.window}) ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return result
```

### Dual MA Crossover

```python
class ICUDualMA:
    """
    Dual ICU Moving Average System

    Uses fast ICU MA and slow SMA of the fast ICU MA
    """

    def __init__(self, fast_window: int = 15, slow_window: int = 20):
        """
        Parameters:
        -----------
        fast_window : Fast ICU MA period
        slow_window : Slow MA period (applied to fast ICU)
        """
        self.fast_window = fast_window
        self.slow_window = slow_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate dual MA crossover signals

        Buy: Fast ICU > Slow MA
        Sell: Fast ICU < Slow MA
        """
        result = df.copy()
        price = df['close']

        # Fast ICU MA
        result['fast_icu'] = calc_icu_ma(price, self.fast_window)

        # Slow MA of the fast ICU
        result['slow_ma'] = result['fast_icu'].rolling(self.slow_window).mean()

        # Signal
        result['signal'] = np.where(
            result['fast_icu'] > result['slow_ma'], 1, 0
        )

        return result

    def optimize_parameters(self,
                            df: pd.DataFrame,
                            fast_range: range = range(5, 50, 5),
                            slow_range: range = range(10, 100, 10)) -> dict:
        """
        Grid search for optimal parameters

        Uses correlation between signal and forward returns
        as objective function (more robust than pure returns)
        """
        price = df['close']
        log_returns = np.log(price / price.shift(1))

        best_score = -np.inf
        best_params = {'fast': 15, 'slow': 20}

        for fast in fast_range:
            for slow in slow_range:
                if fast >= slow:
                    continue

                try:
                    fast_icu = calc_icu_ma(price, fast)
                    slow_ma = fast_icu.rolling(slow).mean()

                    # Signal using tanh for smooth gradient
                    signal = np.tanh(fast_icu - slow_ma)

                    # Correlation as objective
                    start_idx = fast + slow
                    corr = np.corrcoef(
                        signal.iloc[start_idx:],
                        log_returns.iloc[start_idx:]
                    )[0, 1]

                    if corr > best_score:
                        best_score = corr
                        best_params = {'fast': fast, 'slow': slow}
                except:
                    continue

        return best_params
```

---

## Why ICU is Better for Volatility

### Outlier Resistance

```python
def demonstrate_outlier_resistance():
    """
    Shows how ICU handles outliers better than SMA
    """
    # Normal price series
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(100) * 0.5)

    # Add outliers (flash crashes / spikes)
    prices_with_outliers = prices.copy()
    prices_with_outliers[30] = prices[30] * 0.9  # -10% flash crash
    prices_with_outliers[60] = prices[60] * 1.1  # +10% spike

    price_series = pd.Series(prices_with_outliers)

    # Compare
    window = 10
    sma = price_series.rolling(window).mean()
    icu = calc_icu_ma(price_series, window)

    # ICU will show much smaller deviation from true trend
    # SMA will have visible distortion at outlier points

    return pd.DataFrame({
        'price': price_series,
        'SMA': sma,
        'ICU': icu
    })
```

---

## Adapting for Futures

### Key Adjustments

| Aspect | Equities | Futures |
|--------|----------|---------|
| Frequency | Daily | Hourly or 4H |
| Window | 10-120 days | 10-50 bars |
| Direction | Long only | Long/Short |
| Execution | Close | Next bar open |

### Futures Implementation

```python
def futures_icu_strategy(df: pd.DataFrame,
                         window: int = 20,
                         atr_window: int = 14,
                         atr_multiplier: float = 1.5) -> pd.DataFrame:
    """
    ICU MA strategy adapted for futures

    Includes:
    - Bidirectional signals
    - ATR-based position sizing
    - Volatility filter
    """
    result = df.copy()
    price = df['close']

    # Calculate ICU MA
    result['icu_ma'] = calc_icu_ma(price, window)

    # ATR for volatility
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result['atr'] = tr.rolling(atr_window).mean()

    # Distance from MA in ATR units
    result['distance'] = (price - result['icu_ma']) / result['atr']

    # Bidirectional signals
    result['signal'] = np.where(
        result['distance'] > atr_multiplier, 1,   # Long
        np.where(result['distance'] < -atr_multiplier, -1, 0)  # Short
    )

    # Alternative: Trend following
    result['trend_signal'] = np.where(
        price > result['icu_ma'], 1, -1
    )

    return result
```

---

## Recommended Parameters

### Equities (Daily)

| Parameter | Optimal Range | Notes |
|-----------|---------------|-------|
| Single MA | 10-20 | Fast response |
| Dual Fast | 15-30 | ICU window |
| Dual Slow | 20-60 | SMA of ICU |

### Futures (Hourly)

| Instrument | Window | Notes |
|------------|--------|-------|
| ES/MES | 20 | Standard |
| NQ/MNQ | 15 | More volatile |
| GC/MGC | 25 | Smoother trend |
| CL/MCL | 20 | Standard |

---

## Advantages Over Traditional MAs

1. **Outlier resistance**: Flash crashes don't distort the average
2. **Better trend capture**: Follows genuine moves, ignores noise
3. **Less whipsaw**: Fewer false signals in choppy markets
4. **Cleaner crossovers**: More decisive signal generation

## Limitations

1. **Computationally expensive**: O(n^2) for each window
2. **Lag still exists**: Not predictive, just more accurate
3. **Parameter sensitive**: Window choice still matters

---

## References

1. Siegel, A.F. (1982) - "Robust Regression Using Repeated Medians"

2. Zhongtai Securities - "ICU Moving Average Timing Strategy"

3. Rousseeuw, P.J. & Leroy, A.M. (1987) - "Robust Regression and Outlier Detection"
