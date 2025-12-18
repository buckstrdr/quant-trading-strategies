# Structural Breaks

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Detecting regime changes for ML model training
**Adaptation:** Identifying market regime shifts for futures trading strategies

Structural Breaks detect when a time series fundamentally changes its behavior (mean, variance, or both). In trading, this signals regime changes where old patterns may no longer work and new opportunities emerge.

---

## Core Concept

### Why Structural Breaks Matter

```
Problem:
- Markets operate in different regimes (trending, mean-reverting, volatile)
- Strategies that work in one regime fail in another
- Traditional indicators lag regime changes
- ML models trained on old regime perform poorly

Solution:
- Detect structural breaks in real-time
- Adjust strategy selection based on regime
- Retrain ML models when breaks occur
- Use breaks as trading signals themselves
```

### Types of Structural Breaks

| Type | What Changes | Example |
|------|--------------|---------|
| **Mean Break** | Average level shifts | Price jumps after earnings |
| **Variance Break** | Volatility regime change | VIX spike during crisis |
| **Trend Break** | Direction reversal | Bull to bear transition |
| **Correlation Break** | Relationship changes | Decorrelation in crisis |

---

## Implementation

### CUSUM Test for Mean Breaks

```python
import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, List, Dict

def cusum_test(series: pd.Series,
               threshold: float = 5.0) -> Tuple[pd.Series, List[int]]:
    """
    Cumulative Sum test for detecting mean shifts

    Parameters:
    -----------
    series : Time series to test
    threshold : Detection threshold (in std devs)

    Returns:
    --------
    Tuple of (CUSUM statistic, list of break indices)
    """
    # Standardize series
    mean = series.expanding().mean()
    std = series.expanding().std()
    z_scores = (series - mean) / std

    # Cumulative sum of deviations
    cusum_pos = pd.Series(0.0, index=series.index)
    cusum_neg = pd.Series(0.0, index=series.index)

    breaks = []

    for i in range(1, len(series)):
        cusum_pos.iloc[i] = max(0, cusum_pos.iloc[i-1] + z_scores.iloc[i])
        cusum_neg.iloc[i] = min(0, cusum_neg.iloc[i-1] + z_scores.iloc[i])

        if cusum_pos.iloc[i] > threshold:
            breaks.append(i)
            cusum_pos.iloc[i] = 0  # Reset after detection

        if cusum_neg.iloc[i] < -threshold:
            breaks.append(i)
            cusum_neg.iloc[i] = 0  # Reset after detection

    cusum = cusum_pos + cusum_neg
    return cusum, breaks


def brown_durbin_evans_test(series: pd.Series,
                            window: int = 20) -> pd.DataFrame:
    """
    Brown-Durbin-Evans CUSUM test with confidence bands

    Tests for parameter stability using recursive residuals
    """
    from statsmodels.regression.linear_model import OLS

    # Simple trend regression
    X = np.arange(len(series)).reshape(-1, 1)
    X = np.hstack([np.ones((len(series), 1)), X])
    y = series.values

    # Recursive residuals
    recursive_residuals = []

    for t in range(window, len(series)):
        model = OLS(y[:t], X[:t]).fit()
        pred = model.predict(X[t:t+1])
        resid = y[t] - pred[0]

        # Standardize
        h_t = X[t:t+1] @ np.linalg.inv(X[:t].T @ X[:t]) @ X[t:t+1].T
        std_resid = resid / (model.mse_resid ** 0.5 * (1 + h_t[0, 0]) ** 0.5)
        recursive_residuals.append(std_resid)

    recursive_residuals = np.array(recursive_residuals)

    # CUSUM of recursive residuals
    cusum = np.cumsum(recursive_residuals)

    # Confidence bands (95%)
    n = len(recursive_residuals)
    t_vals = np.arange(1, n + 1)
    upper_band = 0.948 * np.sqrt(n) + 2 * 0.948 * t_vals / np.sqrt(n)
    lower_band = -upper_band

    return pd.DataFrame({
        'cusum': cusum,
        'upper_band': upper_band,
        'lower_band': lower_band,
        'break_detected': (cusum > upper_band) | (cusum < lower_band)
    }, index=series.index[window:])
```

### Chow Test for Known Break Points

```python
def chow_test(series: pd.Series,
              break_idx: int) -> Dict[str, float]:
    """
    Chow test for structural break at a known point

    Tests if regression parameters are the same before/after break

    Parameters:
    -----------
    series : Time series
    break_idx : Index of potential break point

    Returns:
    --------
    Dict with F-statistic and p-value
    """
    from statsmodels.regression.linear_model import OLS

    y = series.values
    n = len(y)

    # Create time trend
    X = np.column_stack([np.ones(n), np.arange(n)])

    # Split data
    y1, y2 = y[:break_idx], y[break_idx:]
    X1, X2 = X[:break_idx], X[break_idx:]

    # Fit models
    model_full = OLS(y, X).fit()
    model_1 = OLS(y1, X1).fit()
    model_2 = OLS(y2, X2).fit()

    # RSS calculations
    rss_full = model_full.ssr
    rss_1 = model_1.ssr
    rss_2 = model_2.ssr
    rss_ur = rss_1 + rss_2

    # Chow statistic
    k = X.shape[1]  # Number of parameters
    f_stat = ((rss_full - rss_ur) / k) / (rss_ur / (n - 2 * k))
    p_value = 1 - stats.f.cdf(f_stat, k, n - 2 * k)

    return {
        'f_statistic': f_stat,
        'p_value': p_value,
        'break_detected': p_value < 0.05
    }


def find_break_points(series: pd.Series,
                      min_segment: int = 20,
                      significance: float = 0.01) -> List[int]:
    """
    Find multiple structural break points using sequential Chow tests

    Parameters:
    -----------
    series : Time series
    min_segment : Minimum segment length between breaks
    significance : P-value threshold for break detection

    Returns:
    --------
    List of break point indices
    """
    breaks = []

    # Test each potential break point
    for i in range(min_segment, len(series) - min_segment):
        result = chow_test(series, i)

        if result['p_value'] < significance:
            # Check if far enough from existing breaks
            if not breaks or i - breaks[-1] >= min_segment:
                breaks.append(i)

    return breaks
```

### Bai-Perron Test for Multiple Breaks

```python
def bai_perron_test(series: pd.Series,
                    max_breaks: int = 5,
                    min_segment: float = 0.15) -> Dict:
    """
    Bai-Perron test for multiple structural breaks

    Optimal detection of multiple break points with
    dynamic programming approach

    Parameters:
    -----------
    series : Time series
    max_breaks : Maximum number of breaks to find
    min_segment : Minimum segment length as fraction of series

    Returns:
    --------
    Dict with break points and BIC scores
    """
    n = len(series)
    min_length = int(n * min_segment)
    y = series.values

    # Build SSR matrix
    # ssr[i,j] = sum of squared residuals for segment [i,j]
    ssr = np.full((n, n), np.inf)

    for i in range(n - min_length + 1):
        for j in range(i + min_length - 1, n):
            segment = y[i:j+1]
            mean = np.mean(segment)
            ssr[i, j] = np.sum((segment - mean) ** 2)

    # Dynamic programming to find optimal breaks
    # cost[m, t] = minimum cost with m breaks up to time t
    cost = np.full((max_breaks + 1, n), np.inf)
    breaks_record = [[[] for _ in range(n)] for _ in range(max_breaks + 1)]

    # 0 breaks
    for t in range(min_length - 1, n):
        cost[0, t] = ssr[0, t]

    # m breaks
    for m in range(1, max_breaks + 1):
        for t in range((m + 1) * min_length - 1, n):
            for s in range(m * min_length - 1, t - min_length + 1):
                candidate_cost = cost[m-1, s] + ssr[s+1, t]
                if candidate_cost < cost[m, t]:
                    cost[m, t] = candidate_cost
                    breaks_record[m][t] = breaks_record[m-1][s] + [s + 1]

    # Select optimal number of breaks using BIC
    bic_scores = []
    for m in range(max_breaks + 1):
        k = 2 * (m + 1)  # Parameters: m+1 means, m+1 variances
        bic = n * np.log(cost[m, n-1] / n) + k * np.log(n)
        bic_scores.append(bic)

    optimal_m = np.argmin(bic_scores)
    optimal_breaks = breaks_record[optimal_m][n-1]

    return {
        'num_breaks': optimal_m,
        'break_points': optimal_breaks,
        'break_indices': [series.index[b] for b in optimal_breaks],
        'bic_scores': bic_scores,
        'cost': cost[optimal_m, n-1]
    }
```

### Variance Break Detection

```python
def variance_ratio_test(series: pd.Series,
                        window: int = 50,
                        threshold: float = 2.0) -> pd.DataFrame:
    """
    Detect variance regime changes using rolling ratio

    Parameters:
    -----------
    series : Returns or price series
    window : Rolling window size
    threshold : Ratio threshold for break detection

    Returns:
    --------
    DataFrame with variance metrics and break signals
    """
    # Calculate rolling variance
    rolling_var = series.rolling(window).var()

    # Long-term variance (expanding)
    expanding_var = series.expanding(min_periods=window*2).var()

    # Variance ratio
    var_ratio = rolling_var / expanding_var

    # Detect breaks
    high_vol_break = var_ratio > threshold
    low_vol_break = var_ratio < 1/threshold

    return pd.DataFrame({
        'rolling_var': rolling_var,
        'expanding_var': expanding_var,
        'var_ratio': var_ratio,
        'high_vol_regime': high_vol_break,
        'low_vol_regime': low_vol_break
    })


def levene_break_test(series: pd.Series,
                      window: int = 50) -> pd.Series:
    """
    Rolling Levene test for variance homogeneity

    Tests if variance is same in two adjacent windows
    """
    p_values = pd.Series(index=series.index, dtype=float)

    for i in range(2 * window, len(series)):
        sample1 = series.iloc[i - 2*window:i - window].values
        sample2 = series.iloc[i - window:i].values

        stat, p_val = stats.levene(sample1, sample2)
        p_values.iloc[i] = p_val

    return p_values
```

---

## Complete Structural Break System

```python
class StructuralBreakDetector:
    """
    Comprehensive structural break detection system

    Combines multiple tests for robust regime detection
    """

    def __init__(self,
                 mean_threshold: float = 3.0,
                 var_threshold: float = 2.0,
                 significance: float = 0.05,
                 min_segment: int = 20):
        """
        Parameters:
        -----------
        mean_threshold : CUSUM threshold for mean breaks
        var_threshold : Variance ratio threshold
        significance : P-value for statistical tests
        min_segment : Minimum bars between breaks
        """
        self.mean_threshold = mean_threshold
        self.var_threshold = var_threshold
        self.significance = significance
        self.min_segment = min_segment
        self.breaks = []

    def detect_all(self,
                   series: pd.Series,
                   returns: pd.Series = None) -> pd.DataFrame:
        """
        Run all structural break tests

        Parameters:
        -----------
        series : Price series
        returns : Returns series (calculated if not provided)

        Returns:
        --------
        DataFrame with all break signals
        """
        if returns is None:
            returns = series.pct_change()

        result = pd.DataFrame(index=series.index)

        # 1. CUSUM for mean breaks in returns
        cusum, mean_breaks = cusum_test(returns.dropna(),
                                        self.mean_threshold)
        result['cusum'] = cusum
        result['mean_break'] = False
        result.iloc[mean_breaks] = True

        # 2. Variance regime detection
        var_result = variance_ratio_test(returns.dropna(),
                                         window=self.min_segment,
                                         threshold=self.var_threshold)
        result['var_ratio'] = var_result['var_ratio']
        result['high_vol_regime'] = var_result['high_vol_regime']
        result['low_vol_regime'] = var_result['low_vol_regime']

        # 3. Combine signals
        result['any_break'] = (
            result['mean_break'] |
            result['high_vol_regime'].diff().fillna(False) |
            result['low_vol_regime'].diff().fillna(False)
        )

        # 4. Identify regimes
        result['regime'] = self._label_regimes(result)

        # Store breaks
        self.breaks = result[result['any_break']].index.tolist()

        return result

    def _label_regimes(self, result: pd.DataFrame) -> pd.Series:
        """
        Label market regimes based on break signals
        """
        regimes = pd.Series('normal', index=result.index)

        # Start with normal
        current_regime = 'normal'

        for i, idx in enumerate(result.index):
            if result.loc[idx, 'high_vol_regime']:
                current_regime = 'high_vol'
            elif result.loc[idx, 'low_vol_regime']:
                current_regime = 'low_vol'
            elif result.loc[idx, 'mean_break']:
                # Mean break in high vol = crisis
                # Mean break in low vol = breakout
                if current_regime == 'high_vol':
                    current_regime = 'crisis'
                else:
                    current_regime = 'breakout'

            regimes.iloc[i] = current_regime

        return regimes

    def get_regime_stats(self,
                         series: pd.Series,
                         result: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate statistics for each regime
        """
        returns = series.pct_change()

        stats_list = []
        for regime in result['regime'].unique():
            mask = result['regime'] == regime
            regime_returns = returns[mask]

            stats_list.append({
                'regime': regime,
                'count': mask.sum(),
                'mean_return': regime_returns.mean(),
                'volatility': regime_returns.std(),
                'sharpe': regime_returns.mean() / regime_returns.std() * np.sqrt(252),
                'skew': regime_returns.skew(),
                'kurtosis': regime_returns.kurtosis()
            })

        return pd.DataFrame(stats_list)
```

---

## Adapting for Futures

### Futures-Specific Break Detection

```python
def futures_structural_breaks(df: pd.DataFrame,
                              session_col: str = 'session',
                              atr_window: int = 14) -> pd.DataFrame:
    """
    Structural break detection adapted for futures

    Considers:
    - Session boundaries (gaps)
    - Intraday vs overnight regimes
    - ATR-normalized breaks

    Parameters:
    -----------
    df : OHLCV DataFrame
    session_col : Column identifying trading sessions
    atr_window : ATR calculation window

    Returns:
    --------
    DataFrame with futures-specific break signals
    """
    result = df.copy()

    # Calculate ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result['atr'] = tr.rolling(atr_window).mean()

    # ATR-normalized returns
    result['atr_return'] = df['close'].diff() / result['atr']

    # Detect session gaps
    if session_col in df.columns:
        session_change = df[session_col] != df[session_col].shift(1)
        gap_size = df['open'] - df['close'].shift(1)
        result['gap_atr'] = gap_size / result['atr']
        result['gap_break'] = abs(result['gap_atr']) > 2.0  # 2 ATR gap

    # Volume breaks
    result['volume_sma'] = df['volume'].rolling(20).mean()
    result['volume_ratio'] = df['volume'] / result['volume_sma']
    result['volume_break'] = result['volume_ratio'] > 3.0  # 3x average volume

    # Run CUSUM on ATR-normalized returns
    cusum, breaks = cusum_test(result['atr_return'].dropna(), threshold=4.0)
    result['cusum'] = cusum
    result['cusum_break'] = False
    if breaks:
        result.iloc[breaks, result.columns.get_loc('cusum_break')] = True

    # Combine for regime detection
    result['structural_break'] = (
        result.get('gap_break', False) |
        result['volume_break'] |
        result['cusum_break']
    )

    return result


def intraday_regime_detection(df: pd.DataFrame,
                              time_col: str = 'time') -> pd.DataFrame:
    """
    Detect intraday regime changes for day trading

    Futures exhibit different behavior during:
    - Pre-market
    - Open (first 30 min)
    - Midday consolidation
    - Close (last 30 min)
    - After hours
    """
    result = df.copy()

    # Extract hour
    if time_col in df.columns:
        hours = pd.to_datetime(df[time_col]).dt.hour
    else:
        hours = df.index.hour

    # Define time regimes
    result['time_regime'] = 'regular'
    result.loc[hours < 9, 'time_regime'] = 'pre_market'
    result.loc[(hours >= 9) & (hours < 10), 'time_regime'] = 'open'
    result.loc[(hours >= 10) & (hours < 15), 'time_regime'] = 'midday'
    result.loc[(hours >= 15) & (hours < 16), 'time_regime'] = 'close'
    result.loc[hours >= 16, 'time_regime'] = 'after_hours'

    # Calculate regime-specific volatility
    returns = df['close'].pct_change()

    for regime in result['time_regime'].unique():
        mask = result['time_regime'] == regime
        regime_vol = returns[mask].std()
        result.loc[mask, 'expected_vol'] = regime_vol

    # Flag when volatility exceeds expected for regime
    result['actual_vol'] = returns.rolling(10).std()
    result['vol_surprise'] = result['actual_vol'] / result['expected_vol']
    result['regime_break'] = result['vol_surprise'] > 2.0

    return result
```

### Trading Signals from Breaks

```python
def break_trading_signals(df: pd.DataFrame,
                          breaks_result: pd.DataFrame,
                          lookback: int = 20,
                          atr_mult: float = 1.5) -> pd.DataFrame:
    """
    Generate trading signals from structural breaks

    Strategy logic:
    1. After mean break UP → Go long on pullback
    2. After mean break DOWN → Go short on bounce
    3. After volatility expansion → Reduce position size
    4. After volatility contraction → Increase position size

    Parameters:
    -----------
    df : OHLCV DataFrame
    breaks_result : Output from structural break detector
    lookback : Bars to look back for entry timing
    atr_mult : ATR multiplier for stop loss

    Returns:
    --------
    DataFrame with trading signals
    """
    signals = pd.DataFrame(index=df.index)
    signals['signal'] = 0
    signals['position_scale'] = 1.0

    # Get ATR for stops
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    returns = df['close'].pct_change()

    for i in range(lookback, len(df)):
        idx = df.index[i]

        # Check for recent breaks
        recent_breaks = breaks_result.loc[df.index[i-lookback:i]]

        # Mean break detection
        if recent_breaks['mean_break'].any():
            break_idx = recent_breaks[recent_breaks['mean_break']].index[-1]
            break_return = returns.loc[break_idx]

            if break_return > 0:  # Upside break
                # Wait for pullback, then go long
                current_return = (df['close'].iloc[i] /
                                 df['close'].loc[break_idx] - 1)
                if current_return < -0.01:  # Pulled back 1%
                    signals.loc[idx, 'signal'] = 1
                    signals.loc[idx, 'stop_loss'] = (
                        df['close'].iloc[i] - atr.iloc[i] * atr_mult
                    )
            else:  # Downside break
                current_return = (df['close'].iloc[i] /
                                 df['close'].loc[break_idx] - 1)
                if current_return > 0.01:  # Bounced 1%
                    signals.loc[idx, 'signal'] = -1
                    signals.loc[idx, 'stop_loss'] = (
                        df['close'].iloc[i] + atr.iloc[i] * atr_mult
                    )

        # Adjust position scale based on volatility regime
        if breaks_result.loc[idx, 'regime'] == 'high_vol':
            signals.loc[idx, 'position_scale'] = 0.5
        elif breaks_result.loc[idx, 'regime'] == 'low_vol':
            signals.loc[idx, 'position_scale'] = 1.5
        elif breaks_result.loc[idx, 'regime'] == 'crisis':
            signals.loc[idx, 'position_scale'] = 0.25

    return signals
```

---

## Recommended Parameters

### By Asset Type

| Asset | Mean Threshold | Var Threshold | Min Segment |
|-------|----------------|---------------|-------------|
| ES/MES | 3.0 | 2.0 | 20 bars |
| NQ/MNQ | 3.5 | 2.5 | 20 bars |
| GC/MGC | 2.5 | 1.8 | 30 bars |
| CL/MCL | 4.0 | 2.5 | 15 bars |
| ZB/ZN | 2.0 | 1.5 | 30 bars |

### By Timeframe

| Timeframe | Min Segment | CUSUM Threshold | Notes |
|-----------|-------------|-----------------|-------|
| Daily | 20 | 3.0 | Standard parameters |
| Hourly | 20 | 3.5 | Slightly higher threshold |
| 15-min | 30 | 4.0 | More noise filtering |
| 5-min | 50 | 5.0 | Much higher threshold |

---

## Advantages

1. **Early warning**: Detects regime changes before they're obvious
2. **Objective**: Statistical tests remove subjectivity
3. **Multiple perspectives**: Combines mean and variance analysis
4. **Actionable**: Clear signals for strategy adjustment
5. **ML integration**: Perfect for retraining triggers

## Limitations

1. **Lag**: Some detection has inherent delay
2. **False positives**: Not all detected breaks are tradable
3. **Parameter sensitivity**: Thresholds need calibration
4. **Lookback bias**: Bai-Perron best for historical analysis

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Ignoring gap effects | Futures have overnight gaps | Use session-aware detection |
| Same params all markets | Each market has different characteristics | Calibrate per instrument |
| Overreacting to breaks | Not all breaks lead to new trends | Confirm with price action |
| Using in isolation | Breaks alone don't give direction | Combine with trend indicators |
| Not adjusting position size | Trading same size in all regimes | Scale with volatility regime |

---

## Integration with ML

### Retraining Triggers

```python
def should_retrain_model(breaks_result: pd.DataFrame,
                         lookback: int = 50,
                         break_count_threshold: int = 3) -> bool:
    """
    Determine if ML model should be retrained

    Retrain when structural breaks indicate
    the market regime has fundamentally changed
    """
    recent = breaks_result.tail(lookback)

    # Count recent breaks
    break_count = recent['any_break'].sum()

    # Check for regime change
    regimes = recent['regime'].unique()
    regime_changed = len(regimes) > 1

    return break_count >= break_count_threshold or regime_changed
```

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 17

2. Bai, J. & Perron, P. (1998) - "Estimating and Testing Linear Models with Multiple Structural Changes"

3. Brown, R.L., Durbin, J. & Evans, J.M. (1975) - "Techniques for Testing the Constancy of Regression Relationships over Time"

4. Chow, G.C. (1960) - "Tests of Equality Between Sets of Coefficients in Two Linear Regressions"
