# VIX Construction and Application

## Overview

**Source:** Northeast Securities (2018)
**Original Application:** Chinese market volatility index construction
**Adaptation:** Volatility-based futures timing

VIX (Volatility Index) measures expected market volatility from options prices. High VIX indicates fear; low VIX indicates complacency. This document covers constructing a VIX-like indicator and using it for market timing.

---

## Core Concept

### What VIX Measures

- **Implied volatility**: Market's expectation of future volatility
- **30-day forward**: Standard VIX looks 30 days ahead
- **Fear gauge**: High VIX = market fear, low VIX = complacency

### Key Trading Insight

Research shows:
- **Low VIX percentile (< 20%)**: Higher probability of positive returns
- **High VIX percentile (> 85%)**: Crowding effect, negative returns likely
- **VIX mean reversion**: Extreme readings tend to normalize

---

## VIX Calculation

### Standard CBOE VIX Formula

```python
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

def calculate_vix(options_data: pd.DataFrame,
                  risk_free_rate: float,
                  days_to_expiry: int) -> float:
    """
    Calculate VIX using CBOE methodology

    VIX = 100 * sqrt(variance * 365 / days_to_expiry)

    Parameters:
    -----------
    options_data : DataFrame with columns:
        - strike: Strike price
        - call_price: Call option mid price
        - put_price: Put option mid price
        - type: 'call' or 'put'
    risk_free_rate : Annual risk-free rate
    days_to_expiry : Days until expiration

    Returns:
    --------
    VIX value (annualized volatility as percentage)
    """
    # Time to expiration (in years)
    T = days_to_expiry / 365

    # Find forward price (where call - put is minimized)
    options_data['diff'] = abs(options_data['call_price'] - options_data['put_price'])
    F_row = options_data.loc[options_data['diff'].idxmin()]
    K0 = F_row['strike']  # At-the-money strike
    F = K0 + np.exp(risk_free_rate * T) * (F_row['call_price'] - F_row['put_price'])

    # Sort strikes
    strikes = options_data['strike'].sort_values().unique()
    delta_K = np.diff(strikes)
    delta_K = np.append(delta_K, delta_K[-1])  # Extend for last strike

    # Calculate contribution from each option
    variance = 0
    for i, row in options_data.iterrows():
        K = row['strike']

        # Use put for strikes below K0, call for above, average at K0
        if K < K0:
            price = row['put_price']
        elif K > K0:
            price = row['call_price']
        else:
            price = (row['call_price'] + row['put_price']) / 2

        # Find delta_K for this strike
        idx = np.searchsorted(strikes, K)
        dK = delta_K[min(idx, len(delta_K)-1)]

        # Contribution
        contribution = (dK / K**2) * np.exp(risk_free_rate * T) * price
        variance += contribution

    # Adjust for forward price
    variance = (2 / T) * variance - (1 / T) * ((F / K0) - 1)**2

    # VIX
    vix = 100 * np.sqrt(variance * 365 / days_to_expiry)

    return vix
```

### Simplified VIX Proxy (Without Options)

When options data isn't available, use realized volatility as proxy:

```python
def vix_proxy(df: pd.DataFrame,
              window: int = 21,
              annualization: int = 252) -> pd.Series:
    """
    VIX proxy using realized volatility

    Parameters:
    -----------
    df : DataFrame with 'close' column
    window : Lookback for volatility calculation (21 = ~1 month)
    annualization : Trading days per year

    Returns:
    --------
    VIX proxy series (annualized volatility %)
    """
    returns = df['close'].pct_change()

    # Rolling realized volatility
    vol = returns.rolling(window).std() * np.sqrt(annualization)

    # Convert to percentage
    vix_proxy = vol * 100

    return vix_proxy


def vix_proxy_parkinson(df: pd.DataFrame,
                        window: int = 21,
                        annualization: int = 252) -> pd.Series:
    """
    Parkinson volatility estimator (uses high-low range)

    More efficient than close-to-close when intraday data available
    """
    # Parkinson estimator
    hl_ratio = np.log(df['high'] / df['low'])
    parkinson_var = (hl_ratio ** 2) / (4 * np.log(2))

    # Rolling average
    vol = np.sqrt(parkinson_var.rolling(window).mean() * annualization)

    return vol * 100
```

---

## VIX-Based Trading Strategy

### Quantile-Based Signals

```python
class VIXTimingStrategy:
    """
    VIX-based market timing using quantile bands

    Logic:
    - Buy when VIX drops below lower quantile (fear subsiding)
    - Sell when VIX rises above upper quantile (fear extreme)
    """

    def __init__(self,
                 lookback: int = 60,
                 upper_quantile: float = 85,
                 lower_quantile: float = 20):
        """
        Parameters:
        -----------
        lookback : Days for rolling quantile calculation
        upper_quantile : Percentile for upper bound (default 85)
        lower_quantile : Percentile for lower bound (default 20)
        """
        self.lookback = lookback
        self.upper_quantile = upper_quantile
        self.lower_quantile = lower_quantile

    def calculate_bounds(self, vix: pd.Series) -> pd.DataFrame:
        """
        Calculate rolling quantile bounds
        """
        result = pd.DataFrame(index=vix.index)
        result['vix'] = vix

        # Rolling quantiles
        result['upper_bound'] = vix.rolling(self.lookback).quantile(
            self.upper_quantile / 100
        )
        result['lower_bound'] = vix.rolling(self.lookback).quantile(
            self.lower_quantile / 100
        )

        return result

    def generate_signals(self, vix: pd.Series) -> pd.DataFrame:
        """
        Generate trading signals

        Signal logic:
        - Buy (1): VIX crosses below lower bound (fear declining)
        - Sell (0): VIX crosses above upper bound (fear extreme)
        """
        bounds = self.calculate_bounds(vix)

        # Signal generation with hysteresis
        positions = np.zeros(len(vix))

        for i in range(1, len(vix)):
            current_vix = bounds['vix'].iloc[i]
            upper = bounds['upper_bound'].iloc[i]
            lower = bounds['lower_bound'].iloc[i]

            if pd.isna(current_vix) or pd.isna(upper) or pd.isna(lower):
                positions[i] = positions[i-1]
            elif current_vix < lower:
                positions[i] = 1  # Go long (fear low)
            elif current_vix > upper:
                positions[i] = 0  # Exit (fear high)
            else:
                positions[i] = positions[i-1]

        bounds['position'] = positions

        return bounds

    def backtest(self, df: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
        """
        Backtest VIX timing strategy
        """
        signals = self.generate_signals(vix)
        result = signals.copy()

        # Align price data
        result['close'] = df['close'].reindex(vix.index)
        result['returns'] = result['close'].pct_change()

        # Strategy returns
        result['strategy_returns'] = result['position'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns'].fillna(0)).cumprod()
        result['benchmark'] = (1 + result['returns'].fillna(0)).cumprod()

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        benchmark_return = result['benchmark'].iloc[-1] - 1
        sharpe = (result['strategy_returns'].mean() /
                  result['strategy_returns'].std() * np.sqrt(252))
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== VIX Timing Backtest ===")
        print(f"Strategy Return: {total_return:.2%}")
        print(f"Benchmark Return: {benchmark_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return result
```

### VIX Mean Reversion Strategy

```python
def vix_mean_reversion(vix: pd.Series,
                       zscore_window: int = 252,
                       entry_zscore: float = 2.0,
                       exit_zscore: float = 0.5) -> pd.DataFrame:
    """
    VIX mean reversion strategy

    Logic:
    - When VIX is extremely high (z > 2), expect mean reversion down
    - This often coincides with market bottoms (buy signal)
    - When VIX normalizes, exit

    Parameters:
    -----------
    vix : VIX series
    zscore_window : Window for z-score calculation
    entry_zscore : Enter when z-score exceeds this
    exit_zscore : Exit when z-score falls below this

    Returns:
    --------
    DataFrame with signals
    """
    result = pd.DataFrame(index=vix.index)
    result['vix'] = vix

    # Z-score of VIX
    vix_mean = vix.rolling(zscore_window).mean()
    vix_std = vix.rolling(zscore_window).std()
    result['vix_zscore'] = (vix - vix_mean) / vix_std

    # Signal: Buy on extreme fear (contrarian)
    positions = np.zeros(len(vix))

    for i in range(1, len(vix)):
        zscore = result['vix_zscore'].iloc[i]

        if pd.isna(zscore):
            positions[i] = positions[i-1]
        elif zscore > entry_zscore:
            positions[i] = 1  # Buy on extreme fear
        elif zscore < exit_zscore:
            positions[i] = 0  # Exit when fear normalizes
        else:
            positions[i] = positions[i-1]

    result['position'] = positions

    return result
```

---

## SKEW Index

Alongside VIX, the SKEW index measures tail risk (probability of extreme moves):

```python
def skew_index(options_data: pd.DataFrame,
               days_to_expiry: int) -> float:
    """
    Calculate SKEW index from options

    SKEW measures the probability of outlier returns
    - SKEW = 100: Normal distribution
    - SKEW > 100: Fat tails (crash risk)
    - SKEW < 100: Thin tails

    Higher SKEW = higher perceived tail risk
    """
    # Simplified SKEW calculation
    # Full implementation requires third moment of option-implied distribution

    # Use put/call price ratio as proxy
    puts = options_data[options_data['type'] == 'put']['price'].mean()
    calls = options_data[options_data['type'] == 'call']['price'].mean()

    # Put/call ratio as fear indicator
    pc_ratio = puts / calls

    # Transform to SKEW-like scale
    skew_proxy = 100 + 10 * np.log(pc_ratio)

    return skew_proxy
```

---

## Adapting for Futures

### VIX for Futures Markets

Futures have their own volatility indices (VX for ES, GVZ for gold, OVX for oil):

```python
def futures_vix_timing(df: pd.DataFrame,
                       vix_series: pd.Series,
                       lookback: int = 60,
                       entry_percentile: float = 80,
                       exit_percentile: float = 40) -> pd.DataFrame:
    """
    VIX-based futures timing

    For futures, high VIX can mean:
    - Good time to sell premium (options)
    - Potential mean reversion opportunity
    - Increased stop distances needed

    Parameters:
    -----------
    df : Futures OHLCV data
    vix_series : Corresponding VIX for the market
    lookback : Rolling window for percentile
    entry_percentile : Enter contrarian when above this
    exit_percentile : Exit when falls below this

    Returns:
    --------
    DataFrame with signals
    """
    result = df.copy()
    result['vix'] = vix_series

    # Rolling percentile
    result['vix_pct'] = vix_series.rolling(lookback).rank(pct=True) * 100

    # Contrarian signal (buy fear)
    result['signal'] = np.where(
        result['vix_pct'] > entry_percentile, 1,
        np.where(result['vix_pct'] < exit_percentile, 0, np.nan)
    )
    result['signal'] = result['signal'].ffill()

    return result
```

### Term Structure Signal

VIX term structure (contango/backwardation) provides additional signal:

```python
def vix_term_structure_signal(vix_spot: pd.Series,
                              vix_1m: pd.Series,
                              vix_3m: pd.Series) -> pd.DataFrame:
    """
    VIX term structure analysis

    Contango (VIX_spot < VIX_1m < VIX_3m): Normal, bullish
    Backwardation (VIX_spot > VIX_1m > VIX_3m): Fear, may signal bottom

    Parameters:
    -----------
    vix_spot : Spot VIX
    vix_1m : 1-month VIX futures
    vix_3m : 3-month VIX futures

    Returns:
    --------
    DataFrame with term structure signals
    """
    result = pd.DataFrame({
        'vix_spot': vix_spot,
        'vix_1m': vix_1m,
        'vix_3m': vix_3m
    })

    # Contango/backwardation indicator
    result['front_spread'] = vix_1m - vix_spot
    result['back_spread'] = vix_3m - vix_1m

    # Regime classification
    result['regime'] = np.where(
        (result['front_spread'] > 0) & (result['back_spread'] > 0),
        'contango',
        np.where(
            (result['front_spread'] < 0) & (result['back_spread'] < 0),
            'backwardation',
            'mixed'
        )
    )

    # Signal
    result['signal'] = np.where(
        result['regime'] == 'backwardation', 1,  # Buy on extreme fear
        np.where(result['regime'] == 'contango', 0, np.nan)
    )
    result['signal'] = result['signal'].ffill()

    return result
```

---

## Recommended Parameters

### Equity Indices

| Parameter | Value | Notes |
|-----------|-------|-------|
| Lookback | 60 days | ~3 months |
| Upper percentile | 85% | Extreme fear |
| Lower percentile | 20% | Low fear |

### Futures Markets

| Index | VIX Product | Timing Sensitivity |
|-------|-------------|-------------------|
| ES/MES | VIX | High |
| NQ/MNQ | VXN | High |
| GC/MGC | GVZ | Medium |
| CL/MCL | OVX | High |

---

## Key Findings from Research

1. **Low VIX percentile (< 20%)**: Strong positive forward returns
2. **High VIX percentile (> 85%)**: Crowding effect, negative returns
3. **VIX spikes**: Often coincide with market bottoms
4. **Term structure**: Backwardation signals fear extreme

---

## References

1. CBOE - "VIX White Paper" (Official methodology)

2. Northeast Securities (2018) - "Market Volatility Risk Measurement: VIX and SKEW Construction and Application"

3. Whaley, R. (2000) - "The Investor Fear Gauge"
