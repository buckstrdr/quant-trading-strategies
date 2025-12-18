# Volume-Price Resonance Timing

## Overview

**Source:** Chinese quantitative research ("Volume Secrets" series)
**Original Application:** A-Share index and sector rotation timing
**Adaptation:** Futures momentum confirmation

Volume-Price Resonance combines price momentum with volume momentum to identify periods when both are aligned - signaling strong trend continuation potential.

---

## Core Concept

### The Intuition

- **Price momentum alone**: Can be noisy, prone to false signals
- **Volume momentum alone**: Direction unclear
- **Combined (resonance)**: When both price AND volume are expanding together, the trend is strong and likely to continue

### Key Insight

```
Resonance = Price Energy × Volume Energy

Where:
- Price Energy = BMA_today / BMA_(today-N)  [Price trend strength]
- Volume Energy = AMA_short / AMA_long      [Volume expansion]
```

When resonance is high, buyers/sellers are committed with both capital AND conviction.

---

## Implementation

### Basic Volume-Price Resonance

```python
import numpy as np
import pandas as pd

def volume_price_resonance(df: pd.DataFrame,
                           price_ma_window: int = 50,
                           price_lookback: int = 3,
                           volume_short_window: int = 5,
                           volume_long_window: int = 100) -> pd.DataFrame:
    """
    Calculate Volume-Price Resonance Indicator

    Parameters:
    -----------
    df : DataFrame with 'close' and 'volume' columns
    price_ma_window : MA period for price smoothing (BMA)
    price_lookback : Days to compare for price energy
    volume_short_window : Short MA for volume (typically 5)
    volume_long_window : Long MA for volume (typically 100)

    Returns:
    --------
    DataFrame with resonance indicator and components
    """
    result = df.copy()

    # Price Moving Average (BMA)
    result['bma'] = df['close'].rolling(price_ma_window).mean()

    # Volume Moving Average (AMA)
    result['ama_short'] = df['volume'].rolling(volume_short_window).mean()
    result['ama_long'] = df['volume'].rolling(volume_long_window).mean()

    # Price Energy: Current BMA / BMA N days ago
    result['price_energy'] = result['bma'] / result['bma'].shift(price_lookback)

    # Volume Energy: Short AMA / Long AMA
    result['volume_energy'] = result['ama_short'] / result['ama_long']

    # Resonance = Price Energy × Volume Energy
    result['resonance'] = result['price_energy'] * result['volume_energy']

    return result


def resonance_signal(resonance_df: pd.DataFrame,
                     threshold: float = 1.125) -> pd.Series:
    """
    Generate trading signals from resonance

    Long when resonance > threshold
    Flat when resonance <= threshold
    """
    signal = np.where(resonance_df['resonance'] > threshold, 1, 0)
    return pd.Series(signal, index=resonance_df.index, name='signal')
```

### Market Regime-Adjusted Resonance

```python
def regime_adjusted_resonance(df: pd.DataFrame,
                              fast_ma: int = 5,
                              slow_ma: int = 90,
                              bull_threshold: float = 1.125,
                              bear_threshold: float = 1.275) -> pd.DataFrame:
    """
    Resonance with different thresholds for bull/bear markets

    Logic:
    - Bull market (fast MA > slow MA): Use lower threshold (easier entry)
    - Bear market (fast MA < slow MA): Use higher threshold (harder entry)

    Parameters:
    -----------
    df : DataFrame with resonance already calculated
    fast_ma : Fast MA period for regime detection
    slow_ma : Slow MA period for regime detection
    bull_threshold : Entry threshold in bull market
    bear_threshold : Entry threshold in bear market

    Returns:
    --------
    DataFrame with regime-adjusted signals
    """
    result = df.copy()

    # Regime detection
    result['fast_ma'] = df['close'].rolling(fast_ma).mean()
    result['slow_ma'] = df['close'].rolling(slow_ma).mean()
    result['is_bull'] = result['fast_ma'] > result['slow_ma']

    # Dynamic threshold based on regime
    result['threshold'] = np.where(
        result['is_bull'],
        bull_threshold,
        bear_threshold
    )

    # Signal with regime-adjusted threshold
    result['signal'] = np.where(
        result['resonance'] > result['threshold'], 1, 0
    )

    return result
```

---

## Complete Trading System

```python
class VolumePriceResonanceSystem:
    """
    Volume-Price Resonance Trading System

    Combines price momentum with volume momentum
    for trend confirmation signals
    """

    def __init__(self,
                 price_ma_window: int = 50,
                 price_lookback: int = 3,
                 volume_short: int = 5,
                 volume_long: int = 100,
                 regime_fast: int = 5,
                 regime_slow: int = 90,
                 bull_threshold: float = 1.125,
                 bear_threshold: float = 1.275,
                 use_regime: bool = True):
        """
        Parameters:
        -----------
        price_ma_window : BMA window for price smoothing
        price_lookback : Days to compare for price energy
        volume_short : Short-term volume MA
        volume_long : Long-term volume MA
        regime_fast : Fast MA for bull/bear detection
        regime_slow : Slow MA for bull/bear detection
        bull_threshold : Entry threshold in bull market
        bear_threshold : Entry threshold in bear market
        use_regime : Whether to use regime-adjusted thresholds
        """
        self.price_ma_window = price_ma_window
        self.price_lookback = price_lookback
        self.volume_short = volume_short
        self.volume_long = volume_long
        self.regime_fast = regime_fast
        self.regime_slow = regime_slow
        self.bull_threshold = bull_threshold
        self.bear_threshold = bear_threshold
        self.use_regime = use_regime

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all resonance indicators
        """
        result = volume_price_resonance(
            df,
            price_ma_window=self.price_ma_window,
            price_lookback=self.price_lookback,
            volume_short_window=self.volume_short,
            volume_long_window=self.volume_long
        )

        if self.use_regime:
            result = regime_adjusted_resonance(
                result,
                fast_ma=self.regime_fast,
                slow_ma=self.regime_slow,
                bull_threshold=self.bull_threshold,
                bear_threshold=self.bear_threshold
            )
        else:
            result['signal'] = np.where(
                result['resonance'] > self.bull_threshold, 1, 0
            )

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run backtest
        """
        result = self.calculate_indicators(df)

        # Calculate returns
        result['returns'] = df['close'].pct_change()
        result['strategy_returns'] = result['signal'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns'].fillna(0)).cumprod()
        result['benchmark'] = (1 + result['returns'].fillna(0)).cumprod()

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        benchmark_return = result['benchmark'].iloc[-1] - 1
        sharpe = (result['strategy_returns'].mean() /
                  result['strategy_returns'].std() * np.sqrt(252))
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        # Trade statistics
        position_changes = result['signal'].diff().fillna(0)
        num_trades = (position_changes != 0).sum() // 2  # Round trips

        print(f"=== Volume-Price Resonance Backtest ===")
        print(f"Strategy Return: {total_return:.2%}")
        print(f"Benchmark Return: {benchmark_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")
        print(f"Number of Trades: {num_trades}")

        return result
```

---

## Sector Rotation Application

```python
def sector_resonance_ranking(sector_data: dict,
                             top_n: int = 3,
                             **resonance_params) -> pd.DataFrame:
    """
    Rank sectors by resonance for rotation strategy

    Parameters:
    -----------
    sector_data : Dict of {sector_name: DataFrame}
    top_n : Number of top sectors to select
    resonance_params : Parameters for resonance calculation

    Returns:
    --------
    DataFrame with sector rankings over time
    """
    resonance_scores = {}

    for sector, df in sector_data.items():
        res = volume_price_resonance(df, **resonance_params)
        resonance_scores[sector] = res['resonance']

    # Combine into DataFrame
    scores_df = pd.DataFrame(resonance_scores)

    # Rank each period
    rankings = scores_df.rank(axis=1, ascending=False)

    # Top N sectors each period
    top_sectors = rankings.apply(
        lambda x: list(x[x <= top_n].index), axis=1
    )

    return pd.DataFrame({
        'scores': [scores_df.loc[idx].to_dict() for idx in scores_df.index],
        'rankings': [rankings.loc[idx].to_dict() for idx in rankings.index],
        'top_sectors': top_sectors
    }, index=scores_df.index)
```

---

## Adapting for Futures

### Key Modifications

1. **Volume differences**: Futures volume includes contracts rolled
2. **Continuous contracts**: Need to adjust for rolls
3. **Bidirectional**: Can go short on negative resonance
4. **Intraday**: Works on shorter timeframes

### Futures Implementation

```python
def futures_resonance(df: pd.DataFrame,
                      price_ma: int = 20,
                      price_lookback: int = 3,
                      volume_short: int = 5,
                      volume_long: int = 50,
                      long_threshold: float = 1.10,
                      short_threshold: float = 0.90) -> pd.DataFrame:
    """
    Volume-Price Resonance adapted for futures

    Includes:
    - Bidirectional signals (long and short)
    - Adjusted parameters for faster markets
    - Volume normalization for contract changes

    Parameters:
    -----------
    df : DataFrame with OHLCV data
    price_ma : Shorter MA for futures
    price_lookback : Days for price energy
    volume_short : Short volume window
    volume_long : Long volume window (shorter than equities)
    long_threshold : Go long above this
    short_threshold : Go short below this

    Returns:
    --------
    DataFrame with resonance and bidirectional signals
    """
    result = df.copy()

    # Price component
    result['price_ma'] = df['close'].rolling(price_ma).mean()
    result['price_energy'] = result['price_ma'] / result['price_ma'].shift(price_lookback)

    # Volume component (normalized by recent average to handle contract rolls)
    result['vol_normalized'] = df['volume'] / df['volume'].rolling(volume_long).mean()
    result['volume_energy'] = df['volume'].rolling(volume_short).mean() / \
                               df['volume'].rolling(volume_long).mean()

    # Resonance
    result['resonance'] = result['price_energy'] * result['volume_energy']

    # Bidirectional signals
    result['signal'] = np.where(
        result['resonance'] > long_threshold, 1,
        np.where(result['resonance'] < short_threshold, -1, 0)
    )

    # Alternative: Continuous signal based on resonance direction
    result['continuous_signal'] = np.where(
        result['price_energy'] > 1, 1,
        np.where(result['price_energy'] < 1, -1, 0)
    ) * result['volume_energy']  # Scale by volume momentum

    return result
```

---

## Recommended Parameters

### Equities (Daily)

| Parameter | Value | Notes |
|-----------|-------|-------|
| price_ma_window | 50 | BMA smoothing |
| price_lookback | 3 | Days to compare |
| volume_short | 5 | Short-term volume |
| volume_long | 100 | Long-term volume |
| bull_threshold | 1.125 | Entry in bull market |
| bear_threshold | 1.275 | Entry in bear market |

### Futures (Daily)

| Instrument | price_ma | vol_long | long_threshold |
|------------|----------|----------|----------------|
| ES/MES | 20 | 50 | 1.08 |
| NQ/MNQ | 15 | 40 | 1.10 |
| GC/MGC | 25 | 60 | 1.06 |
| CL/MCL | 20 | 50 | 1.08 |

### Futures (Hourly)

| Instrument | price_ma | vol_long | long_threshold |
|------------|----------|----------|----------------|
| ES/MES | 10 | 30 | 1.05 |
| NQ/MNQ | 8 | 25 | 1.06 |
| GC/MGC | 12 | 35 | 1.04 |
| CL/MCL | 10 | 30 | 1.05 |

---

## Signal Interpretation

| Resonance | Price Energy | Volume Energy | Interpretation |
|-----------|--------------|---------------|----------------|
| **High** (>1.1) | Rising | Expanding | Strong uptrend, buy |
| **Normal** (~1.0) | Flat | Normal | Range-bound, wait |
| **Low** (<0.9) | Falling | Contracting | Weak, potential reversal |
| **Divergent** | Rising | Contracting | Weak rally, caution |
| **Divergent** | Falling | Expanding | Capitulation, watch for bottom |

---

## Combining with Other Indicators

```python
def resonance_with_trend_filter(df: pd.DataFrame,
                                trend_ma: int = 50) -> pd.DataFrame:
    """
    Combine resonance with trend filter

    Only take long signals when above trend MA
    Only take short signals when below trend MA
    """
    result = futures_resonance(df)

    # Trend filter
    result['trend_ma'] = df['close'].rolling(trend_ma).mean()
    result['above_trend'] = df['close'] > result['trend_ma']

    # Filtered signals
    result['filtered_signal'] = np.where(
        (result['signal'] == 1) & result['above_trend'], 1,
        np.where(
            (result['signal'] == -1) & ~result['above_trend'], -1, 0
        )
    )

    return result
```

---

## Advantages

1. **Dual confirmation**: Both price AND volume must confirm
2. **Trend quality**: High resonance = quality trend
3. **Regime awareness**: Different thresholds for different markets
4. **Sector rotation**: Can rank multiple instruments

## Limitations

1. **Volume data quality**: Futures volume can be noisy
2. **Lagging**: Based on moving averages
3. **Parameter sensitive**: Many parameters to tune
4. **False signals**: Can still generate whipsaws in choppy markets

---

## References

1. "Volume Secrets" Research Series - Chinese quantitative research

2. Granville, J. - "On Balance Volume" (foundational volume work)

3. Chaikin Money Flow - Related volume-price indicators

4. Force Index - Elder's volume-price momentum indicator
