# Smart Money Factor

## Overview

**Source:** Kaiyuan Securities (2020)
**Original Application:** A-Share stock selection
**Adaptation:** Futures order flow analysis

The Smart Money Factor identifies when informed traders (institutions, hedge funds) are accumulating or distributing positions based on the relationship between price movements and volume patterns.

---

## Core Concept

### The Intuition

**Smart money** trades differently from retail:
- They accumulate gradually (hide their orders)
- Large volume with small price impact = smart money accumulating
- Small volume with large price impact = retail chasing

### Key Metric: Price-Volume Divergence

```
Smart Money Indicator = Volume / |Price Change|

High SMI = Large volume, small price change = Accumulation
Low SMI  = Small volume, large price change = Distribution/Retail
```

---

## Implementation

### Basic Smart Money Indicator

```python
import numpy as np
import pandas as pd

def smart_money_indicator(df: pd.DataFrame, lookback: int = 20) -> pd.Series:
    """
    Basic Smart Money Indicator

    SMI = Volume / |Price Change|

    High SMI suggests institutional accumulation
    Low SMI suggests retail-driven moves
    """
    price_change = df['close'].diff().abs()
    volume = df['volume']

    # Avoid division by zero
    price_change = price_change.replace(0, np.nan)

    smi = volume / price_change

    # Normalize over lookback
    smi_norm = (smi - smi.rolling(lookback).mean()) / smi.rolling(lookback).std()

    return smi_norm
```

### Smart Money Flow (SMF)

```python
def smart_money_flow(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Smart Money Flow - distinguishes smart vs dumb money volume

    Logic:
    - High volume + Low price change = Smart money (informed)
    - Low volume + High price change = Dumb money (retail chasing)
    """
    result = df.copy()

    # Price change magnitude
    price_change = df['close'].diff().abs()
    price_change_pct = df['close'].pct_change().abs()

    # Volume
    volume = df['volume']

    # Average metrics
    avg_price_change = price_change_pct.rolling(lookback).mean()
    avg_volume = volume.rolling(lookback).mean()

    # Classify each bar
    high_volume = volume > avg_volume
    low_price_change = price_change_pct < avg_price_change

    # Smart money volume: high volume + low price impact
    result['smart_volume'] = np.where(high_volume & low_price_change, volume, 0)

    # Dumb money volume: low volume + high price impact
    result['dumb_volume'] = np.where(~high_volume & ~low_price_change, volume, 0)

    # Cumulative flows
    result['smart_flow'] = result['smart_volume'].cumsum()
    result['dumb_flow'] = result['dumb_volume'].cumsum()

    # Smart money ratio
    total_smart = result['smart_volume'].rolling(lookback).sum()
    total_dumb = result['dumb_volume'].rolling(lookback).sum()
    result['smart_ratio'] = total_smart / (total_smart + total_dumb + 1)

    return result
```

### Smart Money Pressure

```python
def smart_money_pressure(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Smart Money Pressure - directional smart money activity

    Positive pressure = Smart money buying
    Negative pressure = Smart money selling
    """
    result = df.copy()

    # Direction
    direction = np.sign(df['close'].diff())

    # Price efficiency (how much price moved per unit volume)
    price_change = df['close'].diff().abs()
    volume = df['volume']

    # Efficiency: price change / volume (inverted for smart money logic)
    # Low efficiency = smart money (volume absorbed without moving price)
    efficiency = price_change / (volume + 1)

    # Smart money score (inverted efficiency * direction)
    # When efficiency is low and direction is up = smart accumulation
    avg_efficiency = efficiency.rolling(lookback).mean()
    smart_score = (avg_efficiency / efficiency) * direction

    result['smart_pressure'] = smart_score.rolling(lookback).mean()

    # Normalize
    result['smart_pressure_z'] = (
        (result['smart_pressure'] - result['smart_pressure'].rolling(100).mean()) /
        result['smart_pressure'].rolling(100).std()
    )

    return result
```

---

## Smart Money Factor v2.0 (Enhanced)

The Kaiyuan research introduced improvements:

### Volume-Weighted Price Efficiency

```python
def smart_money_v2(df: pd.DataFrame,
                   short_window: int = 5,
                   long_window: int = 20) -> pd.DataFrame:
    """
    Smart Money Factor v2.0

    Improvements:
    1. Volume-weighted price efficiency
    2. Multi-timeframe analysis
    3. Momentum adjustment
    """
    result = df.copy()

    # Basic components
    returns = df['close'].pct_change()
    volume = df['volume']
    dollar_volume = df['close'] * df['volume']

    # 1. Volume-Weighted Return Efficiency
    # How efficiently volume translates to returns
    vw_return = (returns * volume).rolling(short_window).sum()
    total_volume = volume.rolling(short_window).sum()
    efficiency = vw_return / (total_volume * returns.abs().rolling(short_window).mean() + 1e-10)

    result['vw_efficiency'] = efficiency

    # 2. Smart Money Accumulation Index
    # Compare short-term vs long-term volume patterns
    short_avg_vol = volume.rolling(short_window).mean()
    long_avg_vol = volume.rolling(long_window).mean()

    # High short-term volume relative to long-term = activity spike
    volume_spike = short_avg_vol / long_avg_vol

    # Price impact during spike
    short_price_range = (df['high'] - df['low']).rolling(short_window).mean()
    long_price_range = (df['high'] - df['low']).rolling(long_window).mean()
    price_compression = long_price_range / (short_price_range + 1e-10)

    # Smart money: high volume spike + low price impact (compression)
    result['sm_accumulation'] = volume_spike * price_compression

    # 3. Direction-adjusted smart money
    momentum = returns.rolling(short_window).mean()
    result['sm_directional'] = result['sm_accumulation'] * np.sign(momentum)

    # 4. Final Smart Money Score (z-scored)
    result['smart_money_v2'] = (
        (result['sm_directional'] - result['sm_directional'].rolling(long_window * 5).mean()) /
        result['sm_directional'].rolling(long_window * 5).std()
    )

    return result
```

### Order Flow Imbalance

```python
def order_flow_imbalance(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Estimate order flow imbalance from OHLCV data

    Approximates buy/sell volume using bar structure
    """
    result = df.copy()

    # Estimate buy/sell volume using close position in range
    # If close near high = more buying, close near low = more selling
    range_size = df['high'] - df['low']
    close_position = (df['close'] - df['low']) / (range_size + 1e-10)

    # Buy volume estimate
    result['buy_volume'] = df['volume'] * close_position

    # Sell volume estimate
    result['sell_volume'] = df['volume'] * (1 - close_position)

    # Order flow imbalance
    result['ofi'] = result['buy_volume'] - result['sell_volume']
    result['ofi_cumulative'] = result['ofi'].cumsum()

    # Normalized OFI
    result['ofi_normalized'] = result['ofi'].rolling(lookback).sum() / df['volume'].rolling(lookback).sum()

    # Smart money OFI (weighted by inverse volatility)
    volatility = returns_volatility(df['close'], lookback)
    result['smart_ofi'] = result['ofi'] / (volatility + 0.001)

    return result


def returns_volatility(prices: pd.Series, window: int) -> pd.Series:
    """Calculate rolling volatility"""
    returns = prices.pct_change()
    return returns.rolling(window).std()
```

---

## Complete Smart Money System

```python
class SmartMoneySystem:
    """
    Smart Money detection and trading system

    Combines multiple smart money indicators to identify
    institutional accumulation/distribution
    """

    def __init__(self,
                 short_window: int = 5,
                 long_window: int = 20,
                 signal_threshold: float = 1.0):
        self.short_window = short_window
        self.long_window = long_window
        self.signal_threshold = signal_threshold

    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all smart money indicators"""
        result = df.copy()

        # Basic metrics
        result['returns'] = df['close'].pct_change()
        result['volume_ma'] = df['volume'].rolling(self.long_window).mean()
        result['volume_ratio'] = df['volume'] / result['volume_ma']

        # 1. Smart Money Indicator
        price_change = df['close'].diff().abs()
        smi = df['volume'] / (price_change + 0.001)
        result['smi'] = (smi - smi.rolling(self.long_window).mean()) / smi.rolling(self.long_window).std()

        # 2. Smart Money Flow
        smf = smart_money_flow(df, self.long_window)
        result['smart_ratio'] = smf['smart_ratio']

        # 3. Smart Money Pressure
        smp = smart_money_pressure(df, self.long_window)
        result['smart_pressure'] = smp['smart_pressure_z']

        # 4. Smart Money v2
        smv2 = smart_money_v2(df, self.short_window, self.long_window)
        result['smart_money_v2'] = smv2['smart_money_v2']

        # 5. Order Flow Imbalance
        ofi = order_flow_imbalance(df, self.long_window)
        result['ofi_normalized'] = ofi['ofi_normalized']

        # Composite Smart Money Score
        result['sm_composite'] = (
            result['smi'].fillna(0) * 0.2 +
            result['smart_ratio'].fillna(0.5) * 0.2 +
            result['smart_pressure'].fillna(0) * 0.2 +
            result['smart_money_v2'].fillna(0) * 0.2 +
            result['ofi_normalized'].fillna(0) * 0.2
        )

        # Z-score composite
        result['sm_score'] = (
            (result['sm_composite'] - result['sm_composite'].rolling(100).mean()) /
            result['sm_composite'].rolling(100).std()
        )

        # Generate signals
        result['signal'] = np.where(
            result['sm_score'] > self.signal_threshold, 1,
            np.where(result['sm_score'] < -self.signal_threshold, -1, 0)
        )

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run backtest"""
        result = self.fit(df)

        result['strategy_returns'] = result['signal'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns']).cumprod()

        total_return = result['cumulative'].iloc[-1] - 1
        sharpe = result['strategy_returns'].mean() / result['strategy_returns'].std() * np.sqrt(252)
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== Smart Money Backtest ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return result
```

---

## Adapting for Futures

### Key Differences

| Aspect | Equities | Futures |
|--------|----------|---------|
| Volume data | Trade volume | Contract volume |
| Dollar volume | Price × Shares | Price × Contracts × Multiplier |
| Smart money | Institutions | Large specs, commercials |
| Time horizon | Days to weeks | Hours to days |

### Futures-Specific Adjustments

```python
def futures_smart_money(df: pd.DataFrame,
                        contract_multiplier: float = 50.0,
                        lookback: int = 20) -> pd.DataFrame:
    """
    Smart Money indicators adjusted for futures

    Parameters:
    -----------
    contract_multiplier : Dollar value per point (e.g., 50 for ES)
    """
    result = df.copy()

    # Dollar volume
    result['dollar_volume'] = df['close'] * df['volume'] * contract_multiplier

    # True Range for volatility context
    result['tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        )
    )
    result['atr'] = result['tr'].rolling(lookback).mean()

    # Volume normalized by ATR (dollar volume per unit of volatility)
    result['vol_per_atr'] = result['dollar_volume'] / (result['atr'] * contract_multiplier + 1)

    # Smart money score: high volume absorption without price movement
    result['price_efficiency'] = result['tr'] / (df['volume'] + 1)
    result['sm_futures'] = 1 / (result['price_efficiency'] + 0.001)

    # Normalize
    result['sm_futures_z'] = (
        (result['sm_futures'] - result['sm_futures'].rolling(lookback * 5).mean()) /
        result['sm_futures'].rolling(lookback * 5).std()
    )

    # Directional
    momentum = df['close'].diff(lookback)
    result['sm_directional'] = result['sm_futures_z'] * np.sign(momentum)

    return result
```

---

## Using COT Data (Futures Specific)

For futures, you can enhance smart money analysis with **Commitment of Traders** data:

```python
def cot_smart_money(df: pd.DataFrame, cot_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine price/volume smart money with COT positioning

    cot_df should have:
    - commercial_long, commercial_short
    - large_spec_long, large_spec_short
    - small_spec_long, small_spec_short
    """
    result = df.copy()

    # Merge COT data (typically weekly, need to forward-fill)
    result = result.join(cot_df, how='left')
    result = result.ffill()

    # Commercial hedger positioning (often contrarian indicator)
    result['commercial_net'] = result['commercial_long'] - result['commercial_short']

    # Large speculator positioning (trend followers)
    result['large_spec_net'] = result['large_spec_long'] - result['large_spec_short']

    # Small speculator positioning (retail - often wrong)
    result['small_spec_net'] = result['small_spec_long'] - result['small_spec_short']

    # Smart money = commercials + large specs (fade small specs)
    result['cot_smart'] = result['commercial_net'] + result['large_spec_net']
    result['cot_dumb'] = result['small_spec_net']

    # Normalize
    for col in ['cot_smart', 'cot_dumb']:
        result[f'{col}_z'] = (
            (result[col] - result[col].rolling(52).mean()) /
            result[col].rolling(52).std()
        )

    return result
```

---

## Recommended Parameters

| Instrument | short_window | long_window | threshold |
|------------|--------------|-------------|-----------|
| ES/MES | 5 | 20 | 1.0 |
| NQ/MNQ | 5 | 15 | 1.2 |
| GC/MGC | 10 | 30 | 0.8 |
| CL/MCL | 5 | 20 | 1.0 |

---

## References

1. Kaiyuan Securities (2020) - "Market Microstructure Series (3): Smart Money Factor Model Version 2.0"

2. Easley, D. et al. (2012) - "Flow Toxicity and Liquidity in a High-Frequency World"

3. Kyle, A. (1985) - "Continuous Auctions and Insider Trading"
