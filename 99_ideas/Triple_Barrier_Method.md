# Triple Barrier Method

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Labeling financial time series for ML
**Adaptation:** Futures position management and ML training labels

The Triple Barrier Method creates labels for supervised learning by defining three exit conditions: **profit target (upper barrier)**, **stop loss (lower barrier)**, and **maximum holding time (vertical barrier)**. Whichever barrier is touched first determines the label.

---

## Core Concept

### The Problem with Fixed-Time Labels

Traditional approaches label returns over fixed periods (e.g., 1-day return). Problems:
- **Ignores path**: A trade that hits +5% then reverses to -2% gets labeled as -2%
- **No risk management**: Doesn't account for stop losses
- **Arbitrary horizon**: Why 1 day? Why not 2 hours or 5 days?

### Triple Barrier Solution

```
Three barriers define trade outcome:

Upper Barrier: Price hits profit target → Label = +1 (win)
Lower Barrier: Price hits stop loss → Label = -1 (loss)
Vertical Barrier: Time expires → Label = sign(return)

First barrier touched determines the label.
```

### Visual Representation

```
Price
  ^
  |     Upper Barrier (Profit Target)
  |  ═══════════════════════════════════╗
  |                      ╱              ║
  |           Price ────╱               ║ Vertical
  |          Path      ╲                ║ Barrier
  |                     ╲───────────────╢ (Time Limit)
  |  ═══════════════════════════════════╝
  |     Lower Barrier (Stop Loss)
  |
  └─────────────────────────────────────────> Time
        Entry                        Max Hold
```

---

## Implementation

### Basic Triple Barrier

```python
import numpy as np
import pandas as pd
from typing import Tuple, Optional

def get_daily_volatility(close: pd.Series,
                         span: int = 100) -> pd.Series:
    """
    Compute daily volatility using exponential moving average

    Used to set dynamic barrier widths
    """
    df0 = close.index.searchsorted(close.index - pd.Timedelta(days=1))
    df0 = df0[df0 > 0]
    df0 = pd.Series(
        close.index[df0 - 1],
        index=close.index[close.shape[0] - df0.shape[0]:]
    )
    df0 = close.loc[df0.index] / close.loc[df0.values].values - 1
    df0 = df0.ewm(span=span).std()
    return df0


def get_vertical_barriers(close: pd.Series,
                          t_events: pd.DatetimeIndex,
                          num_days: int) -> pd.Series:
    """
    Get vertical barrier timestamps (maximum holding period)

    Parameters:
    -----------
    close : Price series
    t_events : Entry timestamps
    num_days : Maximum holding period in days

    Returns:
    --------
    Series mapping entry time to vertical barrier time
    """
    t1 = close.index.searchsorted(t_events + pd.Timedelta(days=num_days))
    t1 = t1[t1 < close.shape[0]]
    t1 = pd.Series(
        close.index[t1],
        index=t_events[:t1.shape[0]]
    )
    return t1


def apply_triple_barrier(close: pd.Series,
                         events: pd.DataFrame,
                         pt_sl: list,
                         molecule: list) -> pd.DataFrame:
    """
    Apply triple barrier labeling to a subset of events

    Parameters:
    -----------
    close : Price series
    events : DataFrame with columns:
        - t1: Vertical barrier timestamp
        - trgt: Target (in units of volatility)
        - side: Direction (1=long, -1=short)
    pt_sl : [profit_taking, stop_loss] multipliers
    molecule : List of event indices to process

    Returns:
    --------
    DataFrame with barrier touch times and returns
    """
    events_ = events.loc[molecule]
    out = events_[['t1']].copy(deep=True)

    if pt_sl[0] > 0:
        pt = pt_sl[0] * events_['trgt']
    else:
        pt = pd.Series(index=events_.index)

    if pt_sl[1] > 0:
        sl = -pt_sl[1] * events_['trgt']
    else:
        sl = pd.Series(index=events_.index)

    for loc, t1 in events_['t1'].fillna(close.index[-1]).items():
        df0 = close[loc:t1]
        df0 = (df0 / close[loc] - 1) * events_.at[loc, 'side']

        # Find first barrier touch
        out.loc[loc, 'sl'] = df0[df0 < sl[loc]].index.min()
        out.loc[loc, 'pt'] = df0[df0 > pt[loc]].index.min()

    return out


def get_events(close: pd.Series,
               t_events: pd.DatetimeIndex,
               pt_sl: list,
               target: pd.Series,
               min_ret: float,
               num_threads: int = 1,
               vertical_barrier_times: pd.Series = None,
               side: pd.Series = None) -> pd.DataFrame:
    """
    Main function to get triple barrier events

    Parameters:
    -----------
    close : Price series
    t_events : Entry signal timestamps
    pt_sl : [profit_taking, stop_loss] multipliers
    target : Target series (usually volatility)
    min_ret : Minimum return threshold
    vertical_barrier_times : Max holding period barriers
    side : Trade direction (+1 long, -1 short)

    Returns:
    --------
    DataFrame with event information
    """
    # Filter targets
    target = target.loc[t_events]
    target = target[target > min_ret]

    # Get vertical barriers
    if vertical_barrier_times is None:
        vertical_barrier_times = pd.Series(pd.NaT, index=t_events)

    # Get side
    if side is None:
        side_ = pd.Series(1., index=target.index)
        pt_sl_ = [pt_sl[0], pt_sl[0]]
    else:
        side_ = side.loc[target.index]
        pt_sl_ = pt_sl[:]

    # Create events DataFrame
    events = pd.concat({
        't1': vertical_barrier_times.loc[target.index],
        'trgt': target,
        'side': side_
    }, axis=1).dropna(subset=['trgt'])

    # Apply triple barrier
    df0 = apply_triple_barrier(
        close, events, pt_sl_, events.index
    )

    events['t1'] = df0.dropna(how='all').min(axis=1)

    if side is None:
        events = events.drop('side', axis=1)

    return events


def get_labels(events: pd.DataFrame,
               close: pd.Series) -> pd.DataFrame:
    """
    Generate labels from triple barrier events

    Returns:
    --------
    DataFrame with:
        - ret: Return from entry to exit
        - bin: Label (-1, 0, +1)
    """
    events_ = events.dropna(subset=['t1'])
    all_dates = events_.index.union(events_['t1'].values)
    all_dates = all_dates.drop_duplicates()

    close_ = close.reindex(all_dates, method='bfill')

    out = pd.DataFrame(index=events_.index)
    out['ret'] = close_.loc[events_['t1'].values].values / \
                 close_.loc[events_.index] - 1

    if 'side' in events_:
        out['ret'] *= events_['side']

    out['bin'] = np.sign(out['ret'])

    # Handle ties (exactly 0 return)
    out.loc[out['ret'] == 0, 'bin'] = 0

    return out
```

### Complete Triple Barrier System

```python
class TripleBarrierLabeler:
    """
    Complete Triple Barrier labeling system

    Creates ML-ready labels from price data
    """

    def __init__(self,
                 profit_taking: float = 1.0,
                 stop_loss: float = 1.0,
                 max_holding_days: int = 5,
                 volatility_span: int = 100,
                 min_return: float = 0.0):
        """
        Parameters:
        -----------
        profit_taking : Profit target in volatility units
        stop_loss : Stop loss in volatility units
        max_holding_days : Maximum holding period
        volatility_span : EMA span for volatility calculation
        min_return : Minimum target return filter
        """
        self.profit_taking = profit_taking
        self.stop_loss = stop_loss
        self.max_holding_days = max_holding_days
        self.volatility_span = volatility_span
        self.min_return = min_return

    def fit(self,
            close: pd.Series,
            entry_signals: pd.DatetimeIndex,
            side: pd.Series = None) -> pd.DataFrame:
        """
        Generate labels for entry signals

        Parameters:
        -----------
        close : Price series
        entry_signals : Timestamps of entry signals
        side : Direction of trades (optional)

        Returns:
        --------
        DataFrame with labels and metadata
        """
        # Calculate volatility for dynamic barriers
        daily_vol = get_daily_volatility(close, self.volatility_span)

        # Get vertical barriers
        vertical_barriers = get_vertical_barriers(
            close, entry_signals, self.max_holding_days
        )

        # Get events
        events = get_events(
            close=close,
            t_events=entry_signals,
            pt_sl=[self.profit_taking, self.stop_loss],
            target=daily_vol,
            min_ret=self.min_return,
            vertical_barrier_times=vertical_barriers,
            side=side
        )

        # Get labels
        labels = get_labels(events, close)

        # Combine
        result = events.join(labels)

        return result

    def get_sample_weights(self,
                           labels: pd.DataFrame,
                           close: pd.Series) -> pd.Series:
        """
        Calculate sample weights based on uniqueness

        Events that overlap less with others get higher weight
        """
        # Concurrent labels
        t1 = labels['t1']

        # Count concurrent events at each timestamp
        concurrent = pd.Series(0, index=close.index)
        for i, (t0, t1_val) in enumerate(zip(labels.index, t1)):
            concurrent.loc[t0:t1_val] += 1

        # Average uniqueness
        uniqueness = pd.Series(index=labels.index)
        for t0, t1_val in zip(labels.index, t1):
            uniqueness[t0] = (1 / concurrent.loc[t0:t1_val]).mean()

        return uniqueness
```

---

## Adapting for Futures

### Key Modifications

| Aspect | Equities | Futures |
|--------|----------|---------|
| Volatility measure | Daily returns std | ATR or realized vol |
| Barrier units | % of price | Points or ticks |
| Holding period | Days | Hours or bars |
| Side | Usually long | Bidirectional |

### Futures Implementation

```python
def futures_triple_barrier(df: pd.DataFrame,
                           entry_times: pd.DatetimeIndex,
                           atr_window: int = 14,
                           pt_atr_mult: float = 2.0,
                           sl_atr_mult: float = 1.0,
                           max_bars: int = 20,
                           side: pd.Series = None) -> pd.DataFrame:
    """
    Triple Barrier adapted for futures trading

    Uses ATR for dynamic barrier sizing

    Parameters:
    -----------
    df : OHLCV DataFrame
    entry_times : Entry signal timestamps
    atr_window : ATR calculation window
    pt_atr_mult : Profit target in ATR multiples
    sl_atr_mult : Stop loss in ATR multiples
    max_bars : Maximum holding period in bars
    side : Trade direction (+1 long, -1 short)

    Returns:
    --------
    DataFrame with labels
    """
    # Calculate ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(atr_window).mean()

    results = []

    for entry_time in entry_times:
        if entry_time not in df.index:
            continue

        entry_idx = df.index.get_loc(entry_time)
        entry_price = df['close'].iloc[entry_idx]
        entry_atr = atr.iloc[entry_idx]

        if pd.isna(entry_atr):
            continue

        # Determine side
        trade_side = side.loc[entry_time] if side is not None else 1

        # Set barriers
        pt_price = entry_price + trade_side * pt_atr_mult * entry_atr
        sl_price = entry_price - trade_side * sl_atr_mult * entry_atr

        # Scan future bars
        exit_time = None
        exit_price = None
        exit_type = None

        end_idx = min(entry_idx + max_bars, len(df))

        for i in range(entry_idx + 1, end_idx):
            bar_high = df['high'].iloc[i]
            bar_low = df['low'].iloc[i]
            bar_close = df['close'].iloc[i]

            # Check profit target
            if trade_side == 1:
                if bar_high >= pt_price:
                    exit_time = df.index[i]
                    exit_price = pt_price
                    exit_type = 'pt'
                    break
                if bar_low <= sl_price:
                    exit_time = df.index[i]
                    exit_price = sl_price
                    exit_type = 'sl'
                    break
            else:  # Short
                if bar_low <= pt_price:
                    exit_time = df.index[i]
                    exit_price = pt_price
                    exit_type = 'pt'
                    break
                if bar_high >= sl_price:
                    exit_time = df.index[i]
                    exit_price = sl_price
                    exit_type = 'sl'
                    break

        # Vertical barrier
        if exit_time is None and end_idx < len(df):
            exit_time = df.index[end_idx - 1]
            exit_price = df['close'].iloc[end_idx - 1]
            exit_type = 'vb'

        if exit_time is not None:
            ret = trade_side * (exit_price / entry_price - 1)
            label = 1 if exit_type == 'pt' else (-1 if exit_type == 'sl' else np.sign(ret))

            results.append({
                'entry_time': entry_time,
                'exit_time': exit_time,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'exit_type': exit_type,
                'side': trade_side,
                'return': ret,
                'label': label,
                'atr': entry_atr
            })

    return pd.DataFrame(results).set_index('entry_time')


def dynamic_barriers(df: pd.DataFrame,
                     volatility_regime: pd.Series) -> Tuple[float, float]:
    """
    Adjust barriers based on volatility regime

    High vol → Wider barriers
    Low vol → Tighter barriers
    """
    vol_percentile = volatility_regime.rank(pct=True).iloc[-1]

    if vol_percentile > 0.8:
        # High volatility - wider barriers
        pt_mult = 3.0
        sl_mult = 1.5
    elif vol_percentile < 0.2:
        # Low volatility - tighter barriers
        pt_mult = 1.5
        sl_mult = 0.75
    else:
        # Normal
        pt_mult = 2.0
        sl_mult = 1.0

    return pt_mult, sl_mult
```

---

## Recommended Parameters

### Equities (Daily)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Profit taking | 1.0-2.0 | In daily vol units |
| Stop loss | 1.0-2.0 | In daily vol units |
| Max holding | 5-10 days | Depends on strategy |
| Vol span | 50-100 | EMA window |

### Futures (Hourly)

| Instrument | PT (ATR) | SL (ATR) | Max Bars |
|------------|----------|----------|----------|
| ES/MES | 2.0 | 1.0 | 20 |
| NQ/MNQ | 2.5 | 1.5 | 15 |
| GC/MGC | 1.5 | 1.0 | 25 |
| CL/MCL | 2.0 | 1.5 | 15 |

### Futures (Daily)

| Instrument | PT (ATR) | SL (ATR) | Max Days |
|------------|----------|----------|----------|
| ES/MES | 2.5 | 1.5 | 5 |
| NQ/MNQ | 3.0 | 2.0 | 4 |
| GC/MGC | 2.0 | 1.0 | 7 |
| CL/MCL | 2.5 | 1.5 | 5 |

---

## Label Statistics

### What to Check

```python
def analyze_labels(labels: pd.DataFrame) -> dict:
    """
    Analyze label distribution and quality
    """
    stats = {
        'total_events': len(labels),
        'positive_labels': (labels['bin'] == 1).sum(),
        'negative_labels': (labels['bin'] == -1).sum(),
        'neutral_labels': (labels['bin'] == 0).sum(),
        'label_ratio': (labels['bin'] == 1).mean(),
        'avg_return': labels['ret'].mean(),
        'avg_positive_return': labels[labels['bin'] == 1]['ret'].mean(),
        'avg_negative_return': labels[labels['bin'] == -1]['ret'].mean(),
        'avg_holding_period': (labels['t1'] - labels.index).mean()
    }

    return stats
```

### Balanced vs Imbalanced

- **Balanced labels (45-55% positive)**: Good for ML training
- **Highly imbalanced**: Adjust barrier sizes or use class weights

---

## Advantages

1. **Realistic**: Matches actual trading with PT/SL/time limits
2. **Path-dependent**: Labels reflect the trading journey
3. **Dynamic**: Barriers adjust to volatility
4. **ML-ready**: Creates clean labels for supervised learning
5. **Risk-aware**: Stop loss is built into the labeling

## Limitations

1. **Lookahead**: Requires future prices (not for live trading)
2. **Parameter sensitivity**: Results depend on barrier choices
3. **Computation**: More complex than simple returns
4. **Overlap**: Events can have significant time overlap

---

## Integration with ML

```python
def prepare_ml_dataset(df: pd.DataFrame,
                       features: pd.DataFrame,
                       labels: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare dataset for ML model training

    Aligns features with triple barrier labels
    """
    # Get common indices
    common_idx = features.index.intersection(labels.index)

    X = features.loc[common_idx]
    y = labels.loc[common_idx, 'bin']

    # Drop NaN
    valid_idx = ~(X.isna().any(axis=1) | y.isna())

    return X[valid_idx], y[valid_idx]
```

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 3

2. mlfinlab library - Open-source implementation

3. Hudson & Thames Research - "Triple Barrier Method: A Guide"

4. Lopez de Prado lectures - Cornell Financial Engineering
