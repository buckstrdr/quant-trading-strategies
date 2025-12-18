# CUSUM Filters (Event-Based Sampling)

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Event-based sampling for ML features
**Adaptation:** Futures entry signal generation and regime detection

CUSUM (Cumulative Sum) Filters replace time-based sampling with **event-based sampling**. Instead of sampling at fixed intervals (every hour), sample when something meaningful happens (price moves significantly). This creates better ML training data.

---

## Core Concept

### The Problem with Time-Based Sampling

```
Time bars (e.g., 1-hour bars) have problems:
- Unequal information: Busy hours ≠ quiet hours
- Oversampling noise: Many bars with no real information
- Serial correlation: Adjacent bars are highly correlated
- Poor ML training: Lots of redundant, low-information samples

Result: ML model trained on noise, not signal
```

### CUSUM Solution

```
Event-based sampling:
- Sample when cumulative deviation exceeds threshold
- Busy periods → more samples (more information)
- Quiet periods → fewer samples (less noise)

CUSUM detects "structural breaks" in the price process:
S_t = max(0, S_{t-1} + y_t - E[y_t])

Sample when S_t > h (threshold)
```

### Visual Comparison

```
Time-Based:        |----|----|----|----|----|----|
Price:           _____/`````\____/````````\___
                    ↑    ↑    ↑    ↑    ↑    ↑
                 Samples at fixed intervals (lots of flat periods)

Event-Based:       |      |    |          |
Price:           _____/`````\____/````````\___
                      ↑    ↑              ↑
                 Samples only when price moves significantly
```

---

## Implementation

### Basic CUSUM Filter

```python
import numpy as np
import pandas as pd
from typing import Tuple

def get_daily_volatility(close: pd.Series, span: int = 100) -> pd.Series:
    """
    Estimate daily volatility using exponential moving standard deviation
    """
    returns = close.pct_change()
    return returns.ewm(span=span).std()


def cusum_filter(returns: pd.Series,
                 threshold: float) -> pd.DatetimeIndex:
    """
    Basic CUSUM filter for event detection

    Detects when cumulative returns exceed threshold

    Parameters:
    -----------
    returns : Return series
    threshold : CUSUM threshold (in return units)

    Returns:
    --------
    DatetimeIndex of event times
    """
    events = []
    s_pos = 0  # Positive CUSUM
    s_neg = 0  # Negative CUSUM

    for t, r in returns.items():
        s_pos = max(0, s_pos + r)
        s_neg = min(0, s_neg + r)

        if s_pos > threshold:
            events.append(t)
            s_pos = 0  # Reset

        if s_neg < -threshold:
            events.append(t)
            s_neg = 0  # Reset

    return pd.DatetimeIndex(events)


def symmetric_cusum_filter(close: pd.Series,
                           threshold: float = None,
                           volatility_span: int = 100) -> pd.DatetimeIndex:
    """
    Symmetric CUSUM with dynamic threshold based on volatility

    Parameters:
    -----------
    close : Price series
    threshold : Fixed threshold (or None for dynamic)
    volatility_span : Span for volatility estimation

    Returns:
    --------
    Event timestamps
    """
    # Calculate returns
    returns = close.pct_change()

    # Dynamic threshold based on volatility
    if threshold is None:
        volatility = get_daily_volatility(close, volatility_span)
        threshold_series = volatility * 2  # 2 standard deviations
    else:
        threshold_series = pd.Series(threshold, index=close.index)

    events = []
    s_pos = 0
    s_neg = 0

    for i in range(1, len(returns)):
        t = returns.index[i]
        r = returns.iloc[i]
        h = threshold_series.iloc[i]

        if pd.isna(r) or pd.isna(h):
            continue

        s_pos = max(0, s_pos + r)
        s_neg = min(0, s_neg + r)

        if s_pos > h:
            events.append(t)
            s_pos = 0

        if s_neg < -h:
            events.append(t)
            s_neg = 0

    return pd.DatetimeIndex(events)
```

### Advanced CUSUM Variants

```python
def cusum_filter_with_drift(returns: pd.Series,
                             threshold: float,
                             drift: float = 0) -> pd.DatetimeIndex:
    """
    CUSUM with drift adjustment

    Accounts for expected return (drift)

    S_t = max(0, S_{t-1} + y_t - drift)

    Parameters:
    -----------
    returns : Return series
    threshold : CUSUM threshold
    drift : Expected return per period

    Returns:
    --------
    Event timestamps
    """
    events = []
    s_pos = 0
    s_neg = 0

    for t, r in returns.items():
        # Subtract drift from returns
        adjusted_r = r - drift

        s_pos = max(0, s_pos + adjusted_r)
        s_neg = min(0, s_neg + adjusted_r)

        if s_pos > threshold:
            events.append((t, 'up'))
            s_pos = 0

        if s_neg < -threshold:
            events.append((t, 'down'))
            s_neg = 0

    return pd.DataFrame(events, columns=['time', 'direction']).set_index('time')


def exponential_cusum(returns: pd.Series,
                      threshold: float,
                      decay: float = 0.95) -> pd.DatetimeIndex:
    """
    Exponential CUSUM - older observations decay

    More responsive to recent changes

    Parameters:
    -----------
    returns : Return series
    threshold : CUSUM threshold
    decay : Exponential decay factor (0 < decay < 1)

    Returns:
    --------
    Event timestamps
    """
    events = []
    s_pos = 0
    s_neg = 0

    for t, r in returns.items():
        # Apply decay to previous CUSUM
        s_pos = decay * s_pos + max(0, r)
        s_neg = decay * s_neg + min(0, r)

        if s_pos > threshold:
            events.append(t)
            s_pos = 0

        if s_neg < -threshold:
            events.append(t)
            s_neg = 0

    return pd.DatetimeIndex(events)
```

### Complete CUSUM Sampling System

```python
class CUSUMSampler:
    """
    Complete CUSUM-based sampling system

    Creates event-based samples from price data
    """

    def __init__(self,
                 threshold_mult: float = 2.0,
                 volatility_span: int = 100,
                 min_event_gap: int = 1,
                 use_drift: bool = False):
        """
        Parameters:
        -----------
        threshold_mult : Threshold as multiple of volatility
        volatility_span : EMA span for volatility estimation
        min_event_gap : Minimum bars between events
        use_drift : Whether to subtract expected return
        """
        self.threshold_mult = threshold_mult
        self.volatility_span = volatility_span
        self.min_event_gap = min_event_gap
        self.use_drift = use_drift

    def get_events(self, close: pd.Series) -> pd.DataFrame:
        """
        Get CUSUM events from price series

        Returns DataFrame with event times and directions
        """
        returns = close.pct_change()
        volatility = get_daily_volatility(close, self.volatility_span)

        # Dynamic threshold
        threshold = volatility * self.threshold_mult

        # Drift (rolling mean return)
        drift = returns.rolling(self.volatility_span).mean() if self.use_drift else 0

        events = []
        s_pos = 0
        s_neg = 0
        last_event_idx = -self.min_event_gap

        for i in range(1, len(returns)):
            t = returns.index[i]
            r = returns.iloc[i]
            h = threshold.iloc[i]
            d = drift.iloc[i] if self.use_drift else 0

            if pd.isna(r) or pd.isna(h):
                continue

            # Adjusted return
            adj_r = r - d

            s_pos = max(0, s_pos + adj_r)
            s_neg = min(0, s_neg + adj_r)

            # Check for events with minimum gap
            if i - last_event_idx >= self.min_event_gap:
                if s_pos > h:
                    events.append({
                        'time': t,
                        'direction': 1,
                        'cusum_value': s_pos,
                        'threshold': h,
                        'price': close.iloc[i]
                    })
                    s_pos = 0
                    last_event_idx = i

                elif s_neg < -h:
                    events.append({
                        'time': t,
                        'direction': -1,
                        'cusum_value': abs(s_neg),
                        'threshold': h,
                        'price': close.iloc[i]
                    })
                    s_neg = 0
                    last_event_idx = i

        return pd.DataFrame(events).set_index('time')

    def sample_features(self,
                        df: pd.DataFrame,
                        close_col: str = 'close') -> pd.DataFrame:
        """
        Sample features at CUSUM event times

        Parameters:
        -----------
        df : Feature DataFrame
        close_col : Column name for close prices

        Returns:
        --------
        Features sampled at event times
        """
        events = self.get_events(df[close_col])

        # Sample features at event times
        event_times = events.index
        sampled = df.loc[df.index.isin(event_times)].copy()

        # Add event information
        sampled = sampled.join(events[['direction', 'cusum_value']])

        return sampled
```

---

## Adapting for Futures

### Futures-Specific CUSUM

```python
def futures_cusum_events(df: pd.DataFrame,
                         atr_window: int = 14,
                         atr_mult: float = 1.5,
                         use_volume: bool = True) -> pd.DataFrame:
    """
    CUSUM adapted for futures with ATR-based threshold

    Parameters:
    -----------
    df : OHLCV DataFrame
    atr_window : ATR calculation window
    atr_mult : Threshold as multiple of ATR
    use_volume : Weight by volume

    Returns:
    --------
    DataFrame of events
    """
    # Calculate ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(atr_window).mean()

    # Threshold in price units
    threshold = atr * atr_mult

    # Price changes
    price_change = df['close'].diff()

    # Optional: Weight by volume
    if use_volume and 'volume' in df.columns:
        avg_volume = df['volume'].rolling(atr_window).mean()
        volume_weight = df['volume'] / avg_volume
        price_change = price_change * volume_weight

    events = []
    s_pos = 0
    s_neg = 0

    for i in range(1, len(price_change)):
        t = df.index[i]
        pc = price_change.iloc[i]
        h = threshold.iloc[i]

        if pd.isna(pc) or pd.isna(h):
            continue

        s_pos = max(0, s_pos + pc)
        s_neg = min(0, s_neg + pc)

        if s_pos > h:
            events.append({
                'time': t,
                'direction': 1,
                'price': df['close'].iloc[i],
                'atr': atr.iloc[i],
                'cusum': s_pos
            })
            s_pos = 0

        if s_neg < -h:
            events.append({
                'time': t,
                'direction': -1,
                'price': df['close'].iloc[i],
                'atr': atr.iloc[i],
                'cusum': abs(s_neg)
            })
            s_neg = 0

    return pd.DataFrame(events).set_index('time')


def session_cusum(df: pd.DataFrame,
                  session_col: str = None,
                  threshold_mult: float = 2.0) -> pd.DataFrame:
    """
    CUSUM that resets at session boundaries

    For futures where overnight gaps shouldn't accumulate
    """
    if session_col is None:
        # Infer sessions from time gaps
        time_diff = df.index.to_series().diff()
        session_breaks = time_diff > pd.Timedelta(hours=2)
        df['session'] = session_breaks.cumsum()
        session_col = 'session'

    all_events = []

    for session, group in df.groupby(session_col):
        if len(group) < 10:
            continue

        close = group['close']
        returns = close.pct_change()
        vol = returns.std()
        threshold = vol * threshold_mult

        s_pos = 0
        s_neg = 0

        for i in range(1, len(returns)):
            t = returns.index[i]
            r = returns.iloc[i]

            if pd.isna(r):
                continue

            s_pos = max(0, s_pos + r)
            s_neg = min(0, s_neg + r)

            if s_pos > threshold:
                all_events.append({
                    'time': t,
                    'session': session,
                    'direction': 1,
                    'price': close.iloc[i]
                })
                s_pos = 0

            if s_neg < -threshold:
                all_events.append({
                    'time': t,
                    'session': session,
                    'direction': -1,
                    'price': close.iloc[i]
                })
                s_neg = 0

    return pd.DataFrame(all_events).set_index('time')
```

---

## Recommended Parameters

### Threshold Selection

| Volatility Environment | Threshold Mult | Notes |
|------------------------|----------------|-------|
| Low volatility | 1.5-2.0 | More sensitive |
| Normal | 2.0-2.5 | Standard |
| High volatility | 2.5-3.0 | Less noise |

### By Asset Class

| Asset | Threshold Mult | Volatility Span |
|-------|----------------|-----------------|
| Equity indices | 2.0 | 100 |
| Bonds | 1.5 | 50 |
| Commodities | 2.5 | 100 |
| FX | 2.0 | 100 |
| Crypto | 3.0 | 50 |

### Futures Specific

| Instrument | ATR Mult | Min Gap (bars) |
|------------|----------|----------------|
| ES/MES | 1.5 | 5 |
| NQ/MNQ | 2.0 | 4 |
| GC/MGC | 1.0 | 6 |
| CL/MCL | 2.0 | 5 |
| ZB/ZN | 1.0 | 8 |

---

## Applications

### 1. ML Training Data

```python
def create_ml_dataset_cusum(df: pd.DataFrame,
                            features: pd.DataFrame,
                            threshold_mult: float = 2.0) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Create ML dataset using CUSUM sampling

    Reduces noise and serial correlation in training data
    """
    sampler = CUSUMSampler(threshold_mult=threshold_mult)
    events = sampler.get_events(df['close'])

    # Sample features at event times
    X = features.loc[features.index.isin(events.index)]

    # Labels: direction of next event or forward return
    y = events['direction']

    return X, y
```

### 2. Entry Signals

```python
def cusum_entry_signals(df: pd.DataFrame,
                        threshold_mult: float = 2.0,
                        confirmation_bars: int = 2) -> pd.Series:
    """
    Generate entry signals from CUSUM events

    Parameters:
    -----------
    df : OHLCV DataFrame
    threshold_mult : CUSUM threshold
    confirmation_bars : Bars to confirm breakout

    Returns:
    --------
    Signal series: 1 (long), -1 (short), 0 (no signal)
    """
    events = futures_cusum_events(df, atr_mult=threshold_mult)

    signals = pd.Series(0, index=df.index)

    for event_time in events.index:
        if event_time in signals.index:
            direction = events.loc[event_time, 'direction']
            signals.loc[event_time] = direction

    return signals
```

### 3. Regime Detection

```python
def cusum_regime_detector(close: pd.Series,
                          threshold_mult: float = 3.0) -> pd.Series:
    """
    Detect market regimes using CUSUM

    Regime changes when CUSUM triggers
    """
    events = symmetric_cusum_filter(close, threshold_mult=threshold_mult)

    regime = pd.Series(0, index=close.index)
    current_regime = 0

    for event_time in events:
        # Determine direction at event
        idx = close.index.get_loc(event_time)
        if idx > 0:
            ret = close.iloc[idx] / close.iloc[idx-1] - 1
            if ret > 0:
                current_regime = 1
            else:
                current_regime = -1

        regime.loc[event_time:] = current_regime

    return regime
```

---

## Advantages

1. **Information-driven**: Samples when information arrives
2. **Reduces noise**: Fewer samples during quiet periods
3. **Lower correlation**: Events are more independent
4. **Better ML data**: Training data has higher signal-to-noise
5. **Adaptive**: Adjusts to volatility automatically

## Limitations

1. **Irregular spacing**: Can't use standard time-series methods
2. **Threshold sensitivity**: Results depend on threshold choice
3. **Lookback bias**: Volatility estimation uses future data
4. **Sparse signals**: May miss opportunities in low-vol periods

---

## CUSUM vs Other Filters

| Filter | Basis | Best For |
|--------|-------|----------|
| **CUSUM** | Cumulative deviation | Trend changes |
| **Bollinger** | Standard deviation bands | Mean reversion |
| **ATR** | True range | Volatility breakout |
| **Volume** | Trading activity | Institutional moves |

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 2

2. Page, E.S. (1954) - "Continuous Inspection Schemes" (Original CUSUM)

3. mlfinlab library - Implementation

4. Hudson & Thames - "Event-Based Sampling"
