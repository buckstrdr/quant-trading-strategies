# Intraday Momentum (Noise Area Breakout)

## Overview

**Source:** Chinese ETF trading research
**Original Application:** ETF enhancement strategy
**Adaptation:** Futures intraday breakout timing

Intraday Momentum identifies when price breaks out of its "noise area" - a band defined by recent volatility. Breakouts beyond this noise zone signal genuine momentum, not random fluctuation.

---

## Core Concept

### The Intuition

Markets spend most of their time in "noise" - small random movements that don't indicate direction. True momentum appears when price breaks out of this noise zone with conviction.

### Key Insight

```
Noise Area = Daily price movement / True range × 100

Where:
- Price displacement = |close - open|
- True range = high - low
- Ratio tells us: What % of range was "kept" as directional move
```

Low noise ratio = choppy, lots of wicks
High noise ratio = clean directional moves

### Breakout Bands

```
Upper Band = max(open, prev_close) × (1 + noise_sigma)
Lower Band = max(open, prev_close) × (1 - noise_sigma)

noise_sigma = rolling std(noise_ratio) × multiplier
```

---

## Implementation

### Noise Area Calculator

```python
import numpy as np
import pandas as pd

def calculate_noise_area(df: pd.DataFrame,
                         lookback: int = 14,
                         multiplier: float = 1.0) -> pd.DataFrame:
    """
    Calculate noise area bands for intraday breakout

    Parameters:
    -----------
    df : DataFrame with OHLC columns
    lookback : Rolling window for noise calculation
    multiplier : Band width multiplier (default 1.0)

    Returns:
    --------
    DataFrame with noise metrics and bands
    """
    result = df.copy()

    # Price displacement: absolute move from open to close
    result['displacement'] = abs(df['close'] - df['open'])

    # True range
    result['true_range'] = df['high'] - df['low']

    # Noise ratio: what fraction of range was directional
    result['noise_ratio'] = result['displacement'] / result['true_range']
    result['noise_ratio'] = result['noise_ratio'].replace([np.inf, -np.inf], np.nan)

    # Rolling statistics of noise
    result['noise_mean'] = result['noise_ratio'].rolling(lookback).mean()
    result['noise_std'] = result['noise_ratio'].rolling(lookback).std()

    # Noise sigma for bands
    result['noise_sigma'] = result['noise_std'] * multiplier

    # Reference price: max of open or previous close
    result['ref_price'] = np.maximum(df['open'], df['close'].shift(1))

    # Breakout bands
    result['upper_band'] = result['ref_price'] * (1 + result['noise_sigma'])
    result['lower_band'] = result['ref_price'] * (1 - result['noise_sigma'])

    return result


def generate_breakout_signals(df: pd.DataFrame,
                              noise_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate breakout signals when price exits noise area

    Returns:
    --------
    DataFrame with signals:
    - 1 = Long breakout (price > upper band)
    - -1 = Short breakout (price < lower band)
    - 0 = In noise area
    """
    result = df.copy()

    result['upper_band'] = noise_df['upper_band']
    result['lower_band'] = noise_df['lower_band']

    # Breakout detection
    result['signal'] = np.where(
        df['close'] > noise_df['upper_band'], 1,
        np.where(df['close'] < noise_df['lower_band'], -1, 0)
    )

    return result
```

### Intraday Time-Based Entry

```python
def intraday_momentum_signals(df: pd.DataFrame,
                              entry_times: list = ['10:29', '11:29', '13:59'],
                              lookback: int = 14,
                              multiplier: float = 0.5) -> pd.DataFrame:
    """
    Intraday momentum with specific entry times

    Original strategy uses fixed times for entry evaluation:
    - 10:29 (morning session check)
    - 11:29 (late morning check)
    - 13:59 (afternoon session check)

    Parameters:
    -----------
    df : Intraday DataFrame with datetime index
    entry_times : List of times to check for breakout
    lookback : Days for noise calculation
    multiplier : Band multiplier

    Returns:
    --------
    DataFrame with timed entry signals
    """
    result = df.copy()

    # Calculate daily noise metrics
    daily_df = df.resample('D').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last'
    }).dropna()

    noise_df = calculate_noise_area(daily_df, lookback, multiplier)

    # Map daily bands to intraday
    result['date'] = result.index.date
    noise_df['date'] = noise_df.index.date

    result = result.merge(
        noise_df[['date', 'upper_band', 'lower_band', 'noise_sigma']],
        on='date',
        how='left'
    )

    # Time filter
    result['time_str'] = result.index.strftime('%H:%M')
    result['is_entry_time'] = result['time_str'].isin(entry_times)

    # Signal only at entry times
    result['raw_signal'] = np.where(
        result['close'] > result['upper_band'], 1,
        np.where(result['close'] < result['lower_band'], -1, 0)
    )

    # Apply time filter
    result['signal'] = np.where(
        result['is_entry_time'],
        result['raw_signal'],
        0
    )

    return result
```

---

## Complete Trading System

```python
class IntradayMomentumSystem:
    """
    Intraday Momentum Trading System

    Entry: Price breaks noise bands at designated times
    Exit: End of day, VWAP stop, or reversal signal
    """

    def __init__(self,
                 lookback: int = 14,
                 band_multiplier: float = 0.5,
                 entry_times: list = None,
                 exit_time: str = '15:45',
                 use_vwap_stop: bool = True,
                 vwap_stop_pct: float = 0.005):
        """
        Parameters:
        -----------
        lookback : Days for noise calculation
        band_multiplier : Controls band width
        entry_times : Times to evaluate entry
        exit_time : Force exit time
        use_vwap_stop : Use VWAP as trailing stop
        vwap_stop_pct : VWAP stop buffer
        """
        self.lookback = lookback
        self.band_multiplier = band_multiplier
        self.entry_times = entry_times or ['10:29', '11:29', '13:59']
        self.exit_time = exit_time
        self.use_vwap_stop = use_vwap_stop
        self.vwap_stop_pct = vwap_stop_pct

    def calculate_vwap(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate intraday VWAP

        VWAP = cumsum(price * volume) / cumsum(volume)
        """
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        pv = typical_price * df['volume']

        # Group by date for daily VWAP
        daily_groups = df.groupby(df.index.date)

        vwap = pd.Series(index=df.index, dtype=float)
        for date, group in daily_groups:
            idx = group.index
            cum_pv = pv.loc[idx].cumsum()
            cum_vol = df['volume'].loc[idx].cumsum()
            vwap.loc[idx] = cum_pv / cum_vol

        return vwap

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate complete trading signals with entries, exits, and stops
        """
        # Calculate noise area
        daily_df = df.resample('D').agg({
            'open': 'first', 'high': 'max',
            'low': 'min', 'close': 'last'
        }).dropna()

        noise_df = calculate_noise_area(
            daily_df, self.lookback, self.band_multiplier
        )

        result = df.copy()

        # Map bands to intraday
        result['date'] = result.index.date
        noise_df['date'] = noise_df.index.date

        band_map = noise_df.set_index('date')[['upper_band', 'lower_band']]
        result['upper_band'] = result['date'].map(band_map['upper_band'])
        result['lower_band'] = result['date'].map(band_map['lower_band'])

        # Time components
        result['time_str'] = result.index.strftime('%H:%M')
        result['is_entry_time'] = result['time_str'].isin(self.entry_times)
        result['is_exit_time'] = result['time_str'] >= self.exit_time

        # VWAP for stops
        if self.use_vwap_stop:
            result['vwap'] = self.calculate_vwap(df)

        # Generate signals with state machine
        positions = np.zeros(len(result))
        entry_prices = np.zeros(len(result))

        for i in range(1, len(result)):
            current_price = result['close'].iloc[i]
            upper = result['upper_band'].iloc[i]
            lower = result['lower_band'].iloc[i]
            is_entry = result['is_entry_time'].iloc[i]
            is_exit = result['is_exit_time'].iloc[i]

            prev_pos = positions[i-1]
            prev_entry = entry_prices[i-1]

            # Check for exit conditions
            if prev_pos != 0:
                # End of day exit
                if is_exit:
                    positions[i] = 0
                    continue

                # VWAP stop
                if self.use_vwap_stop:
                    vwap = result['vwap'].iloc[i]
                    if not pd.isna(vwap):
                        if prev_pos > 0 and current_price < vwap * (1 - self.vwap_stop_pct):
                            positions[i] = 0
                            continue
                        elif prev_pos < 0 and current_price > vwap * (1 + self.vwap_stop_pct):
                            positions[i] = 0
                            continue

                # Hold position
                positions[i] = prev_pos
                entry_prices[i] = prev_entry

            # Check for new entry
            elif is_entry and prev_pos == 0:
                if not pd.isna(upper) and not pd.isna(lower):
                    if current_price > upper:
                        positions[i] = 1
                        entry_prices[i] = current_price
                    elif current_price < lower:
                        positions[i] = -1
                        entry_prices[i] = current_price

        result['position'] = positions
        result['entry_price'] = entry_prices

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run backtest on intraday momentum strategy
        """
        result = self.generate_signals(df)

        # Calculate returns
        result['returns'] = df['close'].pct_change()
        result['strategy_returns'] = result['position'].shift(1) * result['returns']

        # Cumulative returns
        result['cumulative'] = (1 + result['strategy_returns'].fillna(0)).cumprod()
        result['benchmark'] = (1 + result['returns'].fillna(0)).cumprod()

        # Metrics
        total_days = (result.index[-1] - result.index[0]).days
        total_return = result['cumulative'].iloc[-1] - 1
        annualized_return = (1 + total_return) ** (252 / total_days) - 1

        # Win rate
        trades = result[result['position'].diff() != 0].copy()
        if len(trades) > 0:
            trade_returns = []
            entry_idx = None
            entry_pos = 0

            for idx, row in trades.iterrows():
                if row['position'] != 0 and entry_idx is None:
                    entry_idx = idx
                    entry_pos = row['position']
                elif row['position'] == 0 and entry_idx is not None:
                    ret = (result.loc[idx, 'close'] / result.loc[entry_idx, 'close'] - 1) * entry_pos
                    trade_returns.append(ret)
                    entry_idx = None

            if trade_returns:
                win_rate = sum(1 for r in trade_returns if r > 0) / len(trade_returns)
            else:
                win_rate = 0
        else:
            win_rate = 0
            trade_returns = []

        sharpe = (result['strategy_returns'].mean() /
                  result['strategy_returns'].std() * np.sqrt(252 * 78))  # ~78 5-min bars/day
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== Intraday Momentum Backtest ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Annualized Return: {annualized_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Number of Trades: {len(trade_returns)}")

        return result
```

---

## Base Position Enhancement Strategy

```python
def base_position_enhancement(df: pd.DataFrame,
                              base_weight: float = 0.7,
                              active_weight: float = 0.3,
                              lookback: int = 14) -> pd.DataFrame:
    """
    Combine base ETF position with momentum timing

    Strategy:
    - Always hold 70% base position in ETF
    - Use 30% for momentum timing
    - Total exposure ranges from 40% to 100%

    Parameters:
    -----------
    df : Price data
    base_weight : Permanent allocation (default 70%)
    active_weight : Timing allocation (default 30%)
    lookback : Noise area lookback

    Returns:
    --------
    DataFrame with combined strategy
    """
    # Get momentum signals
    system = IntradayMomentumSystem(lookback=lookback)
    signals = system.generate_signals(df)

    result = signals.copy()

    # Combined position
    # Base: Always 70%
    # Active: -30% to +30% based on signal
    result['total_position'] = base_weight + active_weight * result['position']

    # Returns
    result['returns'] = df['close'].pct_change()
    result['strategy_returns'] = result['total_position'].shift(1) * result['returns']
    result['base_returns'] = base_weight * result['returns']

    # Cumulative
    result['cumulative'] = (1 + result['strategy_returns'].fillna(0)).cumprod()
    result['base_cumulative'] = (1 + result['base_returns'].fillna(0)).cumprod()

    # Enhancement metrics
    enhancement = result['cumulative'].iloc[-1] - result['base_cumulative'].iloc[-1]
    print(f"Enhancement over base position: {enhancement:.2%}")

    return result
```

---

## Adapting for Futures

### Key Modifications

| Aspect | ETF | Futures |
|--------|-----|---------|
| Leverage | 1x | Variable |
| Direction | Long-biased | Bidirectional |
| Sessions | Single market | Multiple sessions |
| Entry times | Fixed times | Session opens |
| Exit | EOD | Session close or overnight |

### Futures Implementation

```python
def futures_intraday_momentum(df: pd.DataFrame,
                              session_open: str = '09:30',
                              session_close: str = '16:00',
                              noise_lookback: int = 10,
                              band_mult: float = 0.3,
                              entry_delay_bars: int = 6) -> pd.DataFrame:
    """
    Intraday momentum adapted for futures

    Changes from ETF version:
    - Fully bidirectional (can go short)
    - Session-based timing
    - Tighter bands for volatile instruments
    - Entry delay to confirm breakout

    Parameters:
    -----------
    df : Futures intraday data
    session_open : Session open time
    session_close : Session close time
    noise_lookback : Days for noise calculation
    band_mult : Band multiplier (tighter for futures)
    entry_delay_bars : Bars after breakout to confirm

    Returns:
    --------
    DataFrame with futures momentum signals
    """
    result = df.copy()

    # Daily noise calculation
    daily = df.resample('D').agg({
        'open': 'first', 'high': 'max',
        'low': 'min', 'close': 'last'
    }).dropna()

    noise_df = calculate_noise_area(daily, noise_lookback, band_mult)

    # Map to intraday
    result['date'] = result.index.date
    noise_df['date'] = noise_df.index.date

    band_map = noise_df.set_index('date')[['upper_band', 'lower_band']]
    result['upper_band'] = result['date'].map(band_map['upper_band'])
    result['lower_band'] = result['date'].map(band_map['lower_band'])

    # Session timing
    result['time_str'] = result.index.strftime('%H:%M')
    result['in_session'] = (result['time_str'] >= session_open) & \
                           (result['time_str'] < session_close)

    # Breakout detection with confirmation
    result['raw_breakout'] = np.where(
        result['close'] > result['upper_band'], 1,
        np.where(result['close'] < result['lower_band'], -1, 0)
    )

    # Confirm breakout persists for N bars
    result['breakout_sum'] = result['raw_breakout'].rolling(entry_delay_bars).sum()
    result['confirmed_breakout'] = np.where(
        result['breakout_sum'] == entry_delay_bars, 1,
        np.where(result['breakout_sum'] == -entry_delay_bars, -1, 0)
    )

    # Signal only during session
    result['signal'] = np.where(
        result['in_session'],
        result['confirmed_breakout'],
        0
    )

    # Position with state persistence
    positions = np.zeros(len(result))
    for i in range(1, len(result)):
        if not result['in_session'].iloc[i]:
            positions[i] = 0  # Flat outside session
        elif result['signal'].iloc[i] != 0:
            positions[i] = result['signal'].iloc[i]
        else:
            positions[i] = positions[i-1]  # Hold

    result['position'] = positions

    return result
```

### RTH vs Globex Sessions

```python
def multi_session_momentum(df: pd.DataFrame,
                           rth_open: str = '09:30',
                           rth_close: str = '16:00',
                           globex_open: str = '18:00',
                           globex_close: str = '09:30') -> pd.DataFrame:
    """
    Multi-session momentum for futures with overnight trading

    Tracks momentum separately for:
    - RTH (Regular Trading Hours): 9:30 AM - 4:00 PM
    - Globex (Overnight): 6:00 PM - 9:30 AM

    Uses RTH noise to set bands, applies to both sessions
    """
    result = df.copy()

    # Identify session
    result['time'] = result.index.time
    result['hour'] = result.index.hour

    # RTH: 9:30 AM to 4:00 PM
    result['is_rth'] = (
        (result['hour'] >= 9) & (result['hour'] < 16) |
        ((result['hour'] == 9) & (result.index.minute >= 30))
    )

    # Calculate RTH-only noise
    rth_daily = result[result['is_rth']].resample('D').agg({
        'open': 'first', 'high': 'max',
        'low': 'min', 'close': 'last'
    }).dropna()

    noise_df = calculate_noise_area(rth_daily, lookback=10, multiplier=0.3)

    # Apply bands to all sessions
    result['date'] = result.index.date
    band_map = noise_df.set_index(noise_df.index.date)[['upper_band', 'lower_band']]
    result['upper_band'] = result['date'].map(band_map['upper_band'])
    result['lower_band'] = result['date'].map(band_map['lower_band'])

    # Separate signals for analysis
    result['signal'] = np.where(
        result['close'] > result['upper_band'], 1,
        np.where(result['close'] < result['lower_band'], -1, 0)
    )

    result['rth_signal'] = np.where(result['is_rth'], result['signal'], 0)
    result['globex_signal'] = np.where(~result['is_rth'], result['signal'], 0)

    return result
```

---

## Recommended Parameters

### ETF (Original Strategy)

| Parameter | Value | Notes |
|-----------|-------|-------|
| lookback | 14 days | Noise calculation window |
| band_mult | 0.5 | 50% of noise std |
| entry_times | 10:29, 11:29, 13:59 | Beijing time |
| exit_time | 15:45 | Before close |

### Futures (Adapted)

| Instrument | lookback | band_mult | entry_delay | Session |
|------------|----------|-----------|-------------|---------|
| ES/MES | 10 | 0.25 | 6 bars | RTH |
| NQ/MNQ | 8 | 0.30 | 4 bars | RTH |
| GC/MGC | 12 | 0.20 | 8 bars | Globex |
| CL/MCL | 10 | 0.35 | 6 bars | RTH |

---

## Signal Interpretation

| Noise Level | Interpretation | Action |
|-------------|---------------|--------|
| **Low (< 0.3)** | Choppy, indecisive | Avoid trades |
| **Medium (0.3-0.6)** | Normal | Standard bands |
| **High (> 0.6)** | Trending cleanly | Wider bands OK |

| Breakout Type | Characteristics | Trade |
|--------------|-----------------|-------|
| **Clean breakout** | Strong close beyond band | Enter immediately |
| **Wick breakout** | High/low beyond, close inside | Wait for confirmation |
| **Failed breakout** | Breaks then reverses | Fade or stay flat |

---

## Advantages

1. **Noise filtering**: Only trades genuine moves, not random fluctuations
2. **Time-based discipline**: Fixed entry evaluation prevents overtrading
3. **Adaptive bands**: Bands adjust to recent volatility
4. **VWAP integration**: Institutional price level for stops

## Limitations

1. **Gap risk**: Overnight gaps can bypass bands
2. **News sensitivity**: Scheduled events break patterns
3. **Low volatility**: Narrow bands in quiet markets
4. **Time-zone dependency**: Entry times need adjustment per market

---

## Combining with Other Indicators

```python
def momentum_with_volume_filter(df: pd.DataFrame,
                                min_volume_pct: float = 1.2) -> pd.DataFrame:
    """
    Only take momentum signals when volume confirms

    Parameters:
    -----------
    df : OHLCV data
    min_volume_pct : Volume must be this multiple of average

    Returns:
    --------
    Volume-filtered momentum signals
    """
    result = df.copy()

    # Calculate momentum signals
    system = IntradayMomentumSystem()
    signals = system.generate_signals(df)

    # Volume filter
    result['avg_volume'] = df['volume'].rolling(20).mean()
    result['volume_ratio'] = df['volume'] / result['avg_volume']
    result['volume_ok'] = result['volume_ratio'] > min_volume_pct

    # Filtered signals
    result['signal'] = np.where(
        result['volume_ok'],
        signals['position'],
        0
    )

    return result
```

---

## References

1. Chinese ETF Trading Research - "Intraday Momentum Strategy for ETF Enhancement"

2. Gao & Ritter (2010) - "The Marketing of Seasoned Equity Offerings" (Price discovery timing)

3. VWAP Trading Literature - Institutional execution algorithms

4. Noise Ratio Concepts - Market microstructure research
