# Dual Thrust

## Overview

**Source:** Originally developed by Michael Chalek in the 1980s
**Popularized:** Widely used in Chinese commodity futures markets
**Type:** Intraday range breakout strategy
**Adaptation:** High-frequency futures trading with dynamic thresholds

Dual Thrust is a range-based breakout strategy that calculates upper and lower thresholds from the previous N days' OHLC data. It's one of the most popular strategies in Chinese futures markets due to its simplicity and effectiveness.

---

## Core Concept

### The Basic Idea

```
Strategy Logic:
1. Calculate "Range" from historical OHLC
2. Set upper threshold = Open + K1 × Range
3. Set lower threshold = Open - K2 × Range
4. Go LONG when price breaks above upper threshold
5. Go SHORT when price breaks below lower threshold
6. Exit at end of day or on reverse signal

Key insight: Uses asymmetric K factors (K1, K2)
to adapt to different market conditions
```

### Why Dual Thrust Works

| Factor | Explanation |
|--------|-------------|
| **Range-based** | Adapts to volatility automatically |
| **Asymmetric** | K1 ≠ K2 allows directional bias |
| **Intraday** | Avoids overnight gap risk |
| **Simple** | Easy to implement and optimize |

---

## Mathematical Framework

### Range Calculation

```
HH = Highest High over N days
HC = Highest Close over N days
LC = Lowest Close over N days
LL = Lowest Low over N days

Range = MAX(HH - LC, HC - LL)

Upper Trigger = Open + K1 × Range
Lower Trigger = Open - K2 × Range
```

### Why MAX(HH-LC, HC-LL)?

```
HH - LC: Measures buying pressure (highs vs recent lows)
HC - LL: Measures selling pressure (high closes vs lows)

Taking MAX captures the dominant force:
- If HH-LC > HC-LL: Bulls are stronger
- If HC-LL > HH-LC: Bears are stronger

This creates a range that reflects true market volatility
```

---

## Implementation

### Basic Dual Thrust

```python
import numpy as np
import pandas as pd
from typing import Tuple, Dict

def calculate_dual_thrust_range(df: pd.DataFrame,
                                lookback: int = 4) -> pd.Series:
    """
    Calculate Dual Thrust range from OHLC data

    Parameters:
    -----------
    df : DataFrame with OHLC columns
    lookback : Number of days for range calculation

    Returns:
    --------
    Series with range values
    """
    # Rolling highest/lowest values
    hh = df['high'].rolling(lookback).max()
    hc = df['close'].rolling(lookback).max()
    lc = df['close'].rolling(lookback).min()
    ll = df['low'].rolling(lookback).min()

    # Dual Thrust range
    range_val = pd.concat([hh - lc, hc - ll], axis=1).max(axis=1)

    return range_val


def dual_thrust_signals(df: pd.DataFrame,
                        lookback: int = 4,
                        k1: float = 0.5,
                        k2: float = 0.5) -> pd.DataFrame:
    """
    Generate Dual Thrust trading signals

    Parameters:
    -----------
    df : DataFrame with OHLC columns
    lookback : Days for range calculation
    k1 : Upper threshold multiplier
    k2 : Lower threshold multiplier

    Returns:
    --------
    DataFrame with signals and thresholds
    """
    result = df.copy()

    # Calculate range (using previous day's data)
    result['range'] = calculate_dual_thrust_range(df, lookback).shift(1)

    # Today's open
    result['today_open'] = df['open']

    # Thresholds
    result['upper_threshold'] = result['today_open'] + k1 * result['range']
    result['lower_threshold'] = result['today_open'] - k2 * result['range']

    # Signals
    result['signal'] = 0

    # Long when high breaks upper threshold
    result.loc[df['high'] > result['upper_threshold'], 'signal'] = 1

    # Short when low breaks lower threshold
    result.loc[df['low'] < result['lower_threshold'], 'signal'] = -1

    # Handle conflicting signals (both triggered in same bar)
    both_triggered = (df['high'] > result['upper_threshold']) & \
                     (df['low'] < result['lower_threshold'])
    result.loc[both_triggered, 'signal'] = 0  # No trade if both triggered

    return result


def dual_thrust_intraday(df: pd.DataFrame,
                         session_col: str = 'date',
                         lookback: int = 4,
                         k1: float = 0.5,
                         k2: float = 0.5) -> pd.DataFrame:
    """
    Intraday Dual Thrust for minute/tick data

    Parameters:
    -----------
    df : Intraday DataFrame with OHLC
    session_col : Column identifying trading sessions
    lookback : Sessions for range calculation
    k1, k2 : Threshold multipliers

    Returns:
    --------
    DataFrame with intraday signals
    """
    result = df.copy()
    result['signal'] = 0
    result['position'] = 0

    # Get daily OHLC for range calculation
    daily = df.groupby(session_col).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last'
    })

    # Calculate daily range
    daily['range'] = calculate_dual_thrust_range(daily, lookback)

    # Process each session
    for session in df[session_col].unique():
        session_mask = df[session_col] == session
        session_data = df[session_mask]

        # Get previous sessions' range
        session_idx = daily.index.get_loc(session)
        if session_idx < lookback:
            continue

        range_val = daily['range'].iloc[session_idx - 1]
        today_open = session_data['open'].iloc[0]

        upper = today_open + k1 * range_val
        lower = today_open - k2 * range_val

        result.loc[session_mask, 'upper_threshold'] = upper
        result.loc[session_mask, 'lower_threshold'] = lower

        # Track position within session
        position = 0
        for idx in session_data.index:
            price = df.loc[idx, 'close']

            if position == 0:
                if price > upper:
                    position = 1
                    result.loc[idx, 'signal'] = 1
                elif price < lower:
                    position = -1
                    result.loc[idx, 'signal'] = -1
            elif position == 1:
                if price < lower:
                    position = -1
                    result.loc[idx, 'signal'] = -1
            elif position == -1:
                if price > upper:
                    position = 1
                    result.loc[idx, 'signal'] = 1

            result.loc[idx, 'position'] = position

    return result
```

### Advanced Dual Thrust

```python
class DualThrustStrategy:
    """
    Advanced Dual Thrust with multiple enhancements

    Features:
    - Dynamic K optimization
    - Trend filter
    - Volatility adjustment
    - Stop loss / take profit
    """

    def __init__(self,
                 lookback: int = 4,
                 k1: float = 0.5,
                 k2: float = 0.5,
                 use_trend_filter: bool = True,
                 trend_period: int = 20,
                 stop_loss_atr: float = 2.0,
                 take_profit_atr: float = 3.0):
        """
        Parameters:
        -----------
        lookback : Days for range calculation
        k1 : Long threshold multiplier
        k2 : Short threshold multiplier
        use_trend_filter : Only trade with trend
        trend_period : MA period for trend
        stop_loss_atr : ATR multiplier for stop
        take_profit_atr : ATR multiplier for target
        """
        self.lookback = lookback
        self.k1 = k1
        self.k2 = k2
        self.use_trend_filter = use_trend_filter
        self.trend_period = trend_period
        self.stop_loss_atr = stop_loss_atr
        self.take_profit_atr = take_profit_atr

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all required indicators"""
        result = df.copy()

        # Dual Thrust range
        result['range'] = calculate_dual_thrust_range(df, self.lookback)

        # ATR for stops
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        result['atr'] = tr.rolling(14).mean()

        # Trend filter
        if self.use_trend_filter:
            result['trend_ma'] = df['close'].rolling(self.trend_period).mean()
            result['trend'] = np.where(
                df['close'] > result['trend_ma'], 1,
                np.where(df['close'] < result['trend_ma'], -1, 0)
            )

        return result

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals with all filters"""
        result = self.calculate_indicators(df)

        # Shift range to use previous day's value
        prev_range = result['range'].shift(1)

        # Thresholds
        result['upper'] = df['open'] + self.k1 * prev_range
        result['lower'] = df['open'] - self.k2 * prev_range

        # Base signals
        long_signal = df['high'] > result['upper']
        short_signal = df['low'] < result['lower']

        # Apply trend filter
        if self.use_trend_filter:
            long_signal = long_signal & (result['trend'] == 1)
            short_signal = short_signal & (result['trend'] == -1)

        result['signal'] = 0
        result.loc[long_signal, 'signal'] = 1
        result.loc[short_signal, 'signal'] = -1

        # Stop loss and take profit levels
        result['stop_loss'] = np.where(
            result['signal'] == 1,
            result['upper'] - self.stop_loss_atr * result['atr'],
            np.where(
                result['signal'] == -1,
                result['lower'] + self.stop_loss_atr * result['atr'],
                np.nan
            )
        )

        result['take_profit'] = np.where(
            result['signal'] == 1,
            result['upper'] + self.take_profit_atr * result['atr'],
            np.where(
                result['signal'] == -1,
                result['lower'] - self.take_profit_atr * result['atr'],
                np.nan
            )
        )

        return result

    def optimize_k(self,
                   df: pd.DataFrame,
                   k_range: np.ndarray = None) -> Tuple[float, float, pd.DataFrame]:
        """
        Optimize K1 and K2 parameters

        Parameters:
        -----------
        df : Historical OHLC data
        k_range : Range of K values to test

        Returns:
        --------
        Tuple of (best_k1, best_k2, results_df)
        """
        if k_range is None:
            k_range = np.arange(0.2, 1.0, 0.1)

        results = []

        for k1 in k_range:
            for k2 in k_range:
                self.k1 = k1
                self.k2 = k2

                signals = self.generate_signals(df)
                returns = self._calculate_returns(df, signals)

                results.append({
                    'k1': k1,
                    'k2': k2,
                    'total_return': returns['cumulative'].iloc[-1],
                    'sharpe': returns['returns'].mean() / returns['returns'].std() * np.sqrt(252),
                    'max_drawdown': self._max_drawdown(returns['cumulative']),
                    'trade_count': (signals['signal'] != 0).sum()
                })

        results_df = pd.DataFrame(results)
        best = results_df.loc[results_df['sharpe'].idxmax()]

        return best['k1'], best['k2'], results_df

    def _calculate_returns(self,
                           df: pd.DataFrame,
                           signals: pd.DataFrame) -> pd.DataFrame:
        """Calculate strategy returns"""
        returns = df['close'].pct_change()
        strategy_returns = signals['signal'].shift(1) * returns

        return pd.DataFrame({
            'returns': strategy_returns,
            'cumulative': (1 + strategy_returns.fillna(0)).cumprod()
        })

    def _max_drawdown(self, cumulative: pd.Series) -> float:
        """Calculate maximum drawdown"""
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        return drawdown.min()
```

---

## Adapting for Futures

### Futures-Specific Enhancements

```python
def futures_dual_thrust(df: pd.DataFrame,
                        contract_size: float = 1.0,
                        tick_size: float = 0.01,
                        commission: float = 2.0,
                        lookback: int = 4,
                        k1: float = 0.5,
                        k2: float = 0.5,
                        max_contracts: int = 10) -> pd.DataFrame:
    """
    Dual Thrust adapted for futures trading

    Parameters:
    -----------
    df : OHLCV DataFrame
    contract_size : Contract multiplier
    tick_size : Minimum price increment
    commission : Commission per contract
    lookback : Days for range
    k1, k2 : Threshold multipliers
    max_contracts : Maximum position size

    Returns:
    --------
    DataFrame with signals and P&L
    """
    result = df.copy()

    # Calculate range
    range_val = calculate_dual_thrust_range(df, lookback).shift(1)

    # Round thresholds to tick size
    result['upper'] = (
        (df['open'] + k1 * range_val) // tick_size * tick_size
    )
    result['lower'] = (
        (df['open'] - k2 * range_val) // tick_size * tick_size
    )

    # Generate signals
    result['signal'] = 0
    result.loc[df['high'] > result['upper'], 'signal'] = 1
    result.loc[df['low'] < result['lower'], 'signal'] = -1

    # Position sizing based on ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    # Risk-based position size
    risk_per_trade = 1000  # dollars
    result['contracts'] = np.minimum(
        (risk_per_trade / (atr * contract_size * 2)).astype(int),
        max_contracts
    )

    # Entry prices (assume at threshold)
    result['entry_price'] = np.where(
        result['signal'] == 1, result['upper'],
        np.where(result['signal'] == -1, result['lower'], np.nan)
    )

    # P&L calculation
    result['pnl'] = 0.0

    position = 0
    entry_price = 0
    contracts = 0

    for i in range(1, len(result)):
        if result['signal'].iloc[i] != 0 and position == 0:
            # Enter position
            position = result['signal'].iloc[i]
            entry_price = result['entry_price'].iloc[i]
            contracts = result['contracts'].iloc[i]
            result.iloc[i, result.columns.get_loc('pnl')] = -commission * contracts

        elif position != 0:
            # Exit at close (intraday strategy)
            exit_price = df['close'].iloc[i]
            pnl = position * (exit_price - entry_price) * contract_size * contracts
            pnl -= commission * contracts  # Exit commission
            result.iloc[i, result.columns.get_loc('pnl')] = pnl

            position = 0
            entry_price = 0
            contracts = 0

    result['cumulative_pnl'] = result['pnl'].cumsum()

    return result


def session_dual_thrust(df: pd.DataFrame,
                        session_times: Dict[str, Tuple[str, str]],
                        lookback: int = 4,
                        k1: float = 0.5,
                        k2: float = 0.5) -> pd.DataFrame:
    """
    Dual Thrust for specific trading sessions

    Useful for futures with multiple sessions (day/night)

    Parameters:
    -----------
    df : Intraday DataFrame with datetime index
    session_times : Dict of session name to (start, end) times
    lookback : Days for range calculation
    k1, k2 : Threshold multipliers

    Returns:
    --------
    DataFrame with session-specific signals
    """
    result = df.copy()
    result['signal'] = 0
    result['session'] = 'other'

    # Identify sessions
    for session_name, (start, end) in session_times.items():
        mask = (df.index.time >= pd.to_datetime(start).time()) & \
               (df.index.time <= pd.to_datetime(end).time())
        result.loc[mask, 'session'] = session_name

    # Get daily data for range calculation
    daily = df.resample('D').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last'
    }).dropna()

    daily['range'] = calculate_dual_thrust_range(daily, lookback)

    # Apply Dual Thrust to each session
    for date in df.index.date:
        date_str = str(date)

        if date not in daily.index:
            continue

        date_idx = daily.index.get_loc(date)
        if date_idx < 1:
            continue

        # Use previous day's range
        range_val = daily['range'].iloc[date_idx - 1]

        for session_name, (start, end) in session_times.items():
            session_mask = (
                (result.index.date == date) &
                (result['session'] == session_name)
            )

            if not session_mask.any():
                continue

            session_data = result[session_mask]
            session_open = session_data['open'].iloc[0]

            upper = session_open + k1 * range_val
            lower = session_open - k2 * range_val

            # Apply signals within session
            long_mask = session_mask & (df['close'] > upper)
            short_mask = session_mask & (df['close'] < lower)

            result.loc[long_mask, 'signal'] = 1
            result.loc[short_mask, 'signal'] = -1

    return result
```

---

## Recommended Parameters

### By Market Type

| Market | Lookback | K1 | K2 | Notes |
|--------|----------|----|----|-------|
| Equity Index (ES, NQ) | 4 | 0.5 | 0.5 | Standard |
| Commodities (CL, GC) | 4-5 | 0.4 | 0.6 | Asymmetric for trends |
| Bonds (ZB, ZN) | 5 | 0.6 | 0.6 | Lower volatility |
| Currencies | 3 | 0.4 | 0.4 | Faster adaptation |

### By Volatility Regime

| Regime | K1 | K2 | Lookback |
|--------|----|----|----------|
| Low Vol | 0.3-0.4 | 0.3-0.4 | 5 |
| Normal | 0.5 | 0.5 | 4 |
| High Vol | 0.6-0.7 | 0.6-0.7 | 3 |

### Asymmetric K for Trend Following

```python
def adaptive_k_values(df: pd.DataFrame,
                      trend_period: int = 20) -> Tuple[float, float]:
    """
    Adjust K values based on trend

    Bullish trend: K1 < K2 (easier to go long)
    Bearish trend: K1 > K2 (easier to go short)
    """
    trend = df['close'].iloc[-1] - df['close'].rolling(trend_period).mean().iloc[-1]

    if trend > 0:
        return 0.4, 0.6  # Favor longs
    elif trend < 0:
        return 0.6, 0.4  # Favor shorts
    else:
        return 0.5, 0.5  # Neutral
```

---

## Advantages

1. **Simple**: Easy to understand and implement
2. **Adaptive**: Range adjusts to volatility automatically
3. **Flexible**: K values allow directional bias
4. **Proven**: Widely used in professional trading
5. **Intraday**: No overnight risk

## Limitations

1. **Choppy markets**: False breakouts in ranging conditions
2. **Gap risk**: Opening gaps can trigger immediate signals
3. **Parameter sensitivity**: K values need optimization
4. **Single day horizon**: Misses multi-day trends

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Same K for all markets | Suboptimal thresholds | Optimize per market |
| Ignoring trend | Trading against trend | Add trend filter |
| No stop loss | Large losses on reversals | Use ATR-based stops |
| Over-optimization | Curve fitting | Walk-forward validation |
| Ignoring transaction costs | Unprofitable in practice | Include realistic costs |

---

## Enhancements

### 1. Trend Filter
Only trade breakouts in trend direction

### 2. Time Filter
Avoid trading during low-liquidity periods

### 3. Volatility Filter
Skip signals when volatility is extreme

### 4. Volume Confirmation
Require volume spike on breakout

### 5. Multiple Timeframe
Confirm with higher timeframe trend

---

## References

1. Michael Chalek - Original Dual Thrust system

2. TB Quant Research - "Dual Thrust Strategy Analysis"

3. Chinese Futures Market - Widely documented in CTA literature

4. je-suis-tm/quant-trading - Python implementation
