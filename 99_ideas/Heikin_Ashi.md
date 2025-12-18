# Heikin-Ashi Candlesticks

## Overview

**Source:** Japanese trading technique (Heikin-Ashi = "average bar")
**Type:** Noise-filtered price visualization and trend following
**Key Concept:** Modified OHLC that smooths price action
**Adaptation:** Trend identification and entry timing for futures

Heikin-Ashi candlesticks transform standard OHLC data to filter noise and highlight trends. The modified candles make it easier to identify trend direction, reversals, and optimal entry/exit points.

---

## Core Concept

### Standard vs Heikin-Ashi

```
STANDARD CANDLESTICK:
Open  = Actual open price
High  = Actual high price
Low   = Actual low price
Close = Actual close price

HEIKIN-ASHI CANDLESTICK:
HA_Close = (Open + High + Low + Close) / 4
HA_Open  = (Previous HA_Open + Previous HA_Close) / 2
HA_High  = Max(High, HA_Open, HA_Close)
HA_Low   = Min(Low, HA_Open, HA_Close)
```

### Visual Characteristics

```
STRONG UPTREND:
- Green/white candles
- No lower shadow (or very small)
- Bodies getting larger

STRONG DOWNTREND:
- Red/black candles
- No upper shadow (or very small)
- Bodies getting larger

REVERSAL WARNING:
- Small body (doji-like)
- Shadows on both sides
- Color change imminent

CONSOLIDATION:
- Small bodies
- Alternating colors
- Shadows both directions
```

---

## Mathematical Framework

### Heikin-Ashi Formulas

```python
import numpy as np
import pandas as pd
from typing import Tuple

def calculate_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Heikin-Ashi candlesticks from OHLC data

    Parameters:
    -----------
    df : DataFrame with 'open', 'high', 'low', 'close' columns

    Returns:
    --------
    DataFrame with HA_open, HA_high, HA_low, HA_close columns
    """
    ha = pd.DataFrame(index=df.index)

    # HA Close = average of OHLC
    ha['ha_close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4

    # HA Open = average of previous HA Open and HA Close
    ha['ha_open'] = 0.0

    # First bar: use actual open or average
    ha.iloc[0, ha.columns.get_loc('ha_open')] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2

    # Subsequent bars
    for i in range(1, len(ha)):
        ha.iloc[i, ha.columns.get_loc('ha_open')] = (
            ha['ha_open'].iloc[i-1] + ha['ha_close'].iloc[i-1]
        ) / 2

    # HA High = max of actual high, HA open, HA close
    ha['ha_high'] = pd.concat([
        df['high'], ha['ha_open'], ha['ha_close']
    ], axis=1).max(axis=1)

    # HA Low = min of actual low, HA open, HA close
    ha['ha_low'] = pd.concat([
        df['low'], ha['ha_open'], ha['ha_close']
    ], axis=1).min(axis=1)

    return ha


def heikin_ashi_vectorized(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized (faster) Heikin-Ashi calculation

    Uses exponential smoothing approximation for HA Open
    """
    ha = pd.DataFrame(index=df.index)

    # HA Close
    ha['ha_close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4

    # HA Open (exponential approximation)
    # True HA Open requires iteration, but EMA(2) is close
    ha['ha_open'] = ha['ha_close'].ewm(span=2, adjust=False).mean().shift(1)
    ha.iloc[0, ha.columns.get_loc('ha_open')] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2

    # HA High and Low
    ha['ha_high'] = pd.concat([
        df['high'], ha['ha_open'], ha['ha_close']
    ], axis=1).max(axis=1)

    ha['ha_low'] = pd.concat([
        df['low'], ha['ha_open'], ha['ha_close']
    ], axis=1).min(axis=1)

    return ha
```

### Trend and Pattern Detection

```python
def heikin_ashi_signals(ha: pd.DataFrame) -> pd.DataFrame:
    """
    Extract trading signals from Heikin-Ashi candles

    Parameters:
    -----------
    ha : DataFrame with HA OHLC columns

    Returns:
    --------
    DataFrame with trend and signal columns
    """
    signals = pd.DataFrame(index=ha.index)

    # Candle color
    signals['bullish'] = ha['ha_close'] > ha['ha_open']

    # Body size (normalized)
    body = abs(ha['ha_close'] - ha['ha_open'])
    typical_body = body.rolling(20).mean()
    signals['body_size'] = body / typical_body

    # Upper shadow
    signals['upper_shadow'] = ha['ha_high'] - pd.concat([
        ha['ha_open'], ha['ha_close']
    ], axis=1).max(axis=1)

    # Lower shadow
    signals['lower_shadow'] = pd.concat([
        ha['ha_open'], ha['ha_close']
    ], axis=1).min(axis=1) - ha['ha_low']

    # Shadow ratio
    total_range = ha['ha_high'] - ha['ha_low']
    signals['upper_shadow_pct'] = signals['upper_shadow'] / total_range
    signals['lower_shadow_pct'] = signals['lower_shadow'] / total_range

    # Trend strength indicators
    # Strong uptrend: bullish with no lower shadow
    signals['strong_bullish'] = (
        signals['bullish'] &
        (signals['lower_shadow_pct'] < 0.1) &
        (signals['body_size'] > 0.8)
    )

    # Strong downtrend: bearish with no upper shadow
    signals['strong_bearish'] = (
        ~signals['bullish'] &
        (signals['upper_shadow_pct'] < 0.1) &
        (signals['body_size'] > 0.8)
    )

    # Reversal warning: small body with shadows
    signals['reversal_warning'] = (
        (signals['body_size'] < 0.5) &
        (signals['upper_shadow_pct'] > 0.2) &
        (signals['lower_shadow_pct'] > 0.2)
    )

    # Trend direction
    signals['trend'] = 0
    signals.loc[signals['strong_bullish'], 'trend'] = 1
    signals.loc[signals['strong_bearish'], 'trend'] = -1

    return signals


def consecutive_candles(signals: pd.DataFrame,
                        min_count: int = 3) -> pd.DataFrame:
    """
    Count consecutive bullish/bearish candles

    Parameters:
    -----------
    signals : DataFrame with 'bullish' column
    min_count : Minimum consecutive candles for trend

    Returns:
    --------
    DataFrame with consecutive counts
    """
    result = signals.copy()

    # Count consecutive bullish
    bull_groups = (~signals['bullish']).cumsum()
    result['consec_bullish'] = signals.groupby(bull_groups)['bullish'].cumsum()
    result.loc[~signals['bullish'], 'consec_bullish'] = 0

    # Count consecutive bearish
    bear_groups = signals['bullish'].cumsum()
    result['consec_bearish'] = (~signals['bullish']).groupby(bear_groups).cumsum()
    result.loc[signals['bullish'], 'consec_bearish'] = 0

    # Confirmed trends
    result['confirmed_uptrend'] = result['consec_bullish'] >= min_count
    result['confirmed_downtrend'] = result['consec_bearish'] >= min_count

    return result
```

---

## Implementation

### Complete Trading Strategy

```python
class HeikinAshiStrategy:
    """
    Heikin-Ashi based trading system

    Features:
    - Trend identification
    - Entry on confirmed trends
    - Exit on reversal warnings
    - ATR-based position sizing
    """

    def __init__(self,
                 confirmation_candles: int = 3,
                 exit_reversal_count: int = 2,
                 atr_period: int = 14,
                 stop_atr_mult: float = 2.0):
        """
        Parameters:
        -----------
        confirmation_candles : Consecutive candles to confirm trend
        exit_reversal_count : Reversal warnings before exit
        atr_period : ATR calculation period
        stop_atr_mult : ATR multiplier for stop loss
        """
        self.confirmation_candles = confirmation_candles
        self.exit_reversal_count = exit_reversal_count
        self.atr_period = atr_period
        self.stop_atr_mult = stop_atr_mult

    def calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Average True Range"""
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(self.atr_period).mean()

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals

        Parameters:
        -----------
        df : OHLCV DataFrame

        Returns:
        --------
        DataFrame with signals and positions
        """
        # Calculate Heikin-Ashi
        ha = calculate_heikin_ashi(df)

        # Get HA signals
        ha_signals = heikin_ashi_signals(ha)
        ha_signals = consecutive_candles(ha_signals, self.confirmation_candles)

        # ATR for stops
        atr = self.calculate_atr(df)

        # Build result
        result = pd.DataFrame(index=df.index)
        result['close'] = df['close']
        result['ha_close'] = ha['ha_close']
        result['atr'] = atr
        result['bullish'] = ha_signals['bullish']
        result['consec_bullish'] = ha_signals['consec_bullish']
        result['consec_bearish'] = ha_signals['consec_bearish']
        result['reversal_warning'] = ha_signals['reversal_warning']

        # Signal generation
        result['signal'] = 0
        result['position'] = 0
        result['stop_loss'] = np.nan

        position = 0
        entry_price = 0
        stop_loss = 0
        reversal_count = 0

        for i in range(self.confirmation_candles, len(result)):
            # Check for reversal warnings
            if result['reversal_warning'].iloc[i]:
                reversal_count += 1
            else:
                reversal_count = 0

            if position == 0:
                # Entry conditions
                if result['consec_bullish'].iloc[i] >= self.confirmation_candles:
                    # Long entry
                    position = 1
                    entry_price = df['close'].iloc[i]
                    stop_loss = entry_price - self.stop_atr_mult * atr.iloc[i]
                    result.iloc[i, result.columns.get_loc('signal')] = 1
                    reversal_count = 0

                elif result['consec_bearish'].iloc[i] >= self.confirmation_candles:
                    # Short entry
                    position = -1
                    entry_price = df['close'].iloc[i]
                    stop_loss = entry_price + self.stop_atr_mult * atr.iloc[i]
                    result.iloc[i, result.columns.get_loc('signal')] = -1
                    reversal_count = 0

            elif position == 1:
                # Long exit conditions
                if (df['close'].iloc[i] < stop_loss or
                    reversal_count >= self.exit_reversal_count or
                    result['consec_bearish'].iloc[i] >= self.confirmation_candles):
                    position = 0
                    result.iloc[i, result.columns.get_loc('signal')] = -1
                else:
                    # Trail stop
                    new_stop = df['close'].iloc[i] - self.stop_atr_mult * atr.iloc[i]
                    stop_loss = max(stop_loss, new_stop)

            elif position == -1:
                # Short exit conditions
                if (df['close'].iloc[i] > stop_loss or
                    reversal_count >= self.exit_reversal_count or
                    result['consec_bullish'].iloc[i] >= self.confirmation_candles):
                    position = 0
                    result.iloc[i, result.columns.get_loc('signal')] = 1
                else:
                    # Trail stop
                    new_stop = df['close'].iloc[i] + self.stop_atr_mult * atr.iloc[i]
                    stop_loss = min(stop_loss, new_stop)

            result.iloc[i, result.columns.get_loc('position')] = position
            result.iloc[i, result.columns.get_loc('stop_loss')] = stop_loss if position != 0 else np.nan

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Backtest the strategy

        Parameters:
        -----------
        df : OHLCV DataFrame

        Returns:
        --------
        DataFrame with backtest results
        """
        signals = self.generate_signals(df)

        # Calculate returns
        returns = df['close'].pct_change()
        signals['strategy_return'] = signals['position'].shift(1) * returns

        # Cumulative returns
        signals['cumulative'] = (1 + signals['strategy_return'].fillna(0)).cumprod()
        signals['buy_hold'] = (1 + returns.fillna(0)).cumprod()

        # Metrics
        strategy_returns = signals['strategy_return'].dropna()
        sharpe = strategy_returns.mean() / strategy_returns.std() * np.sqrt(252)
        max_dd = (signals['cumulative'] / signals['cumulative'].expanding().max() - 1).min()

        print(f"=== Heikin-Ashi Strategy Results ===")
        print(f"Total Return: {(signals['cumulative'].iloc[-1] - 1) * 100:.2f}%")
        print(f"Buy & Hold: {(signals['buy_hold'].iloc[-1] - 1) * 100:.2f}%")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd * 100:.2f}%")

        return signals
```

---

## Adapting for Futures

### Futures-Specific Enhancements

```python
def futures_heikin_ashi(df: pd.DataFrame,
                        session_col: str = None,
                        contract_size: float = 1.0,
                        tick_size: float = 0.01) -> pd.DataFrame:
    """
    Heikin-Ashi adapted for futures trading

    Parameters:
    -----------
    df : OHLCV DataFrame
    session_col : Column for session identification
    contract_size : Contract multiplier
    tick_size : Minimum price movement

    Returns:
    --------
    DataFrame with futures-adapted signals
    """
    # Calculate HA
    ha = calculate_heikin_ashi(df)
    signals = heikin_ashi_signals(ha)

    result = pd.DataFrame(index=df.index)
    result['close'] = df['close']
    result['ha_close'] = ha['ha_close']
    result['ha_open'] = ha['ha_open']

    # Volume confirmation (if available)
    if 'volume' in df.columns:
        vol_ma = df['volume'].rolling(20).mean()
        result['volume_confirm'] = df['volume'] > vol_ma

        # Only trust signals with volume
        signals['strong_bullish'] = signals['strong_bullish'] & result['volume_confirm']
        signals['strong_bearish'] = signals['strong_bearish'] & result['volume_confirm']

    # Session-based analysis
    if session_col and session_col in df.columns:
        # Reset HA at session start (optional)
        result['session'] = df[session_col]
        result['session_start'] = result['session'] != result['session'].shift(1)

    # ATR for position sizing
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result['atr'] = tr.rolling(14).mean()

    # Position sizing (risk-based)
    risk_per_trade = 500  # dollars
    result['contracts'] = np.floor(
        risk_per_trade / (result['atr'] * contract_size * 2)
    ).clip(1, 10)

    # Signals
    result['signal'] = 0
    result.loc[signals['strong_bullish'], 'signal'] = 1
    result.loc[signals['strong_bearish'], 'signal'] = -1

    # Round entries to tick size
    result['entry_price'] = (df['close'] // tick_size * tick_size)

    return result


def multi_timeframe_ha(df_low: pd.DataFrame,
                       df_high: pd.DataFrame,
                       low_tf_name: str = '5min',
                       high_tf_name: str = '1H') -> pd.DataFrame:
    """
    Multi-timeframe Heikin-Ashi analysis

    Use higher TF for direction, lower TF for entry

    Parameters:
    -----------
    df_low : Lower timeframe OHLCV
    df_high : Higher timeframe OHLCV
    low_tf_name : Label for lower TF
    high_tf_name : Label for higher TF

    Returns:
    --------
    DataFrame with MTF signals
    """
    # Calculate HA for both timeframes
    ha_low = calculate_heikin_ashi(df_low)
    ha_high = calculate_heikin_ashi(df_high)

    # Signals for both
    signals_low = heikin_ashi_signals(ha_low)
    signals_high = heikin_ashi_signals(ha_high)

    # Resample higher TF to match lower TF index
    signals_high_resampled = signals_high.reindex(
        df_low.index, method='ffill'
    )

    result = pd.DataFrame(index=df_low.index)
    result[f'{low_tf_name}_bullish'] = signals_low['bullish']
    result[f'{high_tf_name}_bullish'] = signals_high_resampled['bullish']

    # Only trade when both TFs agree
    result['aligned_long'] = (
        result[f'{low_tf_name}_bullish'] &
        result[f'{high_tf_name}_bullish']
    )
    result['aligned_short'] = (
        ~result[f'{low_tf_name}_bullish'] &
        ~result[f'{high_tf_name}_bullish']
    )

    # Entry signals
    result['signal'] = 0
    result.loc[result['aligned_long'] & ~result['aligned_long'].shift(1).fillna(False), 'signal'] = 1
    result.loc[result['aligned_short'] & ~result['aligned_short'].shift(1).fillna(False), 'signal'] = -1

    return result
```

---

## Recommended Parameters

### Confirmation Settings

| Timeframe | Confirmation Candles | Exit Reversal Count |
|-----------|---------------------|---------------------|
| Daily | 3 | 2 |
| 4H | 3 | 2 |
| 1H | 4 | 2 |
| 15min | 5 | 3 |
| 5min | 6 | 3 |

### By Market Type

| Market | ATR Mult | Min Candles | Notes |
|--------|----------|-------------|-------|
| ES/NQ | 2.0 | 3 | Standard |
| GC/SI | 1.5 | 4 | More volatile |
| CL | 2.5 | 3 | High volatility |
| ZB/ZN | 1.5 | 4 | Lower volatility |

---

## Advantages

1. **Noise filtering**: Smooths out minor fluctuations
2. **Clear trends**: Easy to identify direction visually
3. **Early reversals**: Warnings before actual reversal
4. **Universal**: Works on any timeframe/market
5. **Simple rules**: Clear entry/exit criteria

## Limitations

1. **Lagging**: Smoothing introduces delay
2. **False signals**: Choppy markets cause whipsaws
3. **Not for scalping**: Too slow for very short-term
4. **Modified prices**: Can't use HA prices for orders
5. **Gaps**: Overnight gaps affect calculations

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Trading HA prices | HA prices are modified | Use real prices for orders |
| No confirmation | False signals in chop | Require consecutive candles |
| Ignoring volume | Low conviction signals | Add volume confirmation |
| Single timeframe | Missing context | Use MTF analysis |
| No stop loss | Large losses | Always use ATR-based stops |

---

## Combination Strategies

### HA + Moving Average

```python
def ha_with_ma(df: pd.DataFrame,
               ma_period: int = 20) -> pd.DataFrame:
    """
    Combine Heikin-Ashi with Moving Average filter

    Only trade HA signals in direction of MA trend
    """
    ha = calculate_heikin_ashi(df)
    signals = heikin_ashi_signals(ha)

    ma = df['close'].rolling(ma_period).mean()
    trend_up = df['close'] > ma
    trend_down = df['close'] < ma

    result = pd.DataFrame(index=df.index)
    result['ha_bullish'] = signals['bullish']
    result['ma_trend_up'] = trend_up

    # Only long when HA bullish AND above MA
    result['long_signal'] = signals['strong_bullish'] & trend_up

    # Only short when HA bearish AND below MA
    result['short_signal'] = signals['strong_bearish'] & trend_down

    return result
```

---

## References

1. Valcu, D. (2004) - "Using Heikin-Ashi Technique"

2. je-suis-tm/quant-trading - Python implementation

3. Various Japanese trading literature on Heikin-Ashi methodology

4. Bulkowski, T. - Pattern analysis with modified candlesticks
