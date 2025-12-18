# Diffusion Indicator (Market Breadth)

## Overview

**Source:** Chinese quantitative research on market breadth
**Original Application:** A-Share index timing (CSI 300)
**Adaptation:** Futures sector rotation and market regime detection

The Diffusion Indicator measures **market breadth** - the percentage of constituents in an index that are in a bullish state. It's a contrarian indicator: extreme breadth often precedes reversals.

---

## Core Concept

### The Intuition

- **High breadth**: When most stocks are bullish, the market is fragile and likely to reverse down
- **Low breadth**: When few stocks are bullish, the market is oversold and likely to reverse up
- **Breadth divergence**: When the index rises but breadth falls, the rally is weak

### Mathematical Foundation

```
Diffusion = (# stocks in bullish state) / (total # stocks)

Bullish state can be defined by:
- Price > N-day MA
- ROC > 0
- K > D (Stochastic)
- RSI > 70
- Price > N-day high
```

### Signal Generation

Two-pass smoothing creates fast/slow crossover signals:

```
Fast Line = MA(Diffusion, N1)
Slow Line = MA(Fast Line, N2)

Buy: Fast Line crosses above Slow Line
Sell: Fast Line crosses below Slow Line
```

---

## Implementation

### Basic Diffusion Calculator

```python
import numpy as np
import pandas as pd
from typing import Callable, Dict

def calculate_diffusion(price_df: pd.DataFrame,
                        indicator_func: Callable,
                        threshold: float = None,
                        weights: pd.DataFrame = None) -> pd.Series:
    """
    Calculate diffusion indicator for multiple assets

    Parameters:
    -----------
    price_df : DataFrame with columns as asset prices, index as dates
    indicator_func : Function that returns True/False for bullish state
    threshold : Optional threshold for indicator comparison
    weights : Optional market cap weights (same shape as price_df)

    Returns:
    --------
    Series of diffusion values (0 to 1)
    """
    # Apply indicator to each column
    bullish_df = price_df.apply(indicator_func)

    if weights is not None:
        # Market-cap weighted diffusion
        weights_normalized = weights.div(weights.sum(axis=1), axis=0)
        diffusion = (bullish_df * weights_normalized).sum(axis=1)
    else:
        # Equal-weighted diffusion
        diffusion = bullish_df.mean(axis=1)

    return diffusion


def ma_based_diffusion(price_df: pd.DataFrame,
                       ma_window: int = 60,
                       weights: pd.DataFrame = None) -> pd.Series:
    """
    Diffusion based on price vs N-day moving average

    Bullish: Price > MA(N)
    """
    ma_df = price_df.rolling(ma_window).mean()
    bullish_df = price_df > ma_df

    if weights is not None:
        weights_norm = weights.div(weights.sum(axis=1), axis=0)
        return (bullish_df * weights_norm).sum(axis=1)
    else:
        return bullish_df.mean(axis=1)


def roc_based_diffusion(price_df: pd.DataFrame,
                        roc_window: int = 60,
                        weights: pd.DataFrame = None) -> pd.Series:
    """
    Diffusion based on Rate of Change

    Bullish: ROC(N) > 0
    """
    roc_df = price_df.pct_change(roc_window)
    bullish_df = roc_df > 0

    if weights is not None:
        weights_norm = weights.div(weights.sum(axis=1), axis=0)
        return (bullish_df * weights_norm).sum(axis=1)
    else:
        return bullish_df.mean(axis=1)


def stochastic_based_diffusion(high_df: pd.DataFrame,
                               low_df: pd.DataFrame,
                               close_df: pd.DataFrame,
                               k_period: int = 14,
                               d_period: int = 3,
                               weights: pd.DataFrame = None) -> pd.Series:
    """
    Diffusion based on Stochastic (K > D)

    Bullish: %K > %D
    """
    def calc_stochastic(high, low, close, k_period, d_period):
        lowest_low = low.rolling(k_period).min()
        highest_high = high.rolling(k_period).max()
        k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        d = k.rolling(d_period).mean()
        return k, d

    bullish_list = []
    for col in close_df.columns:
        k, d = calc_stochastic(
            high_df[col], low_df[col], close_df[col],
            k_period, d_period
        )
        bullish_list.append(k > d)

    bullish_df = pd.concat(bullish_list, axis=1)
    bullish_df.columns = close_df.columns

    if weights is not None:
        weights_norm = weights.div(weights.sum(axis=1), axis=0)
        return (bullish_df * weights_norm).sum(axis=1)
    else:
        return bullish_df.mean(axis=1)


def rsi_based_diffusion(price_df: pd.DataFrame,
                        rsi_window: int = 14,
                        bull_threshold: float = 70,
                        weights: pd.DataFrame = None) -> pd.Series:
    """
    Diffusion based on RSI threshold

    Bullish: RSI > threshold (default 70)
    """
    def calc_rsi(prices, window):
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    rsi_df = price_df.apply(lambda x: calc_rsi(x, rsi_window))
    bullish_df = rsi_df > bull_threshold

    if weights is not None:
        weights_norm = weights.div(weights.sum(axis=1), axis=0)
        return (bullish_df * weights_norm).sum(axis=1)
    else:
        return bullish_df.mean(axis=1)


def breakout_based_diffusion(price_df: pd.DataFrame,
                             lookback: int = 20,
                             weights: pd.DataFrame = None) -> pd.Series:
    """
    Diffusion based on N-day high breakout

    Bullish: Close > N-day rolling max (excluding today)
    """
    rolling_high = price_df.shift(1).rolling(lookback).max()
    bullish_df = price_df > rolling_high

    if weights is not None:
        weights_norm = weights.div(weights.sum(axis=1), axis=0)
        return (bullish_df * weights_norm).sum(axis=1)
    else:
        return bullish_df.mean(axis=1)
```

### Signal Generation with Crossover

```python
class DiffusionSignalGenerator:
    """
    Generate trading signals from diffusion indicator

    Uses two-pass smoothing for fast/slow crossover signals
    """

    def __init__(self,
                 fast_window: int = 20,
                 slow_window: int = 10,
                 smoothing_method: str = 'sma'):
        """
        Parameters:
        -----------
        fast_window : N1 - first smoothing window
        slow_window : N2 - second smoothing window (applied to fast line)
        smoothing_method : 'sma', 'ema', or 'wma'
        """
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.smoothing_method = smoothing_method

    def _smooth(self, series: pd.Series, window: int) -> pd.Series:
        """Apply smoothing based on method"""
        if self.smoothing_method == 'sma':
            return series.rolling(window).mean()
        elif self.smoothing_method == 'ema':
            return series.ewm(span=window, adjust=False).mean()
        elif self.smoothing_method == 'wma':
            weights = np.arange(1, window + 1)
            return series.rolling(window).apply(
                lambda x: np.dot(x, weights) / weights.sum()
            )
        else:
            raise ValueError(f"Unknown smoothing method: {self.smoothing_method}")

    def generate_signals(self, diffusion: pd.Series) -> pd.DataFrame:
        """
        Generate crossover signals

        Returns:
        --------
        DataFrame with fast_line, slow_line, signal, position
        """
        result = pd.DataFrame(index=diffusion.index)
        result['diffusion'] = diffusion

        # Two-pass smoothing
        result['fast_line'] = self._smooth(diffusion, self.fast_window)
        result['slow_line'] = self._smooth(result['fast_line'], self.slow_window)

        # Crossover detection
        result['above'] = result['fast_line'] > result['slow_line']
        result['cross_up'] = result['above'] & ~result['above'].shift(1)
        result['cross_down'] = ~result['above'] & result['above'].shift(1)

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
```

---

## Complete Trading System

```python
class DiffusionTradingSystem:
    """
    Complete diffusion-based market timing system

    Supports multiple underlying indicators and weighting schemes
    """

    def __init__(self,
                 indicator_type: str = 'ma',
                 indicator_window: int = 60,
                 fast_smooth: int = 20,
                 slow_smooth: int = 10,
                 use_weights: bool = True,
                 method: str = 'long'):
        """
        Parameters:
        -----------
        indicator_type : 'ma', 'roc', 'stochastic', 'rsi', 'breakout'
        indicator_window : Window for underlying indicator
        fast_smooth : N1 window
        slow_smooth : N2 window
        use_weights : Use market-cap weighting
        method : 'long', 'short', or 'ls' (long-short)
        """
        self.indicator_type = indicator_type
        self.indicator_window = indicator_window
        self.fast_smooth = fast_smooth
        self.slow_smooth = slow_smooth
        self.use_weights = use_weights
        self.method = method

    def calculate_diffusion(self,
                            price_df: pd.DataFrame,
                            weights_df: pd.DataFrame = None) -> pd.Series:
        """Calculate diffusion based on indicator type"""
        weights = weights_df if self.use_weights else None

        if self.indicator_type == 'ma':
            return ma_based_diffusion(price_df, self.indicator_window, weights)
        elif self.indicator_type == 'roc':
            return roc_based_diffusion(price_df, self.indicator_window, weights)
        elif self.indicator_type == 'breakout':
            return breakout_based_diffusion(price_df, self.indicator_window, weights)
        else:
            raise ValueError(f"Unknown indicator type: {self.indicator_type}")

    def backtest(self,
                 index_prices: pd.Series,
                 constituent_prices: pd.DataFrame,
                 weights: pd.DataFrame = None) -> pd.DataFrame:
        """
        Backtest diffusion timing strategy

        Parameters:
        -----------
        index_prices : Index level series (for trading)
        constituent_prices : Constituent prices (for diffusion calculation)
        weights : Market-cap weights

        Returns:
        --------
        DataFrame with backtest results
        """
        # Calculate diffusion
        diffusion = self.calculate_diffusion(constituent_prices, weights)

        # Generate signals
        signal_gen = DiffusionSignalGenerator(
            self.fast_smooth, self.slow_smooth
        )
        signals = signal_gen.generate_signals(diffusion)

        # Align with index
        result = signals.copy()
        result['index_price'] = index_prices

        # Calculate returns
        result['index_return'] = index_prices.pct_change()

        if self.method == 'long':
            result['strategy_return'] = result['position'].shift(1) * result['index_return']
        elif self.method == 'short':
            result['strategy_return'] = -result['position'].shift(1) * result['index_return']
        else:  # long-short
            # Need to run both and combine
            result['strategy_return'] = result['position'].shift(1) * result['index_return']

        # Cumulative returns
        result['cumulative'] = (1 + result['strategy_return'].fillna(0)).cumprod()
        result['benchmark'] = (1 + result['index_return'].fillna(0)).cumprod()

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        benchmark_return = result['benchmark'].iloc[-1] - 1

        sharpe = (result['strategy_return'].mean() /
                  result['strategy_return'].std() * np.sqrt(252))
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        # Trade statistics
        trades = (result['position'].diff().fillna(0) != 0).sum() // 2
        winning_trades = len([1 for i in range(len(result)-1)
                              if result['position'].iloc[i] == 1 and
                              result['strategy_return'].iloc[i+1] > 0])

        print(f"=== Diffusion Timing Backtest ({self.indicator_type.upper()}) ===")
        print(f"Strategy Return: {total_return:.2%}")
        print(f"Benchmark Return: {benchmark_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")
        print(f"Number of Trades: {trades}")

        return result
```

---

## Parameter Optimization

```python
def grid_search_diffusion(price_df: pd.DataFrame,
                          index_prices: pd.Series,
                          indicator_type: str = 'ma',
                          n_range: range = range(60, 180, 20),
                          n1_range: range = range(20, 160, 20),
                          n2_range: range = range(10, 80, 10)) -> pd.DataFrame:
    """
    Grid search for optimal diffusion parameters

    Parameters:
    -----------
    price_df : Constituent prices
    index_prices : Index prices for backtesting
    indicator_type : Type of diffusion indicator
    n_range : Range for indicator window
    n1_range : Range for fast smoothing
    n2_range : Range for slow smoothing

    Returns:
    --------
    DataFrame with results for each parameter combination
    """
    results = []

    for N in n_range:
        for N1 in n1_range:
            if N1 >= N:
                continue
            for N2 in n2_range:
                if N2 >= N1:
                    continue

                try:
                    system = DiffusionTradingSystem(
                        indicator_type=indicator_type,
                        indicator_window=N,
                        fast_smooth=N1,
                        slow_smooth=N2,
                        method='long'
                    )

                    bt = system.backtest(index_prices, price_df)

                    total_return = bt['cumulative'].iloc[-1] - 1
                    sharpe = (bt['strategy_return'].mean() /
                              bt['strategy_return'].std() * np.sqrt(252))
                    max_dd = (bt['cumulative'] / bt['cumulative'].cummax() - 1).min()

                    results.append({
                        'N': N,
                        'N1': N1,
                        'N2': N2,
                        'Return': total_return,
                        'Sharpe': sharpe,
                        'MaxDD': max_dd,
                        'Return/DD': total_return / abs(max_dd)
                    })
                except:
                    continue

    return pd.DataFrame(results).sort_values('Sharpe', ascending=False)
```

---

## Adapting for Futures

### Sector/Asset Class Diffusion

For futures, apply diffusion across related instruments:

```python
def futures_sector_diffusion(price_dict: Dict[str, pd.DataFrame],
                             indicator_window: int = 20) -> pd.DataFrame:
    """
    Calculate diffusion across futures sectors

    Parameters:
    -----------
    price_dict : Dict of {symbol: OHLCV DataFrame}
    indicator_window : MA window for bullish determination

    Returns:
    --------
    DataFrame with diffusion for each sector
    """
    sectors = {
        'equity_index': ['ES', 'NQ', 'YM', 'RTY'],
        'energy': ['CL', 'NG', 'RB', 'HO'],
        'metals': ['GC', 'SI', 'HG', 'PL'],
        'rates': ['ZB', 'ZN', 'ZF', 'ZT'],
        'currencies': ['6E', '6J', '6B', '6A'],
        'agriculture': ['ZC', 'ZS', 'ZW', 'ZM']
    }

    result = pd.DataFrame()

    for sector_name, symbols in sectors.items():
        # Get prices for available symbols
        sector_prices = {}
        for sym in symbols:
            if sym in price_dict:
                sector_prices[sym] = price_dict[sym]['close']

        if len(sector_prices) > 0:
            price_df = pd.DataFrame(sector_prices)
            result[sector_name] = ma_based_diffusion(price_df, indicator_window)

    return result


def cross_sector_signal(sector_diffusion: pd.DataFrame,
                        fast_window: int = 10,
                        slow_window: int = 5) -> pd.DataFrame:
    """
    Generate cross-sector rotation signals

    Go long sectors with rising diffusion, avoid falling
    """
    result = sector_diffusion.copy()

    for col in sector_diffusion.columns:
        fast = sector_diffusion[col].rolling(fast_window).mean()
        slow = fast.rolling(slow_window).mean()
        result[f'{col}_signal'] = np.where(fast > slow, 1, 0)

    return result
```

### Single Instrument Breadth Proxy

For single futures contracts, use multi-timeframe breadth:

```python
def mtf_breadth_proxy(df: pd.DataFrame,
                      windows: list = [5, 10, 20, 50, 100]) -> pd.Series:
    """
    Multi-timeframe breadth proxy for single instrument

    Counts how many MA periods the price is above

    Parameters:
    -----------
    df : OHLCV DataFrame
    windows : List of MA windows to check

    Returns:
    --------
    Breadth proxy (0 to 1)
    """
    close = df['close']
    bullish_count = pd.Series(0, index=close.index)

    for window in windows:
        ma = close.rolling(window).mean()
        bullish_count += (close > ma).astype(int)

    breadth = bullish_count / len(windows)

    return breadth


def futures_diffusion_timing(df: pd.DataFrame,
                             breadth_windows: list = [5, 10, 20, 50],
                             fast_smooth: int = 10,
                             slow_smooth: int = 5) -> pd.DataFrame:
    """
    Diffusion-style timing for single futures contract

    Uses multi-timeframe MA breadth as proxy
    """
    result = df.copy()

    # Calculate breadth proxy
    result['breadth'] = mtf_breadth_proxy(df, breadth_windows)

    # Smooth for signals
    result['fast'] = result['breadth'].rolling(fast_smooth).mean()
    result['slow'] = result['fast'].rolling(slow_smooth).mean()

    # Signal
    result['signal'] = np.where(result['fast'] > result['slow'], 1, -1)

    return result
```

---

## Recommended Parameters

### Equities (Daily) - Original Research

| Indicator | N | N1 | N2 | Notes |
|-----------|---|----|----|-------|
| MA | 160 | 150 | 25 | Equal weight |
| MA | 160 | 80 | 30 | Market-cap weight |
| ROC | 100 | 90 | 30 | Equal weight |
| KDJ | 270 | 240 | 195 | Market-cap weight |
| Breakout | 230 | 220 | 15 | Market-cap weight |

### Futures (Daily)

| Sector | N | N1 | N2 | Notes |
|--------|---|----|----|----|
| Equity Index | 20 | 15 | 5 | Fast for index futures |
| Energy | 30 | 20 | 10 | Medium speed |
| Metals | 40 | 25 | 10 | Slower, trending |
| Agriculture | 30 | 20 | 10 | Medium speed |

### Single Instrument (Hourly)

| Instrument | Breadth Windows | Fast | Slow |
|------------|-----------------|------|------|
| ES/MES | [5, 10, 20, 50] | 10 | 5 |
| NQ/MNQ | [5, 10, 15, 30] | 8 | 4 |
| GC/MGC | [10, 20, 40, 80] | 15 | 7 |
| CL/MCL | [5, 10, 20, 40] | 10 | 5 |

---

## Signal Interpretation

| Diffusion Level | Interpretation | Action |
|-----------------|----------------|--------|
| **Very High (>80%)** | Extremely overbought, crowded | Contrarian: prepare for reversal |
| **High (60-80%)** | Bullish but elevated | Trend following with caution |
| **Medium (40-60%)** | Neutral, no clear signal | Wait or reduce position |
| **Low (20-40%)** | Bearish but oversold potential | Watch for reversal |
| **Very Low (<20%)** | Extremely oversold | Contrarian: prepare for rally |

| Crossover Type | Signal | Confidence |
|----------------|--------|------------|
| Fast crosses above Slow | Bullish | Higher if from low levels |
| Fast crosses below Slow | Bearish | Higher if from high levels |
| Divergence (index up, breadth down) | Warning | Rally is weakening |
| Divergence (index down, breadth up) | Positive | Decline may be ending |

---

## Advantages

1. **Leading indicator**: Often leads price by showing participation
2. **Contrarian signal**: Extreme readings indicate reversals
3. **Divergence detection**: Shows quality of moves
4. **Multiple methods**: Can use various underlying indicators
5. **Scalable**: Works for sectors, indices, or single instruments

## Limitations

1. **Data requirements**: Needs constituent data for true breadth
2. **Lag**: Smoothing adds delay
3. **Parameter sensitivity**: Many parameters to optimize
4. **Market regime**: Works better in mean-reverting environments

---

## Combining with Other Indicators

```python
def diffusion_with_trend_filter(df: pd.DataFrame,
                                diffusion: pd.Series,
                                trend_ma: int = 50) -> pd.DataFrame:
    """
    Combine diffusion with trend filter

    Only take contrarian long signals in uptrend
    Only take contrarian short signals in downtrend
    """
    result = df.copy()
    result['diffusion'] = diffusion
    result['trend_ma'] = df['close'].rolling(trend_ma).mean()
    result['in_uptrend'] = df['close'] > result['trend_ma']

    # Diffusion extremes
    result['oversold'] = diffusion < 0.2
    result['overbought'] = diffusion > 0.8

    # Filtered signals
    result['signal'] = np.where(
        result['oversold'] & result['in_uptrend'], 1,  # Buy dips in uptrend
        np.where(
            result['overbought'] & ~result['in_uptrend'], -1,  # Sell rallies in downtrend
            0
        )
    )

    return result
```

---

## References

1. Chinese Quantitative Research - "Diffusion Indicator for Market Timing"

2. Market Breadth Analysis - Advance/Decline Line concepts

3. McClellan Oscillator - Related breadth indicator

4. Arms Index (TRIN) - Volume-weighted breadth measure
