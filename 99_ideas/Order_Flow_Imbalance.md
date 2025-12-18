# Order Flow Imbalance (OFI)

## Overview

**Source:** Market microstructure research (Cont, Stoikov, Talreja 2010; Cartea, Jaimungal)
**Type:** High-frequency alpha signal from order book dynamics
**Application:** Short-term price prediction, market making, execution optimization
**Adaptation:** Futures scalping and intraday momentum

Order Flow Imbalance measures the net pressure from buy vs sell orders at the best bid/ask. It's one of the most powerful microstructure signals for predicting short-term price movements.

---

## Core Concept

### What OFI Measures

```
Order Flow Imbalance captures:
1. Changes in best bid quantity (buying pressure)
2. Changes in best ask quantity (selling pressure)
3. Net imbalance predicts short-term price direction

Intuition:
- More buy orders arriving → price likely to go UP
- More sell orders arriving → price likely to go DOWN
- Imbalance at the top of book is most predictive
```

### The Mathematics

```
At each time t, track:
- B_t = Best bid quantity
- A_t = Best ask quantity
- P_b = Best bid price
- P_a = Best ask price

Order Flow Imbalance (OFI):
OFI_t = ΔB_t × I(P_b unchanged or up) - ΔA_t × I(P_a unchanged or down)

Where:
- ΔB_t = B_t - B_{t-1} (change in bid quantity)
- ΔA_t = A_t - A_{t-1} (change in ask quantity)
- I() = indicator function

Cumulative OFI over window:
OFI_cumulative = Σ OFI_t
```

---

## Implementation

### Basic Order Flow Imbalance

```python
import numpy as np
import pandas as pd
from typing import Tuple, Dict

def calculate_ofi(bid_qty: pd.Series,
                  ask_qty: pd.Series,
                  bid_price: pd.Series,
                  ask_price: pd.Series) -> pd.Series:
    """
    Calculate Order Flow Imbalance

    Parameters:
    -----------
    bid_qty : Best bid quantity series
    ask_qty : Best ask quantity series
    bid_price : Best bid price series
    ask_price : Best ask price series

    Returns:
    --------
    OFI series
    """
    # Price changes
    bid_price_change = bid_price.diff()
    ask_price_change = ask_price.diff()

    # Quantity changes
    bid_qty_change = bid_qty.diff()
    ask_qty_change = ask_qty.diff()

    # OFI components
    # Bid contribution: add if bid price up/unchanged, subtract if down
    bid_contribution = np.where(
        bid_price_change >= 0,
        bid_qty_change,
        -bid_qty.shift(1)  # If bid drops, all previous qty "cancelled"
    )

    # Ask contribution: subtract if ask price down/unchanged, add if up
    ask_contribution = np.where(
        ask_price_change <= 0,
        -ask_qty_change,
        ask_qty.shift(1)  # If ask rises, all previous qty "cancelled"
    )

    ofi = pd.Series(bid_contribution, index=bid_qty.index) + \
          pd.Series(ask_contribution, index=ask_qty.index)

    return ofi


def calculate_ofi_simple(bid_qty: pd.Series,
                         ask_qty: pd.Series) -> pd.Series:
    """
    Simplified OFI (ignoring price level changes)

    Just tracks net quantity imbalance at best bid/ask
    """
    bid_change = bid_qty.diff()
    ask_change = ask_qty.diff()

    ofi = bid_change - ask_change
    return ofi


def cumulative_ofi(ofi: pd.Series,
                   window: int = 10) -> pd.Series:
    """
    Cumulative OFI over rolling window

    Parameters:
    -----------
    ofi : Raw OFI series
    window : Aggregation window (ticks/bars)

    Returns:
    --------
    Cumulative OFI
    """
    return ofi.rolling(window).sum()
```

### Book Imbalance (Static Measure)

```python
def book_imbalance(bid_qty: pd.Series,
                   ask_qty: pd.Series,
                   levels: int = 1) -> pd.Series:
    """
    Static book imbalance at best levels

    Parameters:
    -----------
    bid_qty : Bid quantity (can be sum of multiple levels)
    ask_qty : Ask quantity
    levels : Number of levels included

    Returns:
    --------
    Imbalance ratio (-1 to 1)
    """
    total = bid_qty + ask_qty
    imbalance = (bid_qty - ask_qty) / total

    return imbalance


def weighted_book_imbalance(bids: pd.DataFrame,
                            asks: pd.DataFrame,
                            depth: int = 5) -> pd.Series:
    """
    Weighted imbalance across multiple book levels

    Closer levels get higher weight

    Parameters:
    -----------
    bids : DataFrame with columns 'price_1', 'qty_1', 'price_2', 'qty_2', etc.
    asks : DataFrame with columns 'price_1', 'qty_1', 'price_2', 'qty_2', etc.
    depth : Number of levels to include

    Returns:
    --------
    Weighted imbalance
    """
    weights = np.array([1 / (i + 1) for i in range(depth)])
    weights = weights / weights.sum()

    bid_weighted = sum(
        bids[f'qty_{i+1}'] * weights[i] for i in range(depth)
    )
    ask_weighted = sum(
        asks[f'qty_{i+1}'] * weights[i] for i in range(depth)
    )

    imbalance = (bid_weighted - ask_weighted) / (bid_weighted + ask_weighted)

    return imbalance


def microprice(bid_price: pd.Series,
               ask_price: pd.Series,
               bid_qty: pd.Series,
               ask_qty: pd.Series) -> pd.Series:
    """
    Microprice: Imbalance-weighted mid price

    Better fair value estimate than simple mid

    Parameters:
    -----------
    bid_price, ask_price : Best prices
    bid_qty, ask_qty : Best quantities

    Returns:
    --------
    Microprice series
    """
    imbalance = bid_qty / (bid_qty + ask_qty)

    microprice = bid_price * imbalance + ask_price * (1 - imbalance)

    return microprice
```

### Trade Flow Imbalance

```python
def trade_flow_imbalance(trades: pd.DataFrame,
                         window: int = 100) -> pd.Series:
    """
    Imbalance from actual trades (not just book)

    Parameters:
    -----------
    trades : DataFrame with 'price', 'qty', 'side' columns
             side: 1 = buy (taker bought), -1 = sell (taker sold)
    window : Rolling window for aggregation

    Returns:
    --------
    Trade flow imbalance
    """
    # Signed volume
    signed_volume = trades['qty'] * trades['side']

    # Buy vs sell volume
    buy_volume = trades.loc[trades['side'] == 1, 'qty'].rolling(window).sum()
    sell_volume = trades.loc[trades['side'] == -1, 'qty'].rolling(window).sum()

    # Reindex to full trades index
    buy_volume = buy_volume.reindex(trades.index).ffill()
    sell_volume = sell_volume.reindex(trades.index).ffill()

    total = buy_volume + sell_volume
    tfi = (buy_volume - sell_volume) / total

    return tfi


def classify_trades(trades: pd.DataFrame,
                    bid_price: pd.Series,
                    ask_price: pd.Series) -> pd.Series:
    """
    Classify trades as buy/sell using tick rule

    Parameters:
    -----------
    trades : DataFrame with 'price' column
    bid_price, ask_price : Best bid/ask at trade time

    Returns:
    --------
    Series with 1 (buy) or -1 (sell)
    """
    mid = (bid_price + ask_price) / 2

    # Lee-Ready classification
    # Trade above mid = buy, below mid = sell
    # At mid = use tick rule (compare to previous trade)
    side = np.where(
        trades['price'] > mid, 1,
        np.where(trades['price'] < mid, -1, 0)
    )

    # Tick rule for trades at mid
    price_change = trades['price'].diff()
    tick_rule = np.sign(price_change)

    # Fill zeros with tick rule
    side = np.where(side == 0, tick_rule, side)

    return pd.Series(side, index=trades.index)
```

---

## Trading Signals

### OFI-Based Trading Strategy

```python
class OFIStrategy:
    """
    Order Flow Imbalance trading strategy

    Logic:
    - Strong positive OFI → Go long (buying pressure)
    - Strong negative OFI → Go short (selling pressure)
    - Combine with momentum confirmation
    """

    def __init__(self,
                 ofi_window: int = 10,
                 signal_threshold: float = 2.0,
                 holding_period: int = 5,
                 use_microprice: bool = True):
        """
        Parameters:
        -----------
        ofi_window : Bars to accumulate OFI
        signal_threshold : Std devs for signal
        holding_period : Bars to hold position
        use_microprice : Use microprice for better fills
        """
        self.ofi_window = ofi_window
        self.signal_threshold = signal_threshold
        self.holding_period = holding_period
        self.use_microprice = use_microprice

    def generate_signals(self,
                         bid_qty: pd.Series,
                         ask_qty: pd.Series,
                         bid_price: pd.Series,
                         ask_price: pd.Series) -> pd.DataFrame:
        """
        Generate trading signals from OFI

        Returns:
        --------
        DataFrame with signals and targets
        """
        result = pd.DataFrame(index=bid_qty.index)

        # Calculate OFI
        ofi = calculate_ofi_simple(bid_qty, ask_qty)
        result['ofi'] = ofi
        result['ofi_cumulative'] = cumulative_ofi(ofi, self.ofi_window)

        # Normalize by rolling std
        ofi_std = result['ofi_cumulative'].rolling(100).std()
        result['ofi_zscore'] = result['ofi_cumulative'] / ofi_std

        # Book imbalance
        result['book_imbalance'] = book_imbalance(bid_qty, ask_qty)

        # Microprice
        result['mid'] = (bid_price + ask_price) / 2
        result['microprice'] = microprice(bid_price, ask_price, bid_qty, ask_qty)
        result['microprice_signal'] = result['microprice'] - result['mid']

        # Generate signals
        result['signal'] = 0

        # Long when OFI strongly positive
        long_condition = (
            (result['ofi_zscore'] > self.signal_threshold) &
            (result['book_imbalance'] > 0.2)
        )
        result.loc[long_condition, 'signal'] = 1

        # Short when OFI strongly negative
        short_condition = (
            (result['ofi_zscore'] < -self.signal_threshold) &
            (result['book_imbalance'] < -0.2)
        )
        result.loc[short_condition, 'signal'] = -1

        # Entry prices (use microprice for better estimate)
        if self.use_microprice:
            result['entry_price'] = result['microprice']
        else:
            result['entry_price'] = result['mid']

        return result

    def backtest(self,
                 signals: pd.DataFrame,
                 prices: pd.Series,
                 transaction_cost: float = 0.0001) -> pd.DataFrame:
        """
        Simple backtest of OFI strategy
        """
        result = signals.copy()

        # Forward returns
        result['forward_return'] = prices.pct_change(self.holding_period).shift(-self.holding_period)

        # Strategy return
        result['strategy_return'] = result['signal'] * result['forward_return']
        result['strategy_return'] -= abs(result['signal'].diff().fillna(0)) * transaction_cost

        # Cumulative
        result['cumulative'] = (1 + result['strategy_return'].fillna(0)).cumprod()

        # Metrics
        returns = result['strategy_return'].dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252 * 78)  # 5-min bars

        print(f"=== OFI Strategy Results ===")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Win Rate: {(returns > 0).mean() * 100:.1f}%")
        print(f"Avg Return: {returns.mean() * 10000:.2f} bps")

        return result
```

### Multi-Level OFI

```python
def multi_level_ofi(order_book: pd.DataFrame,
                    levels: int = 5,
                    decay: float = 0.5) -> pd.Series:
    """
    OFI across multiple price levels with decay

    Deeper levels contribute less to signal

    Parameters:
    -----------
    order_book : DataFrame with bid/ask prices and quantities at each level
    levels : Number of levels to include
    decay : Decay factor for deeper levels (0.5 = each level half weight)

    Returns:
    --------
    Multi-level OFI
    """
    ofi_total = pd.Series(0.0, index=order_book.index)

    for level in range(levels):
        weight = decay ** level

        bid_qty = order_book[f'bid_qty_{level+1}']
        ask_qty = order_book[f'ask_qty_{level+1}']

        level_ofi = calculate_ofi_simple(bid_qty, ask_qty)
        ofi_total += weight * level_ofi

    return ofi_total
```

---

## Adapting for Futures

### Futures-Specific OFI

```python
def futures_ofi(df: pd.DataFrame,
                tick_size: float = 0.25,
                contract_size: float = 50.0) -> pd.DataFrame:
    """
    OFI adapted for futures contracts

    Parameters:
    -----------
    df : DataFrame with bid/ask price and size
    tick_size : Minimum price increment
    contract_size : Dollar value per point

    Returns:
    --------
    DataFrame with futures OFI signals
    """
    result = df.copy()

    # Calculate OFI
    result['ofi'] = calculate_ofi_simple(df['bid_size'], df['ask_size'])
    result['ofi_cum'] = result['ofi'].rolling(20).sum()

    # Normalize by typical volume
    vol_ma = (df['bid_size'] + df['ask_size']).rolling(100).mean()
    result['ofi_normalized'] = result['ofi_cum'] / vol_ma

    # Book imbalance
    result['imbalance'] = book_imbalance(df['bid_size'], df['ask_size'])

    # Delta (cumulative signed volume if available)
    if 'delta' in df.columns:
        result['delta_cum'] = df['delta'].rolling(20).sum()

    # Generate signals
    result['signal'] = 0

    # Strong buy signal
    buy_cond = (result['ofi_normalized'] > 1.5) & (result['imbalance'] > 0.3)
    result.loc[buy_cond, 'signal'] = 1

    # Strong sell signal
    sell_cond = (result['ofi_normalized'] < -1.5) & (result['imbalance'] < -0.3)
    result.loc[sell_cond, 'signal'] = -1

    # Position sizing based on imbalance strength
    result['position_size'] = np.clip(abs(result['imbalance']) * 2, 0.5, 2.0)

    return result


def vwap_ofi(df: pd.DataFrame,
             ofi: pd.Series,
             vwap_window: int = 50) -> pd.DataFrame:
    """
    Combine OFI with VWAP for execution

    Use OFI to time entries around VWAP

    Parameters:
    -----------
    df : OHLCV DataFrame
    ofi : Order flow imbalance series
    vwap_window : VWAP calculation window

    Returns:
    --------
    DataFrame with VWAP-OFI signals
    """
    result = df.copy()

    # Calculate VWAP
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    result['vwap'] = (typical_price * df['volume']).rolling(vwap_window).sum() / \
                     df['volume'].rolling(vwap_window).sum()

    # Price relative to VWAP
    result['vwap_distance'] = (df['close'] - result['vwap']) / result['vwap']

    # Combined signal
    # Buy when: positive OFI AND price below VWAP (discount)
    # Sell when: negative OFI AND price above VWAP (premium)
    result['signal'] = 0

    buy_cond = (ofi > ofi.rolling(100).std()) & (result['vwap_distance'] < -0.001)
    sell_cond = (ofi < -ofi.rolling(100).std()) & (result['vwap_distance'] > 0.001)

    result.loc[buy_cond, 'signal'] = 1
    result.loc[sell_cond, 'signal'] = -1

    return result
```

---

## Advanced Techniques

### VAMP (Volume-Adjusted Mid Price)

```python
def vamp(bid_price: pd.Series,
         ask_price: pd.Series,
         bid_qty: pd.Series,
         ask_qty: pd.Series,
         depth_levels: int = 5) -> pd.Series:
    """
    Volume-Adjusted Mid Price

    Better fair value that accounts for order book depth

    The idea: if you had to trade a large quantity,
    what's the average price you'd pay?
    """
    # This is a simplified version for best bid/ask
    # Full implementation would use multiple levels

    total_qty = bid_qty + ask_qty

    # Weight prices by opposite side quantity
    # More ask qty → price closer to bid (selling pressure)
    # More bid qty → price closer to ask (buying pressure)
    vamp = (bid_price * ask_qty + ask_price * bid_qty) / total_qty

    return vamp
```

### Pressure Indicators

```python
def buying_pressure(bid_qty: pd.Series,
                    ask_qty: pd.Series,
                    trades: pd.DataFrame = None) -> pd.Series:
    """
    Composite buying pressure indicator

    Combines book and trade data
    """
    # Book pressure
    book_pressure = bid_qty / (bid_qty + ask_qty)

    if trades is not None:
        # Trade pressure (if available)
        buy_volume = trades.loc[trades['side'] == 1, 'qty'].rolling(50).sum()
        total_volume = trades['qty'].rolling(50).sum()
        trade_pressure = buy_volume / total_volume

        # Combine
        pressure = 0.5 * book_pressure + 0.5 * trade_pressure.reindex(book_pressure.index).ffill()
    else:
        pressure = book_pressure

    return pressure
```

---

## Recommended Parameters

### By Timeframe

| Timeframe | OFI Window | Signal Threshold | Holding Period |
|-----------|------------|------------------|----------------|
| Tick | 50-100 ticks | 2.5 std | 10-20 ticks |
| 1-second | 30-60 bars | 2.0 std | 10-30 bars |
| 1-minute | 5-15 bars | 1.5 std | 3-10 bars |
| 5-minute | 3-10 bars | 1.5 std | 2-5 bars |

### By Market

| Market | OFI Sensitivity | Notes |
|--------|----------------|-------|
| ES/MES | Medium | Deep book, stable |
| NQ/MNQ | High | More volatile |
| CL/MCL | High | Fast moving |
| GC/MGC | Low-Medium | Thinner book |

---

## Advantages

1. **Leading indicator**: Predicts price before it moves
2. **High frequency**: Works on tick/second data
3. **Microstructure alpha**: Exploits information in order flow
4. **Combines well**: Works with other signals
5. **Execution improvement**: Better entry/exit timing

## Limitations

1. **Data requirements**: Need Level 2 / order book data
2. **Latency sensitive**: Stale data = bad signals
3. **Competition**: HFTs use similar signals
4. **Transaction costs**: High turnover
5. **Market specific**: Parameters vary by instrument

---

## References

1. Cont, R., Stoikov, S. & Talreja, R. (2010) - "A Stochastic Model for Order Book Dynamics"

2. Cartea, A., Jaimungal, S. & Penalva, J. (2015) - "Algorithmic and High-Frequency Trading"

3. hftbacktest examples - Order Book Imbalance implementations

4. Lehalle, C.A. & Laruelle, S. (2018) - "Market Microstructure in Practice"
