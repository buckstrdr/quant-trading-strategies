# Pair Trading (Statistical Arbitrage)

## Overview

**Source:** Academic literature, popularized by Morgan Stanley in the 1980s
**Type:** Market-neutral statistical arbitrage
**Key Concept:** Cointegration-based mean reversion
**Adaptation:** Futures spread trading across related contracts

Pair Trading exploits temporary mispricings between two correlated/cointegrated assets. When the spread deviates from its historical mean, you long the undervalued asset and short the overvalued one, profiting from convergence.

---

## Core Concept

### Why Pair Trading Works

```
Economic Rationale:
- Related assets should move together over time
- Temporary divergences create arbitrage opportunities
- Mean reversion occurs due to fundamental forces

Mathematical Framework:
- Two assets A and B are cointegrated if:
  A_t - β × B_t = ε_t (stationary spread)
- When spread is extreme, bet on reversion
```

### Correlation vs Cointegration

| Property | Correlation | Cointegration |
|----------|-------------|---------------|
| Measures | Price movement direction | Long-run equilibrium |
| Useful for | Short-term relationships | Long-term relationships |
| Stationarity | Not required | Creates stationary spread |
| For pairs | Can diverge permanently | Mean-reverts |

**Critical**: Use COINTEGRATION, not correlation, for pair trading!

---

## Mathematical Framework

### Cointegration Testing

```
Engle-Granger Two-Step Method:
1. Regress: Y_t = α + β × X_t + ε_t
2. Test ε_t for stationarity (ADF test)
3. If stationary → cointegrated

Spread Definition:
Spread_t = Y_t - β × X_t

Trading Signal:
- Z-score = (Spread - Mean) / Std
- Long spread when Z < -threshold
- Short spread when Z > +threshold
```

### Half-Life of Mean Reversion

```python
def half_life(spread: pd.Series) -> float:
    """
    Calculate half-life of mean reversion

    Uses Ornstein-Uhlenbeck model:
    d(spread) = θ × (μ - spread) × dt + σ × dW

    Half-life = -ln(2) / ln(1 + θ)
    """
    spread_lag = spread.shift(1)
    spread_diff = spread - spread_lag

    # Regression: spread_diff = θ × spread_lag + c
    spread_lag = spread_lag.dropna()
    spread_diff = spread_diff.dropna()

    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(spread_lag.values.reshape(-1, 1), spread_diff.values)

    theta = model.coef_[0]

    if theta >= 0:
        return np.inf  # Not mean-reverting

    half_life = -np.log(2) / theta
    return half_life
```

---

## Implementation

### Pair Selection

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
from itertools import combinations
from typing import List, Tuple, Dict

def find_cointegrated_pairs(prices: pd.DataFrame,
                            significance: float = 0.05) -> List[Tuple[str, str, float]]:
    """
    Find cointegrated pairs from price matrix

    Parameters:
    -----------
    prices : DataFrame with assets as columns
    significance : P-value threshold for cointegration

    Returns:
    --------
    List of (asset1, asset2, p_value) tuples
    """
    n = prices.shape[1]
    keys = prices.columns
    pairs = []

    for i, j in combinations(range(n), 2):
        asset1 = keys[i]
        asset2 = keys[j]

        # Engle-Granger cointegration test
        score, pvalue, _ = coint(prices[asset1], prices[asset2])

        if pvalue < significance:
            pairs.append((asset1, asset2, pvalue))

    # Sort by p-value (lower = stronger cointegration)
    pairs.sort(key=lambda x: x[2])

    return pairs


def calculate_hedge_ratio(y: pd.Series,
                          x: pd.Series,
                          method: str = 'ols') -> float:
    """
    Calculate hedge ratio (beta) for pair

    Parameters:
    -----------
    y : Dependent asset prices
    x : Independent asset prices
    method : 'ols', 'tls', or 'kalman'

    Returns:
    --------
    Hedge ratio
    """
    if method == 'ols':
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(x.values.reshape(-1, 1), y.values)
        return model.coef_[0]

    elif method == 'tls':
        # Total Least Squares (orthogonal regression)
        from scipy import linalg
        n = len(x)
        X = np.column_stack([x.values, y.values])
        X = X - X.mean(axis=0)
        U, S, Vt = linalg.svd(X)
        return -Vt[-1, 0] / Vt[-1, 1]

    elif method == 'kalman':
        # Kalman filter for time-varying hedge ratio
        return kalman_hedge_ratio(y, x)

    else:
        raise ValueError(f"Unknown method: {method}")


def kalman_hedge_ratio(y: pd.Series,
                       x: pd.Series,
                       delta: float = 1e-4) -> pd.Series:
    """
    Time-varying hedge ratio using Kalman filter

    Parameters:
    -----------
    y : Dependent asset
    x : Independent asset
    delta : State transition variance

    Returns:
    --------
    Series of time-varying hedge ratios
    """
    n = len(y)

    # Initialize
    beta = np.zeros(n)
    P = np.zeros(n)  # Uncertainty
    R = 1e-3  # Observation noise
    Q = delta  # State noise

    beta[0] = 0
    P[0] = 1

    for t in range(1, n):
        # Prediction
        beta_pred = beta[t-1]
        P_pred = P[t-1] + Q

        # Update
        y_pred = beta_pred * x.iloc[t]
        error = y.iloc[t] - y_pred

        K = P_pred * x.iloc[t] / (x.iloc[t]**2 * P_pred + R)
        beta[t] = beta_pred + K * error
        P[t] = (1 - K * x.iloc[t]) * P_pred

    return pd.Series(beta, index=y.index)
```

### Spread Calculation and Z-Score

```python
def calculate_spread(y: pd.Series,
                     x: pd.Series,
                     hedge_ratio: float,
                     include_intercept: bool = True) -> pd.Series:
    """
    Calculate spread between two assets

    Parameters:
    -----------
    y : Long asset prices
    x : Short asset prices
    hedge_ratio : Beta coefficient
    include_intercept : Whether to demean spread

    Returns:
    --------
    Spread series
    """
    spread = y - hedge_ratio * x

    if include_intercept:
        spread = spread - spread.mean()

    return spread


def calculate_zscore(spread: pd.Series,
                     lookback: int = 20) -> pd.Series:
    """
    Calculate rolling Z-score of spread

    Parameters:
    -----------
    spread : Spread series
    lookback : Rolling window for mean/std

    Returns:
    --------
    Z-score series
    """
    mean = spread.rolling(lookback).mean()
    std = spread.rolling(lookback).std()

    zscore = (spread - mean) / std

    return zscore
```

### Trading Strategy

```python
class PairTradingStrategy:
    """
    Complete pair trading system

    Features:
    - Cointegration-based pair selection
    - Dynamic hedge ratio (Kalman filter option)
    - Z-score entry/exit signals
    - Risk management
    """

    def __init__(self,
                 entry_z: float = 2.0,
                 exit_z: float = 0.5,
                 stop_loss_z: float = 4.0,
                 lookback: int = 20,
                 hedge_method: str = 'ols',
                 max_half_life: int = 60):
        """
        Parameters:
        -----------
        entry_z : Z-score threshold for entry
        exit_z : Z-score threshold for exit
        stop_loss_z : Z-score threshold for stop loss
        lookback : Rolling window for z-score
        hedge_method : 'ols', 'tls', or 'kalman'
        max_half_life : Maximum acceptable half-life
        """
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_loss_z = stop_loss_z
        self.lookback = lookback
        self.hedge_method = hedge_method
        self.max_half_life = max_half_life

    def analyze_pair(self,
                     y: pd.Series,
                     x: pd.Series) -> Dict:
        """
        Analyze a potential pair

        Returns:
        --------
        Dict with cointegration stats
        """
        # Cointegration test
        score, pvalue, _ = coint(y, x)

        # Hedge ratio
        hedge_ratio = calculate_hedge_ratio(y, x, self.hedge_method)

        # Spread
        spread = calculate_spread(y, x, hedge_ratio)

        # Half-life
        hl = half_life(spread)

        # Stationarity of spread
        adf_stat, adf_pvalue, *_ = adfuller(spread.dropna())

        return {
            'coint_score': score,
            'coint_pvalue': pvalue,
            'hedge_ratio': hedge_ratio,
            'half_life': hl,
            'adf_stat': adf_stat,
            'adf_pvalue': adf_pvalue,
            'spread_mean': spread.mean(),
            'spread_std': spread.std(),
            'is_valid': pvalue < 0.05 and hl < self.max_half_life
        }

    def generate_signals(self,
                         y: pd.Series,
                         x: pd.Series,
                         hedge_ratio: float = None) -> pd.DataFrame:
        """
        Generate trading signals

        Parameters:
        -----------
        y : Long leg prices
        x : Short leg prices
        hedge_ratio : Pre-calculated hedge ratio (or None to calculate)

        Returns:
        --------
        DataFrame with signals and positions
        """
        if hedge_ratio is None:
            if self.hedge_method == 'kalman':
                hedge_ratio = kalman_hedge_ratio(y, x)
            else:
                hedge_ratio = calculate_hedge_ratio(y, x, self.hedge_method)

        # Calculate spread
        if isinstance(hedge_ratio, pd.Series):
            spread = y - hedge_ratio * x
        else:
            spread = y - hedge_ratio * x

        # Z-score
        zscore = calculate_zscore(spread, self.lookback)

        # Generate signals
        result = pd.DataFrame(index=y.index)
        result['spread'] = spread
        result['zscore'] = zscore
        result['hedge_ratio'] = hedge_ratio
        result['signal'] = 0
        result['position'] = 0

        position = 0

        for i in range(self.lookback, len(result)):
            z = zscore.iloc[i]

            if position == 0:
                if z < -self.entry_z:
                    # Spread too low → long spread (long Y, short X)
                    position = 1
                    result.iloc[i, result.columns.get_loc('signal')] = 1
                elif z > self.entry_z:
                    # Spread too high → short spread (short Y, long X)
                    position = -1
                    result.iloc[i, result.columns.get_loc('signal')] = -1

            elif position == 1:
                if z > -self.exit_z or z > self.stop_loss_z:
                    position = 0
                    result.iloc[i, result.columns.get_loc('signal')] = -1  # Exit

            elif position == -1:
                if z < self.exit_z or z < -self.stop_loss_z:
                    position = 0
                    result.iloc[i, result.columns.get_loc('signal')] = 1  # Exit

            result.iloc[i, result.columns.get_loc('position')] = position

        return result

    def backtest(self,
                 y: pd.Series,
                 x: pd.Series,
                 transaction_cost: float = 0.001) -> pd.DataFrame:
        """
        Backtest pair trading strategy

        Parameters:
        -----------
        y : Long leg prices
        x : Short leg prices
        transaction_cost : Cost per trade as fraction

        Returns:
        --------
        DataFrame with backtest results
        """
        signals = self.generate_signals(y, x)

        # Calculate returns
        y_ret = y.pct_change()
        x_ret = x.pct_change()

        # Spread return = long Y return - hedge_ratio * short X return
        hedge_ratio = signals['hedge_ratio']
        if isinstance(hedge_ratio, (int, float)):
            spread_ret = y_ret - hedge_ratio * x_ret
        else:
            spread_ret = y_ret - hedge_ratio.shift(1) * x_ret

        # Strategy returns
        signals['spread_return'] = spread_ret
        signals['strategy_return'] = signals['position'].shift(1) * spread_ret

        # Transaction costs
        trades = signals['signal'].abs()
        signals['costs'] = trades * transaction_cost
        signals['strategy_return'] -= signals['costs']

        # Cumulative returns
        signals['cumulative'] = (1 + signals['strategy_return'].fillna(0)).cumprod()

        # Metrics
        returns = signals['strategy_return'].dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252)
        max_dd = (signals['cumulative'] / signals['cumulative'].expanding().max() - 1).min()

        print(f"=== Pair Trading Results ===")
        print(f"Total Return: {(signals['cumulative'].iloc[-1] - 1) * 100:.2f}%")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd * 100:.2f}%")
        print(f"Trade Count: {trades.sum():.0f}")

        return signals
```

---

## Adapting for Futures

### Futures Spread Trading

```python
def futures_pair_trading(front: pd.DataFrame,
                         back: pd.DataFrame,
                         contract_size: float = 1.0,
                         tick_size: float = 0.01,
                         entry_z: float = 2.0,
                         exit_z: float = 0.5) -> pd.DataFrame:
    """
    Pair trading between futures contracts

    Common pairs:
    - Calendar spreads (same product, different months)
    - Inter-commodity spreads (related products)
    - Crack/Crush spreads (raw vs refined)

    Parameters:
    -----------
    front : Front month contract data
    back : Back month contract data
    contract_size : Contract multiplier
    tick_size : Minimum price movement
    entry_z, exit_z : Z-score thresholds

    Returns:
    --------
    DataFrame with spread signals
    """
    # For calendar spreads, hedge ratio is usually 1:1
    spread = front['close'] - back['close']

    # Z-score
    lookback = 20
    zscore = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()

    result = pd.DataFrame(index=front.index)
    result['front'] = front['close']
    result['back'] = back['close']
    result['spread'] = spread
    result['zscore'] = zscore

    # Signals
    result['signal'] = 0
    result['position'] = 0

    position = 0

    for i in range(lookback, len(result)):
        z = zscore.iloc[i]

        if position == 0:
            if z < -entry_z:
                # Spread too low → buy spread (long front, short back)
                position = 1
                result.iloc[i, result.columns.get_loc('signal')] = 1
            elif z > entry_z:
                # Spread too high → sell spread (short front, long back)
                position = -1
                result.iloc[i, result.columns.get_loc('signal')] = -1
        elif position == 1:
            if z > -exit_z:
                position = 0
        elif position == -1:
            if z < exit_z:
                position = 0

        result.iloc[i, result.columns.get_loc('position')] = position

    # P&L (in ticks)
    spread_change = spread.diff()
    result['pnl_ticks'] = result['position'].shift(1) * spread_change / tick_size
    result['pnl_dollars'] = result['pnl_ticks'] * tick_size * contract_size

    return result


def inter_commodity_spread(product1: pd.DataFrame,
                           product2: pd.DataFrame,
                           product1_name: str,
                           product2_name: str) -> pd.DataFrame:
    """
    Trade spread between related commodities

    Examples:
    - WTI vs Brent crude
    - Gold vs Silver
    - Corn vs Wheat
    - ES vs NQ

    Parameters:
    -----------
    product1, product2 : OHLCV DataFrames
    product1_name, product2_name : Names for labeling

    Returns:
    --------
    DataFrame with spread analysis
    """
    # Calculate hedge ratio
    hedge_ratio = calculate_hedge_ratio(
        product1['close'],
        product2['close'],
        method='ols'
    )

    # Spread
    spread = product1['close'] - hedge_ratio * product2['close']

    # Analysis
    hl = half_life(spread)
    coint_score, coint_pvalue, _ = coint(
        product1['close'],
        product2['close']
    )

    print(f"=== {product1_name} vs {product2_name} ===")
    print(f"Hedge Ratio: {hedge_ratio:.4f}")
    print(f"Half-Life: {hl:.1f} days")
    print(f"Cointegration p-value: {coint_pvalue:.4f}")

    # Z-score signals
    zscore = calculate_zscore(spread, lookback=20)

    result = pd.DataFrame({
        f'{product1_name}': product1['close'],
        f'{product2_name}': product2['close'],
        'spread': spread,
        'hedge_ratio': hedge_ratio,
        'zscore': zscore
    })

    return result


def crack_spread(crude: pd.DataFrame,
                 gasoline: pd.DataFrame,
                 heating_oil: pd.DataFrame = None,
                 ratio: str = '3:2:1') -> pd.DataFrame:
    """
    Crack spread trading (refinery margin)

    Common ratios:
    - 3:2:1 = 3 crude → 2 gasoline + 1 heating oil
    - 2:1:1 = 2 crude → 1 gasoline + 1 heating oil
    - 5:3:2 = 5 crude → 3 gasoline + 2 heating oil

    Parameters:
    -----------
    crude : Crude oil prices
    gasoline : Gasoline prices
    heating_oil : Heating oil prices (optional)
    ratio : Crack spread ratio

    Returns:
    --------
    DataFrame with crack spread
    """
    if ratio == '3:2:1' and heating_oil is not None:
        # Classic 3:2:1 crack
        # Value = 2 * gasoline + 1 * heating_oil - 3 * crude
        # Convert to barrels (gasoline: 42 gal/bbl)
        spread = (2 * gasoline['close'] * 42 +
                  1 * heating_oil['close'] * 42 -
                  3 * crude['close'])
    elif ratio == '2:1:1' and heating_oil is not None:
        spread = (1 * gasoline['close'] * 42 +
                  1 * heating_oil['close'] * 42 -
                  2 * crude['close'])
    else:
        # Simple gasoline crack
        spread = gasoline['close'] * 42 - crude['close']

    result = pd.DataFrame({
        'crude': crude['close'],
        'gasoline': gasoline['close'],
        'spread': spread,
        'zscore': calculate_zscore(spread, 20)
    })

    if heating_oil is not None:
        result['heating_oil'] = heating_oil['close']

    return result
```

---

## Recommended Parameters

### Entry/Exit Thresholds

| Market Condition | Entry Z | Exit Z | Stop Z |
|------------------|---------|--------|--------|
| High volatility | 2.5-3.0 | 0.5 | 4.0 |
| Normal | 2.0 | 0.5 | 3.5 |
| Low volatility | 1.5 | 0.25 | 3.0 |

### Lookback Periods

| Timeframe | Z-Score Lookback | Hedge Ratio Window |
|-----------|------------------|-------------------|
| Daily | 20-60 days | 60-120 days |
| Hourly | 24-168 hours | 168-504 hours |
| Minutes | 30-120 bars | 120-480 bars |

### Common Futures Pairs

| Pair | Type | Typical Hedge Ratio |
|------|------|---------------------|
| ES/NQ | Index | 0.4-0.5 |
| CL/BZ | Crude | 0.95-1.05 |
| GC/SI | Metals | 0.01-0.02 |
| ZC/ZW | Grains | 0.8-1.2 |
| ZB/ZN | Bonds | 0.5-0.7 |

---

## Advantages

1. **Market neutral**: Profits regardless of market direction
2. **Reduced risk**: Hedged position limits drawdowns
3. **Statistical edge**: Exploits mean reversion
4. **Scalable**: Works across many markets
5. **Low capital**: Margin offset for spreads

## Limitations

1. **Cointegration can break**: Pairs can diverge permanently
2. **Execution risk**: Need simultaneous fills
3. **Convergence timing**: May take longer than expected
4. **Crowded trade**: Popular pairs may lose edge
5. **Roll risk**: Futures contracts expire

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Using correlation | Not stable over time | Use cointegration test |
| Static hedge ratio | Relationship changes | Use rolling or Kalman |
| No stop loss | Unlimited losses | Use Z-score stops |
| Ignoring half-life | Trade horizon mismatch | Match to half-life |
| Same-side exposure | Hidden directional bet | Check beta neutrality |

---

## References

1. Gatev, E., Goetzmann, W., & Rouwenhorst, K. (2006) - "Pairs Trading: Performance of a Relative-Value Arbitrage Rule"

2. Vidyamurthy, G. (2004) - "Pairs Trading: Quantitative Methods and Analysis"

3. Pole, A. (2007) - "Statistical Arbitrage"

4. je-suis-tm/quant-trading - Python implementation
