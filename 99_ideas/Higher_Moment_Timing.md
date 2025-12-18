# Higher Moment Timing (Skewness & Kurtosis)

## Overview

**Source:** Chinese quantitative research on market microstructure
**Original Application:** A-Share index timing (CSI 300)
**Adaptation:** Futures regime detection and crash prediction

Higher Moment Timing uses the **5th moment** (and other higher-order moments) of returns to predict market direction. Higher moments spike before market crashes, providing a leading indicator.

---

## Core Concept

### The Intuition

Traditional finance assumes normal distributions (only mean and variance matter). Reality is different:

- **2nd Moment (Variance)**: Measures volatility - spikes during uncertainty
- **3rd Moment (Skewness)**: Measures asymmetry - negative skew indicates crash risk
- **4th Moment (Kurtosis)**: Measures tail thickness - high kurtosis = fat tails
- **5th+ Moments**: Capture extreme behavior - diverge before crashes

### Key Insight

```
Before market crashes:
- Higher moments spike dramatically (10x-1000x normal levels)
- This spike PRECEDES the actual price decline
- Creates a leading indicator for market timing

In stable markets:
- Higher moments remain near zero
- Stable = safe to hold positions
```

### Why the 5th Moment?

Research shows the 5th moment provides the best balance of:
- Signal strength (diverges clearly before crashes)
- Stability (not as noisy as 6th or 7th moments)
- Lead time (provides advance warning)

---

## Mathematical Foundation

### N-th Moment Calculation

```
Raw Moment of Order k:
v_k = (1/N) * sum(x_i^k)

Where:
- x_i = daily return on day i
- N = window size (typically 20 days)
- k = order (2, 3, 4, 5, 6, 7...)
```

### Standardized Moments

```
Skewness (3rd standardized moment):
S = E[(x - μ)^3] / σ^3

Kurtosis (4th standardized moment):
K = E[(x - μ)^4] / σ^4 - 3

5th Standardized Moment:
M5 = E[(x - μ)^5] / σ^5
```

---

## Implementation

### Basic Moment Calculator

```python
import numpy as np
import pandas as pd

def calculate_moment(returns: pd.Series,
                     order: int,
                     window: int = 20) -> pd.Series:
    """
    Calculate N-th raw moment of returns

    Parameters:
    -----------
    returns : Daily return series
    order : Moment order (2=variance, 3=skewness related, etc.)
    window : Rolling window size

    Returns:
    --------
    Series of rolling N-th moment values
    """
    def raw_moment(arr, k):
        return np.mean(arr ** k)

    return returns.rolling(window).apply(
        raw_moment, kwargs={'k': order}, raw=True
    )


def calculate_standardized_moment(returns: pd.Series,
                                   order: int,
                                   window: int = 20) -> pd.Series:
    """
    Calculate standardized (centered) N-th moment

    Parameters:
    -----------
    returns : Daily return series
    order : Moment order
    window : Rolling window

    Returns:
    --------
    Standardized moment series
    """
    def centered_moment(arr, k):
        mean = np.mean(arr)
        std = np.std(arr)
        if std == 0:
            return 0
        return np.mean((arr - mean) ** k) / (std ** k)

    return returns.rolling(window).apply(
        centered_moment, kwargs={'k': order}, raw=True
    )


def calculate_all_moments(returns: pd.Series,
                          window: int = 20,
                          max_order: int = 7) -> pd.DataFrame:
    """
    Calculate moments from order 2 to max_order

    Returns DataFrame with columns: moment_2, moment_3, ..., moment_N
    """
    moments = {}
    for k in range(2, max_order + 1):
        moments[f'moment_{k}'] = calculate_moment(returns, k, window)

    return pd.DataFrame(moments)
```

### EMA Smoothing with Adaptive Alpha

```python
def ema_moment(moment: pd.Series,
               alpha: float = 0.1) -> pd.Series:
    """
    Apply exponential moving average to moment series

    EMA provides smoothing while maintaining responsiveness
    """
    return moment.ewm(alpha=alpha, adjust=False).mean()


def adaptive_alpha_selection(returns: pd.Series,
                             moment: pd.Series,
                             lookback: int = 90,
                             alpha_range: np.ndarray = None) -> pd.Series:
    """
    Select optimal alpha parameter every 90 days

    Optimal alpha = one that maximizes cumulative return in lookback

    Parameters:
    -----------
    returns : Daily returns
    moment : Raw moment series
    lookback : Days to evaluate alpha performance
    alpha_range : Range of alpha values to test

    Returns:
    --------
    Series of optimal alpha values over time
    """
    if alpha_range is None:
        alpha_range = np.arange(0.05, 0.55, 0.05)

    # Calculate EMA for all alpha values
    ema_dict = {}
    for alpha in alpha_range:
        ema_dict[alpha] = ema_moment(moment, alpha)

    ema_df = pd.DataFrame(ema_dict)

    # Signal: EMA rising = long, falling = short
    diff_ema = ema_df.diff()
    signals = np.sign(diff_ema)

    # Calculate cumulative returns for each alpha
    returns_expanded = np.broadcast_to(
        returns.values.reshape(-1, 1), signals.shape
    )
    strategy_returns = signals.shift(1).values * returns_expanded

    # Rolling sum of returns (performance measure)
    cum_returns = pd.DataFrame(
        strategy_returns, index=returns.index, columns=alpha_range
    ).rolling(lookback).sum()

    # Select best alpha every lookback days
    optimal_alpha = cum_returns.idxmax(axis=1)

    return optimal_alpha
```

---

## Trading Strategy

### Simple Moment Timing

```python
class MomentTimingStrategy:
    """
    Higher Moment Market Timing Strategy

    Uses 5th moment to predict market direction
    """

    def __init__(self,
                 moment_window: int = 20,
                 moment_order: int = 5,
                 ema_window: int = 90,
                 stop_loss: float = 0.10):
        """
        Parameters:
        -----------
        moment_window : Window for moment calculation
        moment_order : Which moment to use (default 5)
        ema_window : Window for EMA smoothing
        stop_loss : Stop loss threshold (default 10%)
        """
        self.moment_window = moment_window
        self.moment_order = moment_order
        self.ema_window = ema_window
        self.stop_loss = stop_loss

    def generate_signals(self, returns: pd.Series) -> pd.DataFrame:
        """
        Generate trading signals based on moment changes

        Signal logic:
        - Long: EMA of moment is rising (moment_t > moment_t-1)
        - Short: EMA of moment is falling
        - Stop: Cumulative loss exceeds threshold
        """
        result = pd.DataFrame(index=returns.index)
        result['returns'] = returns

        # Calculate moment
        result['moment'] = calculate_moment(
            returns, self.moment_order, self.moment_window
        )

        # Calculate EMA
        alpha = 2 / (self.ema_window + 1)
        result['ema_moment'] = result['moment'].ewm(
            alpha=alpha, adjust=False
        ).mean()

        # Previous EMA (signal from T-1)
        result['prev_ema'] = result['ema_moment'].shift(1)

        # Raw signal: rising EMA = long, falling = short
        result['raw_signal'] = np.where(
            result['ema_moment'] > result['prev_ema'], 1, -1
        )

        # Apply stop loss
        positions = np.zeros(len(result))
        cumulative_loss = 0
        loss_direction = 0  # Track which direction caused the loss

        for i in range(1, len(result)):
            raw_sig = result['raw_signal'].iloc[i]
            daily_ret = result['returns'].iloc[i]

            # Check stop loss trigger
            if cumulative_loss < -self.stop_loss:
                positions[i] = 0  # Flat
                loss_direction = positions[i-1]
                cumulative_loss = 0
                continue

            # Don't re-enter in same direction that caused stop
            if raw_sig == 1 and loss_direction != 1:
                positions[i] = 1
                loss_direction = 0
            elif raw_sig == -1 and loss_direction != -1:
                positions[i] = -1
                loss_direction = 0
            else:
                positions[i] = 0

            # Track cumulative loss for position
            if positions[i] == positions[i-1] and positions[i] != 0:
                cumulative_loss += positions[i] * daily_ret
                cumulative_loss = min(cumulative_loss, 0)
            else:
                cumulative_loss = 0

        result['position'] = positions

        return result

    def backtest(self, prices: pd.Series) -> pd.DataFrame:
        """
        Run backtest on moment timing strategy
        """
        returns = prices.pct_change()
        signals = self.generate_signals(returns)

        # Strategy returns
        signals['strategy_returns'] = signals['position'].shift(1) * signals['returns']
        signals['cumulative'] = (1 + signals['strategy_returns'].fillna(0)).cumprod()
        signals['benchmark'] = (1 + signals['returns'].fillna(0)).cumprod()

        # Metrics
        total_return = signals['cumulative'].iloc[-1] - 1
        sharpe = (signals['strategy_returns'].mean() /
                  signals['strategy_returns'].std() * np.sqrt(252))
        max_dd = (signals['cumulative'] / signals['cumulative'].cummax() - 1).min()

        print(f"=== Higher Moment Timing (Order {self.moment_order}) ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return signals
```

### Adaptive Alpha Strategy

```python
class AdaptiveMomentTiming:
    """
    Moment timing with adaptive EMA alpha selection

    Every 90 days, selects the alpha that maximized returns
    in the lookback period
    """

    def __init__(self,
                 moment_window: int = 20,
                 moment_order: int = 5,
                 alpha_selection_period: int = 90,
                 stop_loss: float = 0.10):
        self.moment_window = moment_window
        self.moment_order = moment_order
        self.alpha_selection_period = alpha_selection_period
        self.stop_loss = stop_loss
        self.alpha_range = np.arange(0.05, 0.55, 0.05)

    def generate_signals(self, returns: pd.Series) -> pd.DataFrame:
        """
        Generate signals with adaptive alpha selection
        """
        result = pd.DataFrame(index=returns.index)
        result['returns'] = returns

        # Calculate moment
        moment = calculate_moment(returns, self.moment_order, self.moment_window)
        result['moment'] = moment

        # Calculate EMA for all alpha values
        ema_dict = {}
        for alpha in self.alpha_range:
            ema_dict[alpha] = ema_moment(moment, alpha)
        ema_df = pd.DataFrame(ema_dict)

        # Difference (for signals)
        diff_ema = ema_df.diff().shift(1)

        # Calculate 90-day cumulative returns for each alpha
        signals_matrix = np.sign(diff_ema)
        returns_expanded = np.broadcast_to(
            returns.values.reshape(-1, 1), signals_matrix.shape
        )
        cum_returns = pd.DataFrame(
            (signals_matrix.values * returns_expanded),
            index=returns.index,
            columns=self.alpha_range
        ).rolling(self.alpha_selection_period).sum()

        # Generate positions with adaptive alpha
        positions = np.zeros(len(result))
        cumulative_loss = 0
        loss_direction = 0
        current_alpha = 0.4  # Initial alpha

        for i in range(self.moment_window, len(result)):
            # Update alpha every N days
            if i % self.alpha_selection_period == 0:
                best_alpha_idx = cum_returns.iloc[i].idxmax()
                if not pd.isna(best_alpha_idx):
                    current_alpha = best_alpha_idx

            # Get signal for current alpha
            ema_diff = diff_ema[current_alpha].iloc[i]

            # Stop loss check
            if cumulative_loss < -self.stop_loss:
                positions[i] = 0
                loss_direction = positions[i-1]
                cumulative_loss = 0
                continue

            # Signal generation
            if ema_diff > 0 and loss_direction != 1:
                positions[i] = 1
                loss_direction = 0
            elif ema_diff < 0 and loss_direction != -1:
                positions[i] = -1
                loss_direction = 0

            # Track cumulative loss
            if i > 0 and positions[i] == positions[i-1] and positions[i] != 0:
                cumulative_loss += positions[i] * returns.iloc[i]
                cumulative_loss = min(cumulative_loss, 0)
            else:
                cumulative_loss = 0

        result['position'] = positions
        result['alpha_used'] = current_alpha

        return result
```

---

## Adapting for Futures

### Key Modifications

| Aspect | Equities | Futures |
|--------|----------|---------|
| Moment window | 20 days | 10-15 days |
| Moment order | 5th | 3rd-5th |
| Alpha selection | 90 days | 30-60 days |
| Stop loss | 10% | 5-8% |
| Frequency | Daily | Hourly possible |

### Futures Implementation

```python
def futures_moment_timing(df: pd.DataFrame,
                          moment_order: int = 5,
                          moment_window: int = 15,
                          ema_alpha: float = 0.15,
                          stop_loss: float = 0.05) -> pd.DataFrame:
    """
    Higher moment timing adapted for futures

    Faster parameters for more responsive futures markets
    """
    result = df.copy()
    returns = df['close'].pct_change()

    # Calculate moment
    result['moment'] = calculate_moment(returns, moment_order, moment_window)

    # EMA smoothing
    result['ema_moment'] = result['moment'].ewm(alpha=ema_alpha, adjust=False).mean()
    result['prev_ema'] = result['ema_moment'].shift(1)

    # Signal
    result['signal'] = np.where(
        result['ema_moment'] > result['prev_ema'], 1, -1
    )

    # Apply position limits for futures (can use leverage)
    result['position'] = result['signal']  # Full bidirectional

    return result


def multi_moment_confirmation(df: pd.DataFrame,
                              orders: list = [3, 5, 7],
                              threshold: int = 2) -> pd.DataFrame:
    """
    Use multiple moments for confirmation

    Only trade when multiple moments agree

    Parameters:
    -----------
    df : Price DataFrame
    orders : List of moment orders to calculate
    threshold : Minimum agreements needed (e.g., 2 of 3)
    """
    result = df.copy()
    returns = df['close'].pct_change()

    signals = {}
    for order in orders:
        moment = calculate_moment(returns, order, window=15)
        ema = moment.ewm(alpha=0.15, adjust=False).mean()
        signals[f'sig_{order}'] = np.sign(ema.diff())

    signals_df = pd.DataFrame(signals)
    result['vote'] = signals_df.sum(axis=1)

    # Only trade when enough moments agree
    result['signal'] = np.where(
        result['vote'] >= threshold, 1,
        np.where(result['vote'] <= -threshold, -1, 0)
    )

    return result
```

### Regime Detection

```python
def moment_regime_detector(df: pd.DataFrame,
                           spike_threshold: float = 10) -> pd.DataFrame:
    """
    Use moment spikes to detect regime changes

    High moment = crisis mode (reduce exposure)
    Normal moment = risk-on (normal trading)

    Parameters:
    -----------
    df : Price DataFrame
    spike_threshold : Multiple of normal moment indicating crisis
    """
    result = df.copy()
    returns = df['close'].pct_change()

    # Calculate 5th moment
    moment = calculate_moment(returns, order=5, window=20)

    # Calculate normal range (rolling median and MAD)
    moment_median = moment.rolling(252).median()
    moment_mad = (moment - moment_median).abs().rolling(252).median()

    # Spike detection
    result['moment'] = moment
    result['moment_zscore'] = (moment - moment_median) / (moment_mad + 1e-10)

    # Regime classification
    result['regime'] = np.where(
        result['moment_zscore'] > spike_threshold, 'crisis',
        np.where(result['moment_zscore'] > spike_threshold / 2, 'elevated', 'normal')
    )

    # Position sizing based on regime
    result['position_scale'] = np.where(
        result['regime'] == 'crisis', 0,  # No positions in crisis
        np.where(result['regime'] == 'elevated', 0.5, 1.0)
    )

    return result
```

---

## Recommended Parameters

### Equities (Daily)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Moment order | 5 | Best balance |
| Moment window | 20 | ~1 month |
| EMA alpha | 2/(90+1) | 90-day smoothing |
| Alpha selection | 90 days | Quarterly |
| Stop loss | 10% | Per trade |

### Futures (Daily)

| Instrument | Moment Order | Window | EMA Alpha | Stop Loss |
|------------|--------------|--------|-----------|-----------|
| ES/MES | 5 | 15 | 0.10 | 5% |
| NQ/MNQ | 3 | 10 | 0.15 | 6% |
| GC/MGC | 5 | 20 | 0.08 | 4% |
| CL/MCL | 3 | 12 | 0.12 | 7% |

### Futures (Hourly)

| Instrument | Moment Order | Window | EMA Alpha |
|------------|--------------|--------|-----------|
| ES/MES | 3 | 20 bars | 0.15 |
| NQ/MNQ | 3 | 15 bars | 0.20 |
| GC/MGC | 5 | 25 bars | 0.10 |
| CL/MCL | 3 | 18 bars | 0.15 |

---

## Signal Interpretation

| Moment Behavior | Interpretation | Action |
|-----------------|----------------|--------|
| **Spike (10x+ normal)** | Crisis imminent | Exit longs, defensive |
| **Rising slowly** | Increasing uncertainty | Reduce position size |
| **Stable near zero** | Normal market | Standard trading |
| **Sharp decline after spike** | Recovery starting | Cautiously add longs |

| EMA Direction | Signal | Confidence |
|---------------|--------|------------|
| Rising EMA | Long | Higher if from low levels |
| Falling EMA | Short/Flat | Higher if from high levels |
| EMA plateau | Neutral | Wait for direction |

---

## Advantages

1. **Leading indicator**: Moments spike BEFORE price crashes
2. **Non-parametric**: Captures non-normal behavior
3. **Regime detection**: Identifies market stress early
4. **Adaptive**: Alpha selection adjusts to market conditions

## Limitations

1. **Sensitivity**: High-order moments are noisy
2. **Lookback required**: Needs sufficient history for moments
3. **False positives**: Spikes don't always precede crashes
4. **Computational**: Higher-order calculations expensive

---

## Combining with Other Indicators

```python
def moment_with_volatility_filter(df: pd.DataFrame,
                                  vol_threshold: float = 0.02) -> pd.DataFrame:
    """
    Combine moment timing with volatility regime filter

    Only trade moment signals when volatility is elevated
    (Moment signals most valuable in volatile markets)
    """
    result = df.copy()
    returns = df['close'].pct_change()

    # Realized volatility
    result['volatility'] = returns.rolling(20).std()
    result['vol_elevated'] = result['volatility'] > vol_threshold

    # Moment signal
    moment = calculate_moment(returns, order=5, window=20)
    ema = moment.ewm(alpha=0.1, adjust=False).mean()
    moment_signal = np.sign(ema.diff())

    # Combined: only use moment signal when vol elevated
    result['signal'] = np.where(
        result['vol_elevated'],
        moment_signal,
        0  # No signal in low-vol environments
    )

    return result
```

---

## Research Background

The higher moment timing approach is based on:

1. **Non-linear dynamics**: Asset prices follow non-linear birth-death processes, not random walks
2. **Fat tails**: Real returns have much fatter tails than normal distribution
3. **Divergence effect**: Higher moments diverge (explode) before crashes
4. **Information content**: 5th moment contains predictive information about future volatility

---

## References

1. Chinese Quantitative Research - "Higher Moment Market Timing Strategy"

2. Harvey & Siddique (2000) - "Conditional Skewness in Asset Pricing Tests"

3. Kraus & Litzenberger (1976) - "Skewness Preference and the Valuation of Risk Assets"

4. Dittmar (2002) - "Nonlinear Pricing Kernels, Kurtosis Preference, and Cross-Section of Equity Returns"
