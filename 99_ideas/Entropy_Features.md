# Entropy Features

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Market microstructure analysis and information detection
**Adaptation:** Measuring market uncertainty and information flow for futures trading

Entropy Features quantify the randomness/predictability in market data. Low entropy = orderly/predictable patterns; High entropy = random/unpredictable behavior. This helps detect informed trading, regime changes, and optimal entry timing.

---

## Core Concept

### What Entropy Measures

```
Entropy = Measure of disorder/uncertainty

In markets:
- Low entropy: Orderly flow, possible informed trading
- High entropy: Random noise, no clear direction
- Decreasing entropy: Pattern forming, potential trade
- Increasing entropy: Breakdown of pattern, exit signal
```

### Types of Entropy in Finance

| Type | Measures | Use Case |
|------|----------|----------|
| **Shannon Entropy** | Randomness in discrete distribution | Price movement patterns |
| **Approximate Entropy** | Regularity in time series | Trend persistence |
| **Sample Entropy** | Self-similarity (more robust) | Pattern detection |
| **Transfer Entropy** | Information flow between series | Lead-lag relationships |
| **Lempel-Ziv Complexity** | Compressibility | Market efficiency |

---

## Implementation

### Shannon Entropy

```python
import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
from typing import List, Tuple

def shannon_entropy(series: pd.Series,
                    bins: int = 10) -> float:
    """
    Shannon entropy of a continuous series

    Discretizes series and calculates entropy

    Parameters:
    -----------
    series : Price or return series
    bins : Number of bins for discretization

    Returns:
    --------
    Shannon entropy value
    """
    # Discretize
    counts, _ = np.histogram(series.dropna(), bins=bins)
    probabilities = counts / counts.sum()

    # Remove zeros to avoid log(0)
    probabilities = probabilities[probabilities > 0]

    return -np.sum(probabilities * np.log2(probabilities))


def rolling_shannon_entropy(series: pd.Series,
                            window: int = 20,
                            bins: int = 10) -> pd.Series:
    """
    Rolling Shannon entropy

    Parameters:
    -----------
    series : Price or return series
    window : Rolling window size
    bins : Number of bins

    Returns:
    --------
    Series of rolling entropy values
    """
    return series.rolling(window).apply(
        lambda x: shannon_entropy(x, bins),
        raw=False
    )


def return_entropy(prices: pd.Series,
                   window: int = 20,
                   categories: int = 3) -> pd.Series:
    """
    Entropy of return direction categories

    Categorizes returns as: up, down, flat
    Measures predictability of direction

    Parameters:
    -----------
    prices : Price series
    window : Rolling window
    categories : Number of categories (3 or 5 typical)

    Returns:
    --------
    Entropy series
    """
    returns = prices.pct_change()

    # Categorize returns
    if categories == 3:
        # Up, Flat, Down
        threshold = returns.std() * 0.5
        cats = pd.cut(returns, bins=[-np.inf, -threshold, threshold, np.inf],
                      labels=[0, 1, 2])
    elif categories == 5:
        # Strong down, down, flat, up, strong up
        std = returns.std()
        cats = pd.cut(returns,
                      bins=[-np.inf, -2*std, -0.5*std, 0.5*std, 2*std, np.inf],
                      labels=[0, 1, 2, 3, 4])
    else:
        cats = pd.qcut(returns.rank(method='first'), categories,
                       labels=range(categories))

    def calc_entropy(x):
        counts = x.value_counts()
        probs = counts / counts.sum()
        return scipy_entropy(probs, base=2)

    return cats.rolling(window).apply(calc_entropy, raw=False)
```

### Approximate Entropy (ApEn)

```python
def approximate_entropy(series: pd.Series,
                        m: int = 2,
                        r: float = None) -> float:
    """
    Approximate Entropy (ApEn)

    Measures regularity/predictability of time series.
    Lower ApEn = more regular/predictable pattern.

    Parameters:
    -----------
    series : Time series
    m : Embedding dimension (pattern length)
    r : Tolerance (typically 0.1-0.25 * std)

    Returns:
    --------
    ApEn value
    """
    N = len(series)
    if r is None:
        r = 0.2 * series.std()

    x = series.values

    def _phi(m):
        # Create patterns of length m
        patterns = np.array([x[i:i+m] for i in range(N - m + 1)])
        C = np.zeros(len(patterns))

        for i, pattern_i in enumerate(patterns):
            # Count similar patterns
            distances = np.max(np.abs(patterns - pattern_i), axis=1)
            C[i] = np.sum(distances <= r) / len(patterns)

        return np.mean(np.log(C))

    return _phi(m) - _phi(m + 1)


def rolling_approximate_entropy(series: pd.Series,
                                window: int = 50,
                                m: int = 2,
                                r: float = None) -> pd.Series:
    """
    Rolling Approximate Entropy

    Parameters:
    -----------
    series : Time series
    window : Rolling window
    m : Embedding dimension
    r : Tolerance

    Returns:
    --------
    Rolling ApEn series
    """
    if r is None:
        r = 0.2 * series.std()

    def apen(x):
        if len(x) < 10:
            return np.nan
        return approximate_entropy(pd.Series(x), m=m, r=r)

    return series.rolling(window).apply(apen, raw=True)
```

### Sample Entropy (SampEn)

```python
def sample_entropy(series: pd.Series,
                   m: int = 2,
                   r: float = None) -> float:
    """
    Sample Entropy (SampEn)

    More robust than ApEn - doesn't count self-matches

    Parameters:
    -----------
    series : Time series
    m : Embedding dimension
    r : Tolerance

    Returns:
    --------
    SampEn value
    """
    N = len(series)
    if r is None:
        r = 0.2 * series.std()

    x = series.values

    def _count_matches(patterns, r):
        count = 0
        for i in range(len(patterns)):
            for j in range(i + 1, len(patterns)):
                if np.max(np.abs(patterns[i] - patterns[j])) <= r:
                    count += 2  # Count both (i,j) and (j,i)
        return count

    # Patterns of length m
    patterns_m = np.array([x[i:i+m] for i in range(N - m)])
    B = _count_matches(patterns_m, r)

    # Patterns of length m+1
    patterns_m1 = np.array([x[i:i+m+1] for i in range(N - m)])
    A = _count_matches(patterns_m1, r)

    # Avoid division by zero
    if B == 0 or A == 0:
        return 0

    return -np.log(A / B)


def multiscale_sample_entropy(series: pd.Series,
                              max_scale: int = 10,
                              m: int = 2,
                              r: float = None) -> pd.DataFrame:
    """
    Multiscale Sample Entropy (MSE)

    Calculates SampEn at multiple time scales.
    Captures complexity at different horizons.

    Parameters:
    -----------
    series : Time series
    max_scale : Maximum scale factor
    m : Embedding dimension
    r : Tolerance

    Returns:
    --------
    DataFrame with SampEn at each scale
    """
    if r is None:
        r = 0.2 * series.std()

    results = []

    for scale in range(1, max_scale + 1):
        # Coarse-grain at this scale
        n = len(series) // scale
        coarse = np.array([
            series.iloc[i*scale:(i+1)*scale].mean()
            for i in range(n)
        ])

        # Calculate SampEn
        sampen = sample_entropy(pd.Series(coarse), m=m, r=r)

        results.append({
            'scale': scale,
            'sample_entropy': sampen
        })

    return pd.DataFrame(results)
```

### Transfer Entropy

```python
def transfer_entropy(source: pd.Series,
                     target: pd.Series,
                     lag: int = 1,
                     bins: int = 5) -> float:
    """
    Transfer Entropy from source to target

    Measures information flow: How much does knowing
    past of source reduce uncertainty about target's future?

    Parameters:
    -----------
    source : Source time series (potential leader)
    target : Target time series (potential follower)
    lag : Time lag for source
    bins : Discretization bins

    Returns:
    --------
    Transfer entropy value (bits)
    """
    # Discretize
    source_d = pd.qcut(source.rank(method='first'), bins, labels=False)
    target_d = pd.qcut(target.rank(method='first'), bins, labels=False)

    # Create lagged versions
    target_past = target_d.shift(1)
    source_past = source_d.shift(lag)
    target_future = target_d

    # Combine into joint dataframe
    df = pd.DataFrame({
        'target_future': target_future,
        'target_past': target_past,
        'source_past': source_past
    }).dropna()

    # Calculate probabilities
    def joint_prob(*cols):
        grouped = df.groupby(list(cols)).size()
        return grouped / grouped.sum()

    # H(target_future | target_past)
    p_tf_tp = joint_prob('target_future', 'target_past')
    p_tp = joint_prob('target_past')

    h_tf_given_tp = 0
    for (tf, tp), prob in p_tf_tp.items():
        if prob > 0 and p_tp[tp] > 0:
            cond_prob = prob / p_tp[tp]
            h_tf_given_tp -= prob * np.log2(cond_prob)

    # H(target_future | target_past, source_past)
    p_tf_tp_sp = joint_prob('target_future', 'target_past', 'source_past')
    p_tp_sp = joint_prob('target_past', 'source_past')

    h_tf_given_tp_sp = 0
    for (tf, tp, sp), prob in p_tf_tp_sp.items():
        if prob > 0 and (tp, sp) in p_tp_sp.index and p_tp_sp[(tp, sp)] > 0:
            cond_prob = prob / p_tp_sp[(tp, sp)]
            h_tf_given_tp_sp -= prob * np.log2(cond_prob)

    # Transfer entropy = reduction in uncertainty
    return h_tf_given_tp - h_tf_given_tp_sp


def rolling_transfer_entropy(source: pd.Series,
                             target: pd.Series,
                             window: int = 50,
                             lag: int = 1) -> pd.Series:
    """
    Rolling transfer entropy

    Parameters:
    -----------
    source : Source series
    target : Target series
    window : Rolling window
    lag : Time lag

    Returns:
    --------
    Rolling transfer entropy
    """
    result = pd.Series(index=target.index, dtype=float)

    for i in range(window, len(target)):
        src_window = source.iloc[i-window:i]
        tgt_window = target.iloc[i-window:i]

        try:
            result.iloc[i] = transfer_entropy(src_window, tgt_window, lag)
        except:
            result.iloc[i] = np.nan

    return result
```

### Lempel-Ziv Complexity

```python
def lempel_ziv_complexity(series: pd.Series,
                          threshold: float = None) -> float:
    """
    Lempel-Ziv complexity

    Measures how "compressible" the series is.
    Lower = more patterns/predictable
    Higher = more random/complex

    Parameters:
    -----------
    series : Time series
    threshold : Binarization threshold (median if None)

    Returns:
    --------
    Normalized LZ complexity (0 to 1)
    """
    # Binarize series
    if threshold is None:
        threshold = series.median()

    binary = ''.join(['1' if x > threshold else '0' for x in series])

    # LZ76 algorithm
    n = len(binary)
    i = 0
    c = 1
    l = 1
    k = 1
    k_max = 1

    while True:
        if binary[i + k - 1] != binary[l + k - 1]:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
        else:
            k += 1
            if l + k > n:
                c += 1
                break

    # Normalize
    b = n / np.log2(n) if n > 0 else 1
    return c / b


def rolling_lz_complexity(series: pd.Series,
                          window: int = 50) -> pd.Series:
    """
    Rolling Lempel-Ziv complexity

    Parameters:
    -----------
    series : Time series
    window : Rolling window

    Returns:
    --------
    Rolling LZ complexity
    """
    return series.rolling(window).apply(
        lambda x: lempel_ziv_complexity(pd.Series(x)),
        raw=False
    )
```

---

## Complete Entropy Feature System

```python
class EntropyFeatureGenerator:
    """
    Generate comprehensive entropy-based features

    Combines multiple entropy measures for trading signals
    """

    def __init__(self,
                 window: int = 20,
                 entropy_types: List[str] = None):
        """
        Parameters:
        -----------
        window : Default rolling window
        entropy_types : List of entropy types to calculate
                       ['shannon', 'sample', 'apen', 'lz', 'transfer']
        """
        self.window = window
        self.entropy_types = entropy_types or [
            'shannon', 'sample', 'apen', 'lz'
        ]

    def generate_features(self,
                          df: pd.DataFrame,
                          price_col: str = 'close',
                          volume_col: str = 'volume') -> pd.DataFrame:
        """
        Generate all entropy features

        Parameters:
        -----------
        df : OHLCV DataFrame
        price_col : Column for price
        volume_col : Column for volume

        Returns:
        --------
        DataFrame with entropy features
        """
        result = pd.DataFrame(index=df.index)

        # Returns for calculations
        returns = df[price_col].pct_change()

        # Shannon Entropy
        if 'shannon' in self.entropy_types:
            result['entropy_shannon'] = rolling_shannon_entropy(
                returns, window=self.window
            )
            result['entropy_shannon_direction'] = return_entropy(
                df[price_col], window=self.window
            )

        # Sample Entropy
        if 'sample' in self.entropy_types:
            result['entropy_sample'] = returns.rolling(self.window).apply(
                lambda x: sample_entropy(pd.Series(x), m=2),
                raw=True
            )

        # Approximate Entropy
        if 'apen' in self.entropy_types:
            result['entropy_apen'] = rolling_approximate_entropy(
                returns, window=self.window
            )

        # Lempel-Ziv Complexity
        if 'lz' in self.entropy_types:
            result['entropy_lz'] = rolling_lz_complexity(
                returns, window=self.window
            )

        # Volume entropy (if available)
        if volume_col in df.columns:
            result['entropy_volume'] = rolling_shannon_entropy(
                df[volume_col], window=self.window
            )

        # Entropy change (derivative)
        for col in result.columns:
            if col.startswith('entropy_'):
                result[f'{col}_change'] = result[col].diff()

        return result

    def generate_signals(self,
                         entropy_features: pd.DataFrame,
                         threshold_low: float = 0.3,
                         threshold_high: float = 0.7) -> pd.DataFrame:
        """
        Generate trading signals from entropy

        Logic:
        - Low entropy + decreasing = Pattern forming, wait
        - Very low entropy = High confidence pattern, enter
        - Rising entropy = Pattern breaking, exit

        Parameters:
        -----------
        entropy_features : Output from generate_features
        threshold_low : Percentile for low entropy
        threshold_high : Percentile for high entropy

        Returns:
        --------
        DataFrame with signals
        """
        signals = pd.DataFrame(index=entropy_features.index)

        for col in entropy_features.columns:
            if col.startswith('entropy_') and '_change' not in col:
                # Percentile ranks
                pct = entropy_features[col].rank(pct=True)

                # Signals
                signals[f'{col}_low'] = pct < threshold_low
                signals[f'{col}_high'] = pct > threshold_high
                signals[f'{col}_decreasing'] = entropy_features[f'{col}_change'] < 0

        # Combined signal: Low entropy and decreasing = opportunity
        entropy_cols = [c for c in entropy_features.columns
                       if c.startswith('entropy_') and '_change' not in c]

        if entropy_cols:
            main_col = entropy_cols[0]
            signals['opportunity'] = (
                signals[f'{main_col}_low'] &
                signals[f'{main_col}_decreasing']
            )

        return signals
```

---

## Adapting for Futures

### Futures-Specific Entropy

```python
def futures_entropy_features(df: pd.DataFrame,
                             session_col: str = None,
                             window: int = 20) -> pd.DataFrame:
    """
    Entropy features adapted for futures

    Additional considerations:
    - Session boundaries
    - Volume patterns
    - Time-of-day effects

    Parameters:
    -----------
    df : OHLCV DataFrame
    session_col : Session identifier column
    window : Rolling window

    Returns:
    --------
    DataFrame with futures entropy features
    """
    result = pd.DataFrame(index=df.index)
    returns = df['close'].pct_change()

    # Standard entropy features
    generator = EntropyFeatureGenerator(window=window)
    standard_features = generator.generate_features(df)
    result = pd.concat([result, standard_features], axis=1)

    # Session-specific entropy (reset each session)
    if session_col and session_col in df.columns:
        session_entropy = []

        for session, group in df.groupby(session_col):
            if len(group) > window:
                sess_returns = group['close'].pct_change()
                sess_entropy_vals = rolling_shannon_entropy(
                    sess_returns, window=min(window, len(group) // 2)
                )
                session_entropy.append(sess_entropy_vals)

        if session_entropy:
            result['entropy_session'] = pd.concat(session_entropy)

    # Volume-price entropy relationship
    if 'volume' in df.columns:
        # High volume with low price entropy = informed trading
        vol_entropy = rolling_shannon_entropy(df['volume'], window=window)
        price_entropy = result.get('entropy_shannon', 0)

        if isinstance(price_entropy, pd.Series):
            result['entropy_vol_price_ratio'] = vol_entropy / (price_entropy + 1e-10)

    # Range entropy (price range predictability)
    price_range = df['high'] - df['low']
    result['entropy_range'] = rolling_shannon_entropy(price_range, window=window)

    return result


def detect_informed_trading(df: pd.DataFrame,
                            window: int = 20,
                            entropy_threshold: float = 0.3) -> pd.Series:
    """
    Detect potential informed trading using entropy

    Informed trading characteristics:
    - Unusually low entropy (orderly flow)
    - High volume
    - Directional bias

    Parameters:
    -----------
    df : OHLCV DataFrame
    window : Rolling window
    entropy_threshold : Percentile threshold for low entropy

    Returns:
    --------
    Series with informed trading probability
    """
    returns = df['close'].pct_change()

    # Price entropy
    price_entropy = rolling_shannon_entropy(returns, window=window)
    price_entropy_pct = price_entropy.rank(pct=True)

    # Volume surge
    vol_ma = df['volume'].rolling(window * 2).mean()
    vol_ratio = df['volume'] / vol_ma

    # Directional bias
    direction = returns.rolling(window).apply(
        lambda x: abs(x.sum()) / x.abs().sum() if x.abs().sum() > 0 else 0
    )

    # Combine indicators
    informed_score = (
        (price_entropy_pct < entropy_threshold).astype(float) * 0.4 +
        (vol_ratio > 1.5).astype(float) * 0.3 +
        (direction > 0.6).astype(float) * 0.3
    )

    return informed_score


def market_efficiency_entropy(df: pd.DataFrame,
                              windows: List[int] = [5, 10, 20, 50]) -> pd.DataFrame:
    """
    Measure market efficiency across time scales

    Efficient market → High entropy (random)
    Inefficient market → Low entropy (patterns)

    Parameters:
    -----------
    df : OHLCV DataFrame
    windows : List of windows for multi-scale analysis

    Returns:
    --------
    DataFrame with efficiency measures at each scale
    """
    result = pd.DataFrame(index=df.index)
    returns = df['close'].pct_change()

    for window in windows:
        # Shannon entropy
        result[f'efficiency_{window}'] = rolling_shannon_entropy(
            returns, window=window
        )

        # Normalize to [0, 1] where 1 = max efficiency
        max_entropy = np.log2(10)  # Max for 10 bins
        result[f'efficiency_{window}'] /= max_entropy

    # Average across scales
    efficiency_cols = [c for c in result.columns if c.startswith('efficiency_')]
    result['efficiency_avg'] = result[efficiency_cols].mean(axis=1)

    return result
```

---

## Trading Signals from Entropy

```python
def entropy_trading_strategy(df: pd.DataFrame,
                             entropy_features: pd.DataFrame,
                             lookback: int = 5,
                             entry_percentile: float = 0.2,
                             exit_percentile: float = 0.7) -> pd.DataFrame:
    """
    Generate trading signals from entropy analysis

    Strategy:
    1. Low entropy + decreasing = Orderly market, follow trend
    2. Very low entropy = Strong pattern, enter position
    3. Rising entropy = Pattern breakdown, exit/reverse

    Parameters:
    -----------
    df : OHLCV DataFrame
    entropy_features : Entropy feature DataFrame
    lookback : Bars to look at entropy change
    entry_percentile : Low entropy threshold for entry
    exit_percentile : High entropy threshold for exit

    Returns:
    --------
    DataFrame with trading signals
    """
    signals = pd.DataFrame(index=df.index)
    signals['signal'] = 0
    signals['confidence'] = 0.0

    # Primary entropy measure
    if 'entropy_sample' in entropy_features.columns:
        entropy = entropy_features['entropy_sample']
    elif 'entropy_shannon' in entropy_features.columns:
        entropy = entropy_features['entropy_shannon']
    else:
        entropy = list(entropy_features.columns)[0]
        entropy = entropy_features[entropy]

    # Entropy percentile ranks
    entropy_pct = entropy.rolling(100).apply(
        lambda x: (x.iloc[-1] <= x).mean()
    )

    # Entropy momentum
    entropy_change = entropy.diff(lookback)

    # Direction from price
    returns = df['close'].pct_change()
    direction = returns.rolling(lookback).mean()

    for i in range(lookback, len(df)):
        # Low entropy = pattern detected
        if entropy_pct.iloc[i] < entry_percentile:
            # Decreasing entropy = pattern strengthening
            if entropy_change.iloc[i] < 0:
                # Follow the trend direction
                if direction.iloc[i] > 0:
                    signals.iloc[i, signals.columns.get_loc('signal')] = 1
                else:
                    signals.iloc[i, signals.columns.get_loc('signal')] = -1

                # Confidence based on how low entropy is
                signals.iloc[i, signals.columns.get_loc('confidence')] = \
                    1 - entropy_pct.iloc[i]

        # Rising entropy = exit
        elif entropy_pct.iloc[i] > exit_percentile and entropy_change.iloc[i] > 0:
            signals.iloc[i, signals.columns.get_loc('signal')] = 0

    return signals
```

---

## Recommended Parameters

### By Timeframe

| Timeframe | Window | m (SampEn) | r (SampEn) |
|-----------|--------|------------|------------|
| Daily | 20 | 2 | 0.2 * std |
| Hourly | 24 | 2 | 0.15 * std |
| 15-min | 32 | 2 | 0.15 * std |
| 5-min | 50 | 2 | 0.1 * std |

### By Asset

| Asset | Typical Entropy Range | Notes |
|-------|----------------------|-------|
| ES/MES | 0.6-0.9 (Shannon) | Efficient |
| GC/MGC | 0.5-0.8 | Some patterns |
| CL/MCL | 0.7-0.95 | High efficiency |
| ZB/ZN | 0.4-0.7 | More patterns |

---

## Advantages

1. **Pattern detection**: Identifies orderly vs random flow
2. **Model-free**: No assumptions about distribution
3. **Multi-scale**: Captures patterns at different horizons
4. **Leading indicator**: Often precedes price moves
5. **Information detection**: Can signal informed trading

## Limitations

1. **Computational cost**: Sample entropy is O(n^2)
2. **Parameter sensitivity**: m and r affect results
3. **Interpretation**: Abstract concept
4. **Noise**: Short windows may be unreliable

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Wrong window | Too short = noise, too long = lag | Match to trading horizon |
| Same params all assets | Different volatility profiles | Calibrate r per asset |
| Ignoring volume | Missing information | Include volume entropy |
| Using raw prices | Non-stationary | Use returns |
| No smoothing | Noisy signals | Apply moving average |

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 18

2. Pincus, S.M. (1991) - "Approximate Entropy as a Measure of System Complexity"

3. Richman, J.S. & Moorman, J.R. (2000) - "Physiological Time-Series Analysis Using Approximate Entropy and Sample Entropy"

4. Schreiber, T. (2000) - "Measuring Information Transfer"

5. Lempel, A. & Ziv, J. (1976) - "On the Complexity of Finite Sequences"
