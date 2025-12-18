# Fractional Differentiation

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Feature engineering for ML trading models
**Adaptation:** Creating stationary features while preserving memory for futures prediction

Fractional Differentiation is a technique to make time series **stationary** (required for ML) while **preserving memory** (information about past values). Standard differencing (d=1) makes series stationary but destroys too much information.

---

## Core Concept

### The Stationarity-Memory Trade-off

```
Problem:
- ML models require stationary inputs (no trend, constant variance)
- Price series are non-stationary (trending, unit root)
- Standard fix: First difference → Δp_t = p_t - p_{t-1}

But:
- First differencing (d=1) makes series stationary
- BUT it removes almost all memory (correlation with past)
- Result: Predictive power is lost

Solution:
- Fractional differencing: d ∈ [0, 1]
- d=0: Original series (max memory, non-stationary)
- d=1: First difference (stationary, min memory)
- d=0.3-0.5: Sweet spot (stationary enough, preserves memory)
```

### Mathematical Foundation

Fractional differencing operator:
```
(1 - B)^d = Σ_{k=0}^{∞} C(d,k) * (-B)^k

Where:
- B = backshift operator (B * x_t = x_{t-1})
- d = differencing order (can be fractional)
- C(d,k) = binomial coefficient for fractional d
```

For fractional d:
```
C(d,k) = d * (d-1) * (d-2) * ... * (d-k+1) / k!

Or recursively:
C(d,0) = 1
C(d,k) = C(d,k-1) * (d-k+1) / k
```

---

## Implementation

### Basic Fractional Differentiation

```python
import numpy as np
import pandas as pd
from typing import Tuple

def get_weights(d: float, size: int) -> np.ndarray:
    """
    Calculate weights for fractional differentiation

    Parameters:
    -----------
    d : Fractional differencing order
    size : Number of weights to calculate

    Returns:
    --------
    Array of weights
    """
    w = [1.]
    for k in range(1, size):
        w_ = -w[-1] * (d - k + 1) / k
        w.append(w_)
    return np.array(w[::-1]).reshape(-1, 1)


def frac_diff(series: pd.Series,
              d: float,
              threshold: float = 1e-5) -> pd.Series:
    """
    Standard fractional differentiation

    Parameters:
    -----------
    series : Price series
    d : Differencing order (0 < d < 1)
    threshold : Weight threshold for truncation

    Returns:
    --------
    Fractionally differenced series
    """
    # Calculate weights
    weights = get_weights(d, len(series))

    # Determine weight cutoff
    weights_cumsum = np.cumsum(abs(weights))
    weights_cumsum /= weights_cumsum[-1]
    skip = (weights_cumsum > threshold).sum()

    # Apply weights
    output = {}
    for i in range(skip, len(series)):
        loc = series.index[i]
        if np.isfinite(series.iloc[i]):
            output[loc] = np.dot(
                weights[-(i+1):, :].T,
                series.iloc[:i+1].values
            )[0]

    return pd.Series(output)


def frac_diff_ffd(series: pd.Series,
                  d: float,
                  threshold: float = 1e-5) -> pd.Series:
    """
    Fixed-width window fractional differentiation (FFD)

    More efficient than standard method for large datasets

    Parameters:
    -----------
    series : Price series
    d : Differencing order
    threshold : Minimum weight to include

    Returns:
    --------
    Fractionally differenced series
    """
    # Get weights
    w = get_weights_ffd(d, threshold)
    width = len(w) - 1

    # Apply convolution
    output = {}
    for i in range(width, len(series)):
        loc = series.index[i]
        if np.isfinite(series.iloc[i-width:i+1]).all():
            output[loc] = np.dot(w.T, series.iloc[i-width:i+1])[0]

    return pd.Series(output)


def get_weights_ffd(d: float, threshold: float = 1e-5) -> np.ndarray:
    """
    Get fixed-width window weights

    Truncates when |weight| < threshold
    """
    w = [1.]
    k = 1
    while True:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < threshold:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1]).reshape(-1, 1)
```

### Finding Optimal d

```python
from statsmodels.tsa.stattools import adfuller

def find_min_d(series: pd.Series,
               d_range: np.ndarray = None,
               significance: float = 0.05) -> Tuple[float, pd.DataFrame]:
    """
    Find minimum d that makes series stationary

    Uses Augmented Dickey-Fuller test

    Parameters:
    -----------
    series : Price series
    d_range : Range of d values to test
    significance : ADF test significance level

    Returns:
    --------
    Tuple of (optimal_d, results_dataframe)
    """
    if d_range is None:
        d_range = np.linspace(0, 1, 21)

    results = []

    for d in d_range:
        try:
            diff_series = frac_diff_ffd(series, d)
            diff_series = diff_series.dropna()

            if len(diff_series) < 20:
                continue

            # ADF test
            adf_stat, pvalue, _, _, critical_values, _ = adfuller(
                diff_series, maxlag=12, autolag='AIC'
            )

            # Correlation with original (memory measure)
            corr = diff_series.corr(series.loc[diff_series.index])

            results.append({
                'd': d,
                'adf_stat': adf_stat,
                'pvalue': pvalue,
                'critical_1%': critical_values['1%'],
                'critical_5%': critical_values['5%'],
                'is_stationary': pvalue < significance,
                'correlation': corr
            })
        except:
            continue

    results_df = pd.DataFrame(results)

    # Find minimum d that achieves stationarity
    stationary_results = results_df[results_df['is_stationary']]
    if len(stationary_results) > 0:
        optimal_d = stationary_results['d'].min()
    else:
        optimal_d = 1.0  # Fall back to first difference

    return optimal_d, results_df


def plot_stationarity_vs_memory(results_df: pd.DataFrame):
    """
    Visualize trade-off between stationarity and memory
    """
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # ADF statistic (stationarity)
    ax1.plot(results_df['d'], results_df['adf_stat'], 'b-', label='ADF Stat')
    ax1.axhline(y=results_df['critical_5%'].iloc[0], color='r',
                linestyle='--', label='5% Critical')
    ax1.set_xlabel('Differencing Order (d)')
    ax1.set_ylabel('ADF Statistic', color='b')
    ax1.legend(loc='upper left')

    # Correlation (memory)
    ax2 = ax1.twinx()
    ax2.plot(results_df['d'], results_df['correlation'], 'g-', label='Correlation')
    ax2.set_ylabel('Correlation with Original', color='g')
    ax2.legend(loc='upper right')

    plt.title('Stationarity vs Memory Trade-off')
    plt.show()
```

### Complete Feature Engineering System

```python
class FractionalDifferentiator:
    """
    Fractional differentiation for feature engineering

    Creates stationary features while preserving predictive memory
    """

    def __init__(self,
                 significance: float = 0.05,
                 method: str = 'ffd',
                 threshold: float = 1e-5):
        """
        Parameters:
        -----------
        significance : ADF test significance level
        method : 'standard' or 'ffd' (fixed-width)
        threshold : Weight truncation threshold
        """
        self.significance = significance
        self.method = method
        self.threshold = threshold
        self.optimal_d = {}

    def fit(self, df: pd.DataFrame) -> 'FractionalDifferentiator':
        """
        Find optimal d for each column

        Parameters:
        -----------
        df : DataFrame with columns to difference

        Returns:
        --------
        Self
        """
        for col in df.columns:
            optimal_d, _ = find_min_d(
                df[col],
                significance=self.significance
            )
            self.optimal_d[col] = optimal_d
            print(f"{col}: optimal d = {optimal_d:.2f}")

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fractional differentiation

        Parameters:
        -----------
        df : DataFrame to transform

        Returns:
        --------
        Transformed DataFrame
        """
        result = {}

        for col in df.columns:
            d = self.optimal_d.get(col, 0.5)

            if self.method == 'ffd':
                result[col] = frac_diff_ffd(df[col], d, self.threshold)
            else:
                result[col] = frac_diff(df[col], d, self.threshold)

        return pd.DataFrame(result)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step
        """
        self.fit(df)
        return self.transform(df)
```

---

## Adapting for Futures

### Key Considerations

| Aspect | Equities | Futures |
|--------|----------|---------|
| Typical d | 0.3-0.5 | 0.2-0.4 (more mean-reverting) |
| Series | Log prices | Prices or log prices |
| Frequency | Daily | Can use intraday |
| Memory | Long-term | Session-based often |

### Futures Implementation

```python
def futures_frac_diff_features(df: pd.DataFrame,
                               price_col: str = 'close',
                               d_close: float = None,
                               d_volume: float = None,
                               d_oi: float = None) -> pd.DataFrame:
    """
    Create fractionally differenced features for futures

    Parameters:
    -----------
    df : OHLCV + OI DataFrame
    price_col : Column to use for price
    d_close : Differencing order for close (auto if None)
    d_volume : Differencing order for volume
    d_oi : Differencing order for open interest

    Returns:
    --------
    DataFrame with fractionally differenced features
    """
    result = df.copy()

    # Price (log)
    log_close = np.log(df[price_col])
    if d_close is None:
        d_close, _ = find_min_d(log_close)
    result['frac_diff_close'] = frac_diff_ffd(log_close, d_close)

    # Volume (typically needs less differencing)
    if 'volume' in df.columns:
        log_vol = np.log(df['volume'].replace(0, np.nan))
        if d_volume is None:
            d_volume, _ = find_min_d(log_vol.dropna())
        result['frac_diff_volume'] = frac_diff_ffd(log_vol, d_volume)

    # Open Interest (if available)
    if 'open_interest' in df.columns and d_oi is not None:
        log_oi = np.log(df['open_interest'].replace(0, np.nan))
        result['frac_diff_oi'] = frac_diff_ffd(log_oi, d_oi)

    return result


def multi_d_features(series: pd.Series,
                     d_values: list = [0.2, 0.3, 0.4, 0.5]) -> pd.DataFrame:
    """
    Create multiple fractional difference features

    Using multiple d values captures different time scales
    """
    features = {}
    for d in d_values:
        features[f'frac_diff_{d}'] = frac_diff_ffd(series, d)

    return pd.DataFrame(features)


def session_aware_frac_diff(df: pd.DataFrame,
                            session_col: str = 'session',
                            d: float = 0.3) -> pd.Series:
    """
    Apply fractional differentiation within trading sessions

    For futures, memory may not carry across sessions
    (overnight gaps reset the process)
    """
    results = []

    for session, group in df.groupby(session_col):
        if len(group) > 10:  # Minimum bars
            diff_group = frac_diff_ffd(group['close'], d)
            results.append(diff_group)

    return pd.concat(results)
```

---

## Recommended Parameters

### By Asset Class

| Asset | Typical d | Notes |
|-------|-----------|-------|
| Equity indices | 0.35-0.45 | Trending |
| Interest rates | 0.25-0.35 | Mean-reverting |
| Commodities | 0.30-0.40 | Mixed |
| FX | 0.25-0.35 | Mean-reverting |
| Crypto | 0.40-0.50 | Highly trending |

### By Timeframe

| Timeframe | Typical d | Threshold |
|-----------|-----------|-----------|
| Daily | 0.3-0.5 | 1e-5 |
| Hourly | 0.2-0.4 | 1e-4 |
| 5-min | 0.15-0.30 | 1e-3 |
| Tick | 0.1-0.2 | 1e-2 |

### Futures Specific

| Instrument | Typical d | Notes |
|------------|-----------|-------|
| ES/MES | 0.35 | Standard index behavior |
| NQ/MNQ | 0.40 | More trending |
| GC/MGC | 0.30 | Some mean reversion |
| CL/MCL | 0.35 | Volatile, trending |
| ZB/ZN | 0.25 | Strong mean reversion |

---

## Validation

### Check Stationarity

```python
def validate_transformation(original: pd.Series,
                            transformed: pd.Series) -> dict:
    """
    Validate fractional differentiation results
    """
    from statsmodels.tsa.stattools import adfuller

    # Original series ADF
    adf_orig = adfuller(original.dropna())

    # Transformed series ADF
    adf_trans = adfuller(transformed.dropna())

    # Correlation (memory preservation)
    common_idx = original.index.intersection(transformed.index)
    corr = original.loc[common_idx].corr(transformed.loc[common_idx])

    return {
        'original_adf_stat': adf_orig[0],
        'original_pvalue': adf_orig[1],
        'original_stationary': adf_orig[1] < 0.05,
        'transformed_adf_stat': adf_trans[0],
        'transformed_pvalue': adf_trans[1],
        'transformed_stationary': adf_trans[1] < 0.05,
        'correlation_preserved': corr,
        'memory_loss': 1 - abs(corr)
    }
```

### Feature Importance Check

```python
def compare_feature_importance(X_original: pd.DataFrame,
                               X_fracdiff: pd.DataFrame,
                               y: pd.Series,
                               model) -> pd.DataFrame:
    """
    Compare feature importance before/after frac diff
    """
    # Fit on original
    common_idx = X_original.index.intersection(y.index)
    model.fit(X_original.loc[common_idx], y.loc[common_idx])
    imp_orig = model.feature_importances_

    # Fit on frac diff
    common_idx = X_fracdiff.index.intersection(y.index)
    model.fit(X_fracdiff.loc[common_idx], y.loc[common_idx])
    imp_fracdiff = model.feature_importances_

    return pd.DataFrame({
        'feature': X_original.columns,
        'importance_original': imp_orig,
        'importance_fracdiff': imp_fracdiff,
        'improvement': imp_fracdiff - imp_orig
    }).sort_values('improvement', ascending=False)
```

---

## Advantages

1. **Preserves memory**: Unlike first differencing, keeps historical correlation
2. **Achieves stationarity**: Makes series suitable for ML
3. **Optimal trade-off**: Minimum information loss for stationarity
4. **Flexible**: Different d for different features
5. **Proven**: Widely used in financial ML

## Limitations

1. **Computational cost**: Requires convolution operations
2. **Window effects**: FFD needs sufficient history
3. **Parameter selection**: Finding optimal d requires testing
4. **Non-trivial interpretation**: Fractional differences are abstract

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Using d=1 always | Loses too much memory | Find minimum d |
| Ignoring stationarity test | May not be stationary enough | Validate with ADF |
| Same d for all features | Features have different properties | Fit d per feature |
| Short history | FFD needs lag history | Ensure sufficient data |
| Forgetting to normalize | Scale issues in ML | Standardize after frac diff |

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 5

2. Hosking, J.R.M. (1981) - "Fractional Differencing"

3. mlfinlab library - Implementation

4. Hudson & Thames - "Fractionally Differentiated Features"
