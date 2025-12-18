# Purged Cross-Validation

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Proper backtesting for financial ML models
**Adaptation:** Leak-free model validation for futures trading strategies

Purged Cross-Validation (PurgedKFold) prevents data leakage in financial time series by removing observations that overlap between train and test sets. Standard k-fold CV is WRONG for financial data because it allows future information to leak into training.

---

## Core Concept

### The Problem with Standard CV

```
Standard K-Fold CV assumes IID data:
- Observations are Independent
- Observations are Identically Distributed

Financial time series violates BOTH:
- Observations are serially correlated
- Distributions change over time (non-stationary)

Result: Standard CV gives overly optimistic results
```

### Example of Data Leakage

```
Say we predict 5-day forward returns:

Observation at t=100: Uses data from t=96-100, predicts t=101-105
Observation at t=102: Uses data from t=98-102, predicts t=103-107

If t=100 is in TRAIN and t=102 is in TEST:
- Training observation's label (t=101-105) overlaps test (t=103-107)
- Model "sees" test outcomes during training!

This is LEAKAGE - leads to false confidence in model
```

### Solution: Purged K-Fold

```
Purged K-Fold CV:
1. Standard k-fold split
2. Remove train samples whose labels overlap test samples (PURGE)
3. Add embargo gap between train and test (EMBARGO)

Result: Zero leakage, realistic performance estimates
```

---

## Implementation

### Basic Purged K-Fold

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator
from typing import Iterator, Tuple, List

class PurgedKFold(BaseCrossValidator):
    """
    Purged K-Fold cross-validation for financial time series

    Prevents leakage by:
    1. Purging: Removing train samples overlapping with test
    2. Embargo: Adding gap between train and test periods
    """

    def __init__(self,
                 n_splits: int = 5,
                 t1: pd.Series = None,
                 pct_embargo: float = 0.01):
        """
        Parameters:
        -----------
        n_splits : Number of folds
        t1 : Series mapping observation time to label end time
             Index = observation time, Value = label end time
        pct_embargo : Fraction of observations to embargo after test
        """
        self.n_splits = n_splits
        self.t1 = t1
        self.pct_embargo = pct_embargo

    def split(self,
              X: pd.DataFrame,
              y: pd.Series = None,
              groups=None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test indices with purging and embargo

        Yields:
        -------
        train_indices, test_indices for each fold
        """
        if self.t1 is None:
            raise ValueError("t1 must be provided")

        # Ensure indices match
        indices = np.arange(len(X))

        # Calculate embargo
        embargo = int(len(X) * self.pct_embargo)

        # Standard k-fold bounds
        test_starts = [
            (i * len(X)) // self.n_splits
            for i in range(self.n_splits)
        ]
        test_starts.append(len(X))

        for i in range(self.n_splits):
            test_start = test_starts[i]
            test_end = test_starts[i + 1]

            # Test indices
            test_indices = indices[test_start:test_end]

            # Get test time range
            test_times = self.t1.index[test_start:test_end]
            test_start_time = test_times.min()
            test_end_time = self.t1.iloc[test_start:test_end].max()

            # Train indices (before test)
            train_indices = indices[:test_start]

            # Purge: Remove train samples whose labels overlap test
            if len(train_indices) > 0:
                train_t1 = self.t1.iloc[train_indices]
                # Keep only samples where label ends before test starts
                purge_mask = train_t1 < test_start_time
                train_indices = train_indices[purge_mask.values]

            # Also include indices after test with embargo
            after_test = indices[test_end + embargo:]

            # Purge after-test samples too
            if len(after_test) > 0:
                after_t1 = self.t1.iloc[after_test]
                # These should be fine, but check anyway
                after_times = self.t1.index[after_test]
                purge_mask = after_times > test_end_time
                after_test = after_test[purge_mask.values]

            train_indices = np.concatenate([train_indices, after_test])

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits


def get_train_times(t1: pd.Series,
                    test_times: pd.Index) -> pd.Series:
    """
    Get train times that don't overlap with test times

    Parameters:
    -----------
    t1 : Series mapping observation to label end time
    test_times : Test period time indices

    Returns:
    --------
    Series of valid train observation times
    """
    train_t1 = t1.copy()

    test_start = test_times.min()
    test_end = t1.loc[test_times].max()

    # Remove samples where:
    # 1. Observation starts after test start (forward leak)
    # 2. Label ends after test start (backward leak)
    for obs_time, label_end in t1.items():
        if obs_time >= test_start and obs_time <= test_end:
            # Observation is in test period
            train_t1.drop(obs_time, inplace=True)
        elif label_end > test_start and obs_time < test_start:
            # Label overlaps test period
            train_t1.drop(obs_time, inplace=True)

    return train_t1
```

### Embargo Implementation

```python
def get_embargo_times(t1: pd.Series,
                      test_times: pd.Index,
                      pct_embargo: float = 0.01) -> pd.Series:
    """
    Apply embargo to prevent leakage from test to subsequent train

    Even after test ends, some samples may have information
    about test period outcomes (autocorrelation)

    Parameters:
    -----------
    t1 : Observation to label end mapping
    test_times : Test period indices
    pct_embargo : Embargo as fraction of total samples

    Returns:
    --------
    Valid train times after embargo
    """
    test_end = t1.loc[test_times].max()
    embargo_end = test_end + pd.Timedelta(
        days=int(len(t1) * pct_embargo)
    )

    # Remove samples in embargo period
    valid_times = t1[
        (t1.index < test_times.min()) |
        (t1.index > embargo_end)
    ]

    return valid_times


class PurgedKFoldEmbargo(PurgedKFold):
    """
    Purged K-Fold with enhanced embargo handling
    """

    def __init__(self,
                 n_splits: int = 5,
                 t1: pd.Series = None,
                 pct_embargo: float = 0.01,
                 embargo_td: pd.Timedelta = None):
        """
        Parameters:
        -----------
        n_splits : Number of folds
        t1 : Observation to label end mapping
        pct_embargo : Embargo as percentage of samples
        embargo_td : Explicit embargo as timedelta (overrides pct_embargo)
        """
        super().__init__(n_splits, t1, pct_embargo)
        self.embargo_td = embargo_td

    def split(self,
              X: pd.DataFrame,
              y: pd.Series = None,
              groups=None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Split with embargo applied both before and after test
        """
        if self.t1 is None:
            raise ValueError("t1 must be provided")

        indices = np.arange(len(X))

        # Calculate embargo in samples
        if self.embargo_td is not None:
            # Convert timedelta to approximate number of samples
            avg_gap = (self.t1.index[-1] - self.t1.index[0]) / len(self.t1)
            embargo = int(self.embargo_td / avg_gap)
        else:
            embargo = int(len(X) * self.pct_embargo)

        test_starts = [
            (i * len(X)) // self.n_splits
            for i in range(self.n_splits)
        ]
        test_starts.append(len(X))

        for i in range(self.n_splits):
            test_start = test_starts[i]
            test_end = test_starts[i + 1]

            test_indices = indices[test_start:test_end]

            # Get time bounds
            test_start_time = self.t1.index[test_start]
            test_end_time = self.t1.iloc[test_start:test_end].max()

            # Pre-test training (with purging)
            pre_train = indices[:max(0, test_start - embargo)]
            if len(pre_train) > 0:
                train_t1 = self.t1.iloc[pre_train]
                purge_mask = train_t1 < test_start_time
                pre_train = pre_train[purge_mask.values]

            # Post-test training (with embargo)
            post_train = indices[test_end + embargo:]

            train_indices = np.concatenate([pre_train, post_train])

            yield train_indices, test_indices
```

### Combinatorial Purged CV

```python
from itertools import combinations

class CombinatorialPurgedKFold(BaseCrossValidator):
    """
    Combinatorial Purged K-Fold for more robust estimates

    Instead of single train/test split per fold, generates
    all combinations of n_test_splits for testing.

    Provides more backtest paths = better confidence intervals
    """

    def __init__(self,
                 n_splits: int = 5,
                 n_test_splits: int = 2,
                 t1: pd.Series = None,
                 pct_embargo: float = 0.01):
        """
        Parameters:
        -----------
        n_splits : Total number of groups to create
        n_test_splits : Number of groups to use for testing
        t1 : Observation to label end mapping
        pct_embargo : Embargo percentage
        """
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.t1 = t1
        self.pct_embargo = pct_embargo

    def split(self,
              X: pd.DataFrame,
              y: pd.Series = None,
              groups=None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate all combinations of test folds
        """
        indices = np.arange(len(X))
        embargo = int(len(X) * self.pct_embargo)

        # Create groups
        groups = np.array_split(indices, self.n_splits)

        # Generate all combinations of test groups
        for test_group_indices in combinations(
            range(self.n_splits), self.n_test_splits
        ):
            # Test indices
            test_indices = np.concatenate(
                [groups[i] for i in test_group_indices]
            )

            # Train indices (remaining groups)
            train_group_indices = [
                i for i in range(self.n_splits)
                if i not in test_group_indices
            ]
            train_indices = np.concatenate(
                [groups[i] for i in train_group_indices]
            )

            # Apply purging
            if self.t1 is not None:
                test_start_time = self.t1.index[test_indices.min()]
                test_end_time = self.t1.iloc[test_indices].max()

                # Purge train samples overlapping test
                train_t1 = self.t1.iloc[train_indices]
                purge_mask = (train_t1 < test_start_time) | \
                            (self.t1.index[train_indices] > test_end_time)
                train_indices = train_indices[purge_mask.values]

            yield train_indices, np.sort(test_indices)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        from math import comb
        return comb(self.n_splits, self.n_test_splits)
```

---

## Creating t1 Mapping

### For Standard Forward Returns

```python
def create_t1_forward_returns(df: pd.DataFrame,
                              forward_periods: int = 5) -> pd.Series:
    """
    Create t1 mapping for forward return prediction

    Parameters:
    -----------
    df : DataFrame with datetime index
    forward_periods : Number of periods for forward return

    Returns:
    --------
    Series mapping observation time to label end time
    """
    t1 = pd.Series(index=df.index, dtype='datetime64[ns]')

    for i in range(len(df) - forward_periods):
        t1.iloc[i] = df.index[i + forward_periods]

    # Drop NaT values
    t1 = t1.dropna()

    return t1


def create_t1_triple_barrier(df: pd.DataFrame,
                             events: pd.DataFrame) -> pd.Series:
    """
    Create t1 mapping from triple barrier events

    Parameters:
    -----------
    df : OHLCV DataFrame
    events : DataFrame with 't1' column (barrier touch time)

    Returns:
    --------
    t1 mapping
    """
    return events['t1']


def create_t1_variable_horizon(df: pd.DataFrame,
                               min_periods: int = 1,
                               max_periods: int = 10,
                               volatility_window: int = 20) -> pd.Series:
    """
    Create t1 with variable horizon based on volatility

    Higher volatility → shorter horizon
    Lower volatility → longer horizon

    Parameters:
    -----------
    df : DataFrame with close prices
    min_periods : Minimum forward periods
    max_periods : Maximum forward periods
    volatility_window : Window for volatility calculation

    Returns:
    --------
    t1 mapping with variable horizons
    """
    returns = df['close'].pct_change()
    vol = returns.rolling(volatility_window).std()

    # Normalize volatility to [0, 1]
    vol_norm = (vol - vol.min()) / (vol.max() - vol.min())

    # Invert: high vol → low value → shorter horizon
    horizon = (1 - vol_norm) * (max_periods - min_periods) + min_periods
    horizon = horizon.fillna(max_periods).astype(int)

    t1 = pd.Series(index=df.index, dtype='datetime64[ns]')

    for i in range(len(df)):
        h = min(horizon.iloc[i], len(df) - i - 1)
        if h > 0:
            t1.iloc[i] = df.index[i + h]

    return t1.dropna()
```

---

## Complete CV System

```python
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score
import warnings

class FinancialCrossValidator:
    """
    Complete cross-validation system for financial ML

    Handles:
    - Purging
    - Embargo
    - Sample weights
    - Performance metrics
    """

    def __init__(self,
                 n_splits: int = 5,
                 pct_embargo: float = 0.01,
                 scoring: str = 'accuracy'):
        """
        Parameters:
        -----------
        n_splits : Number of CV folds
        pct_embargo : Embargo percentage
        scoring : Metric to optimize
        """
        self.n_splits = n_splits
        self.pct_embargo = pct_embargo
        self.scoring = scoring
        self.results = []

    def cross_validate(self,
                       model,
                       X: pd.DataFrame,
                       y: pd.Series,
                       t1: pd.Series,
                       sample_weight: pd.Series = None) -> dict:
        """
        Run purged cross-validation

        Parameters:
        -----------
        model : sklearn-compatible model
        X : Features
        y : Labels
        t1 : Observation to label end mapping
        sample_weight : Optional sample weights

        Returns:
        --------
        Dict with CV results
        """
        cv = PurgedKFold(
            n_splits=self.n_splits,
            t1=t1,
            pct_embargo=self.pct_embargo
        )

        scores = []
        predictions = pd.Series(index=X.index, dtype=float)

        for fold, (train_idx, test_idx) in enumerate(cv.split(X)):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]

            # Fit with sample weights if provided
            if sample_weight is not None:
                sw_train = sample_weight.iloc[train_idx]
                model.fit(X_train, y_train, sample_weight=sw_train)
            else:
                model.fit(X_train, y_train)

            # Predict
            y_pred = model.predict(X_test)
            predictions.iloc[test_idx] = y_pred

            # Score
            score = accuracy_score(y_test, y_pred)
            scores.append(score)

            self.results.append({
                'fold': fold,
                'train_size': len(train_idx),
                'test_size': len(test_idx),
                'score': score
            })

        return {
            'scores': scores,
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'predictions': predictions,
            'results': pd.DataFrame(self.results)
        }

    def compare_with_standard_cv(self,
                                 model,
                                 X: pd.DataFrame,
                                 y: pd.Series,
                                 t1: pd.Series) -> dict:
        """
        Compare purged CV with standard CV to show leakage impact
        """
        from sklearn.model_selection import KFold

        # Standard CV (with leakage)
        standard_cv = KFold(n_splits=self.n_splits, shuffle=False)
        standard_scores = cross_val_score(model, X, y, cv=standard_cv)

        # Purged CV (no leakage)
        purged_result = self.cross_validate(model, X, y, t1)

        print("=== CV Comparison ===")
        print(f"Standard CV: {np.mean(standard_scores):.4f} +/- {np.std(standard_scores):.4f}")
        print(f"Purged CV:   {purged_result['mean_score']:.4f} +/- {purged_result['std_score']:.4f}")
        print(f"Leakage bias: {np.mean(standard_scores) - purged_result['mean_score']:.4f}")

        return {
            'standard_mean': np.mean(standard_scores),
            'standard_std': np.std(standard_scores),
            'purged_mean': purged_result['mean_score'],
            'purged_std': purged_result['std_score'],
            'leakage_bias': np.mean(standard_scores) - purged_result['mean_score']
        }
```

---

## Adapting for Futures

### Session-Aware CV for Futures

```python
def futures_purged_cv(df: pd.DataFrame,
                      t1: pd.Series,
                      n_splits: int = 5,
                      session_col: str = None,
                      embargo_sessions: int = 1) -> PurgedKFold:
    """
    Purged CV adapted for futures trading

    Additional considerations:
    - Session boundaries (overnight gaps)
    - Contract rolls
    - Holiday gaps

    Parameters:
    -----------
    df : OHLCV DataFrame
    t1 : Observation to label end mapping
    n_splits : Number of CV folds
    session_col : Column identifying trading sessions
    embargo_sessions : Number of sessions to embargo

    Returns:
    --------
    Configured PurgedKFold object
    """
    # Calculate embargo based on sessions if provided
    if session_col is not None and session_col in df.columns:
        unique_sessions = df[session_col].nunique()
        pct_embargo = embargo_sessions / unique_sessions
    else:
        pct_embargo = 0.01  # Default

    return PurgedKFold(
        n_splits=n_splits,
        t1=t1,
        pct_embargo=pct_embargo
    )


def create_futures_t1(df: pd.DataFrame,
                      holding_bars: int = None,
                      holding_atr: float = None,
                      atr_window: int = 14) -> pd.Series:
    """
    Create t1 for futures with ATR-based horizons

    Parameters:
    -----------
    df : OHLCV DataFrame
    holding_bars : Fixed number of bars (if ATR not used)
    holding_atr : ATR multiples for horizon (dynamic)
    atr_window : ATR calculation window

    Returns:
    --------
    t1 mapping
    """
    if holding_atr is not None:
        # ATR-based horizon
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(atr_window).mean()

        # Expected move per bar
        avg_bar_move = (df['high'] - df['low']).rolling(atr_window).mean()

        # Bars needed to move holding_atr * ATR
        horizon = (holding_atr * atr / avg_bar_move).fillna(5).astype(int)
        horizon = horizon.clip(1, 50)  # Reasonable bounds
    else:
        horizon = pd.Series(holding_bars or 5, index=df.index)

    t1 = pd.Series(index=df.index, dtype='datetime64[ns]')

    for i in range(len(df)):
        h = min(horizon.iloc[i], len(df) - i - 1)
        if h > 0:
            t1.iloc[i] = df.index[i + h]

    return t1.dropna()


def walk_forward_futures(df: pd.DataFrame,
                         model,
                         X: pd.DataFrame,
                         y: pd.Series,
                         t1: pd.Series,
                         train_size: int = 252,
                         test_size: int = 21,
                         step_size: int = 21) -> pd.DataFrame:
    """
    Walk-forward validation for futures

    More realistic than k-fold: always train on past, test on future

    Parameters:
    -----------
    df : OHLCV DataFrame
    model : ML model
    X : Features
    y : Labels
    t1 : Observation to label end mapping
    train_size : Training window in bars
    test_size : Test window in bars
    step_size : Step forward between windows

    Returns:
    --------
    DataFrame with walk-forward results
    """
    results = []

    for start in range(0, len(X) - train_size - test_size, step_size):
        train_end = start + train_size
        test_end = train_end + test_size

        # Training data
        train_idx = range(start, train_end)
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        # Apply purging within training window
        train_t1 = t1.iloc[train_idx]
        test_start_time = X.index[train_end]

        # Remove samples whose labels extend into test period
        purge_mask = train_t1 < test_start_time
        X_train = X_train[purge_mask.values]
        y_train = y_train[purge_mask.values]

        # Test data
        test_idx = range(train_end, test_end)
        X_test = X.iloc[test_idx]
        y_test = y.iloc[test_idx]

        # Fit and predict
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, y_pred)

        results.append({
            'train_start': X.index[start],
            'train_end': X.index[train_end - 1],
            'test_start': X.index[train_end],
            'test_end': X.index[test_end - 1],
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'accuracy': acc
        })

    return pd.DataFrame(results)
```

---

## Recommended Parameters

### By Prediction Horizon

| Horizon | Embargo | Min Train Size | Notes |
|---------|---------|----------------|-------|
| 1 day | 1% | 252 bars | Minimal overlap |
| 5 days | 2% | 504 bars | More embargo needed |
| 20 days | 5% | 756 bars | Significant overlap risk |
| 60 days | 10% | 1008 bars | Long horizon = more purging |

### By Asset Type

| Asset | Embargo | n_splits | Notes |
|-------|---------|----------|-------|
| Equity indices | 2% | 5 | Standard |
| Interest rates | 3% | 5 | More autocorrelation |
| Commodities | 2% | 5 | Session gaps help |
| FX | 1% | 5 | 24h trading |

---

## Advantages

1. **No leakage**: Eliminates future information in training
2. **Realistic estimates**: Performance closer to live trading
3. **Proper confidence**: More accurate uncertainty bounds
4. **Flexible**: Works with any sklearn model

## Limitations

1. **Data loss**: Purging removes training samples
2. **Complexity**: More code than standard CV
3. **Requires t1**: Need to know label end times
4. **Slower**: Combinatorial version is expensive

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Using shuffle=True | Destroys time structure | Always shuffle=False |
| Ignoring embargo | Post-test leakage | Add embargo gap |
| Wrong t1 | Incorrect purging | Carefully define label horizons |
| Too few folds | Unstable estimates | Use 5+ folds |
| Ignoring session gaps | Gaps provide natural purging | Account for sessions |

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 7

2. Lopez de Prado, M. - "Cross-Validation in Finance" (SSRN)

3. mlfinlab library - Implementation

4. Bailey, D.H. & Lopez de Prado, M. - "The Deflated Sharpe Ratio"
