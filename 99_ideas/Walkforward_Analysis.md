# Walkforward Analysis

Proper ML backtesting methodology from PyBroker - avoiding overfitting, lookahead bias, and data leakage in trading system development.

---

## Core Concept

Traditional backtesting trains on historical data, then tests on the same data - guaranteed overfitting. **Walkforward analysis** simulates real trading by:
1. Training on past data only
2. Testing on unseen future data
3. Rolling the window forward
4. Repeating until all data is used

This is how your strategy will actually perform: trained on past, applied to unknown future.

---

## The Problem with Standard Backtesting

```
WRONG (Standard Backtest):
┌─────────────────────────────────────────┐
│         All Historical Data             │
│   Train Model ───> Test Model           │
│   (Same data used for both!)            │
└─────────────────────────────────────────┘
Result: Looks great, fails live

RIGHT (Walkforward):
┌─────────────┬─────────┬─────────────┬─────────┬───
│   Train 1   │ Test 1  │   Train 2   │ Test 2  │ ...
└─────────────┴─────────┴─────────────┴─────────┴───
              │         │             │
              v         │             v
          Evaluate      │         Evaluate
          (unseen)      └──> Roll window forward
```

---

## Basic Walkforward Implementation

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from typing import List, Tuple, Optional, Generator

class WalkforwardSplit:
    """
    Walkforward cross-validation splitter for time series.
    """

    def __init__(
        self,
        n_splits: int = 5,
        train_period: int = 252,  # 1 year of daily bars
        test_period: int = 63,    # 1 quarter
        gap: int = 0              # Gap between train and test (prevents lookahead)
    ):
        self.n_splits = n_splits
        self.train_period = train_period
        self.test_period = test_period
        self.gap = gap

    def split(self, X: np.ndarray) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate train/test indices for walkforward analysis.

        Yields:
            (train_indices, test_indices) for each fold
        """
        n_samples = len(X)
        min_required = self.train_period + self.gap + self.test_period

        if n_samples < min_required:
            raise ValueError(f"Need at least {min_required} samples")

        # Calculate step size to cover all data with n_splits
        total_test_needed = self.test_period * self.n_splits
        available_for_test = n_samples - self.train_period - self.gap
        step = max(self.test_period, available_for_test // self.n_splits)

        for i in range(self.n_splits):
            train_start = i * step
            train_end = train_start + self.train_period
            test_start = train_end + self.gap
            test_end = min(test_start + self.test_period, n_samples)

            if test_end > n_samples:
                break

            train_indices = np.arange(train_start, train_end)
            test_indices = np.arange(test_start, test_end)

            yield train_indices, test_indices

    def get_n_splits(self) -> int:
        return self.n_splits


class ExpandingWindowSplit:
    """
    Expanding window: train on all past data, test on next period.
    More data over time = potentially better models.
    """

    def __init__(
        self,
        initial_train: int = 252,
        test_period: int = 21,
        gap: int = 0
    ):
        self.initial_train = initial_train
        self.test_period = test_period
        self.gap = gap

    def split(self, X: np.ndarray) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        n_samples = len(X)

        test_start = self.initial_train + self.gap
        while test_start + self.test_period <= n_samples:
            train_indices = np.arange(0, test_start - self.gap)
            test_indices = np.arange(test_start, test_start + self.test_period)

            yield train_indices, test_indices

            test_start += self.test_period
```

---

## Purged Walkforward (No Lookahead)

```python
class PurgedWalkforward:
    """
    Walkforward with purging to eliminate lookahead bias.

    Problem: If labels depend on future prices (e.g., triple barrier),
    training data near test boundary contains information about test period.

    Solution: Purge (remove) samples from training that overlap with test labels.
    """

    def __init__(
        self,
        n_splits: int = 5,
        train_period: int = 252,
        test_period: int = 63,
        max_label_horizon: int = 10,  # How far labels look into future
        embargo_pct: float = 0.01     # Additional embargo as % of train
    ):
        self.n_splits = n_splits
        self.train_period = train_period
        self.test_period = test_period
        self.max_label_horizon = max_label_horizon
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: np.ndarray,
        timestamps: Optional[pd.DatetimeIndex] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate purged train/test splits.
        """
        n_samples = len(X)
        embargo = int(n_samples * self.embargo_pct)

        # Calculate step size
        step = (n_samples - self.train_period - self.test_period) // (self.n_splits - 1)
        step = max(step, self.test_period)

        for i in range(self.n_splits):
            # Basic boundaries
            train_start = i * step
            train_end = train_start + self.train_period
            test_start = train_end
            test_end = min(test_start + self.test_period, n_samples)

            if test_end > n_samples:
                break

            # Purging: remove train samples whose labels look into test period
            purge_start = train_end - self.max_label_horizon

            # Embargo: additional gap after test for good measure
            train_end_purged = max(train_start + 1, purge_start - embargo)

            train_indices = np.arange(train_start, train_end_purged)
            test_indices = np.arange(test_start, test_end)

            yield train_indices, test_indices


class CombinatorialPurgedCV:
    """
    Combinatorial Purged Cross-Validation (CPCV).

    From Marcos Lopez de Prado: Tests all possible train/test combinations
    while maintaining temporal order and purging.

    More robust than standard CV because it tests many more scenarios.
    """

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        purge_gap: int = 5
    ):
        """
        Args:
            n_splits: Number of groups to split data into
            n_test_splits: Number of groups to use as test in each combination
            purge_gap: Samples to remove around test boundaries
        """
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.purge_gap = purge_gap

    def split(self, X: np.ndarray) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        from itertools import combinations

        n_samples = len(X)
        indices = np.arange(n_samples)

        # Split into groups
        group_size = n_samples // self.n_splits
        groups = [
            indices[i * group_size:(i + 1) * group_size]
            for i in range(self.n_splits)
        ]
        # Handle remainder
        if n_samples % self.n_splits:
            groups[-1] = np.concatenate([
                groups[-1],
                indices[self.n_splits * group_size:]
            ])

        # Generate all combinations of test groups
        for test_group_indices in combinations(range(self.n_splits), self.n_test_splits):
            test_indices = np.concatenate([groups[i] for i in test_group_indices])
            test_indices = np.sort(test_indices)

            # Training: everything not in test, with purging
            train_indices = []
            for i, group in enumerate(groups):
                if i not in test_group_indices:
                    # Check if this group borders a test group
                    needs_purge = (i - 1 in test_group_indices or i + 1 in test_group_indices)

                    if needs_purge:
                        # Remove samples near boundary
                        if i - 1 in test_group_indices:
                            group = group[self.purge_gap:]
                        if i + 1 in test_group_indices:
                            group = group[:-self.purge_gap] if len(group) > self.purge_gap else np.array([])

                    if len(group) > 0:
                        train_indices.append(group)

            if train_indices:
                train_indices = np.concatenate(train_indices)
                train_indices = np.sort(train_indices)
                yield train_indices, test_indices
```

---

## Complete Walkforward Backtester

```python
from dataclasses import dataclass
from typing import Dict, Any, Callable
import warnings
warnings.filterwarnings('ignore')

@dataclass
class WalkforwardResult:
    """Results from one walkforward fold."""
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    predictions: pd.Series
    model_params: Dict[str, Any]


class WalkforwardBacktester:
    """
    Complete walkforward backtesting framework.
    """

    def __init__(
        self,
        model: BaseEstimator,
        splitter: WalkforwardSplit,
        feature_cols: List[str],
        target_col: str = 'target',
        retrain_every: int = 1  # Folds between retraining (1 = retrain each fold)
    ):
        self.model = model
        self.splitter = splitter
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.retrain_every = retrain_every
        self.results: List[WalkforwardResult] = []

    def run(
        self,
        data: pd.DataFrame,
        fit_params: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Run walkforward backtest.

        Args:
            data: DataFrame with features and target
            fit_params: Optional parameters for model.fit()

        Returns:
            DataFrame with predictions and actuals for all test periods
        """
        fit_params = fit_params or {}
        all_predictions = []

        X = data[self.feature_cols].values
        y = data[self.target_col].values
        timestamps = data.index

        current_model = None

        for fold, (train_idx, test_idx) in enumerate(self.splitter.split(X)):
            # Training
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]

            # Retrain if needed
            if fold % self.retrain_every == 0 or current_model is None:
                current_model = clone(self.model)
                current_model.fit(X_train, y_train, **fit_params)

            # Predict
            predictions = current_model.predict(X_test)

            # Calculate metrics
            train_pred = current_model.predict(X_train)
            train_metrics = self._calculate_metrics(y_train, train_pred)
            test_metrics = self._calculate_metrics(y_test, predictions)

            # Store result
            result = WalkforwardResult(
                fold=fold,
                train_start=timestamps[train_idx[0]],
                train_end=timestamps[train_idx[-1]],
                test_start=timestamps[test_idx[0]],
                test_end=timestamps[test_idx[-1]],
                train_metrics=train_metrics,
                test_metrics=test_metrics,
                predictions=pd.Series(predictions, index=timestamps[test_idx]),
                model_params=self._get_model_params(current_model)
            )
            self.results.append(result)
            all_predictions.append(result.predictions)

            print(f"Fold {fold}: Train {result.train_start.date()} to {result.train_end.date()}, "
                  f"Test {result.test_start.date()} to {result.test_end.date()}")
            print(f"  Train metrics: {train_metrics}")
            print(f"  Test metrics:  {test_metrics}")

        # Combine all predictions
        predictions_df = pd.concat(all_predictions)
        predictions_df.name = 'prediction'

        return pd.DataFrame({
            'prediction': predictions_df,
            'actual': data.loc[predictions_df.index, self.target_col]
        })

    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate performance metrics."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        # For classification
        if len(np.unique(y_true)) <= 10:  # Likely classification
            return {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            }
        # For regression
        else:
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            return {
                'mse': mean_squared_error(y_true, y_pred),
                'mae': mean_absolute_error(y_true, y_pred),
                'r2': r2_score(y_true, y_pred)
            }

    def _get_model_params(self, model: BaseEstimator) -> Dict[str, Any]:
        """Extract model parameters for logging."""
        params = model.get_params()
        # Keep only serializable params
        return {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, type(None)))}

    def summary(self) -> pd.DataFrame:
        """Generate summary statistics across all folds."""
        if not self.results:
            return pd.DataFrame()

        metrics_keys = list(self.results[0].test_metrics.keys())

        summary_data = {
            'fold': [r.fold for r in self.results],
            'train_start': [r.train_start for r in self.results],
            'train_end': [r.train_end for r in self.results],
            'test_start': [r.test_start for r in self.results],
            'test_end': [r.test_end for r in self.results],
        }

        for key in metrics_keys:
            summary_data[f'train_{key}'] = [r.train_metrics.get(key) for r in self.results]
            summary_data[f'test_{key}'] = [r.test_metrics.get(key) for r in self.results]

        df = pd.DataFrame(summary_data)

        # Add summary row
        summary_row = {'fold': 'MEAN'}
        for col in df.columns:
            if col not in ['fold', 'train_start', 'train_end', 'test_start', 'test_end']:
                summary_row[col] = df[col].mean()

        return pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)
```

---

## Anchored Walkforward (PyBroker Style)

```python
class AnchoredWalkforward:
    """
    Anchored walkforward: Always start training from the same point.
    Training set grows over time.

    From PyBroker: This is more realistic for strategies that should
    learn from all available history.
    """

    def __init__(
        self,
        anchor_date: pd.Timestamp,
        test_period: int = 21,  # bars
        min_train_period: int = 252,
        gap: int = 0
    ):
        self.anchor_date = anchor_date
        self.test_period = test_period
        self.min_train_period = min_train_period
        self.gap = gap

    def split(
        self,
        data: pd.DataFrame
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate anchored walkforward splits."""

        timestamps = data.index
        n_samples = len(data)

        # Find anchor index
        anchor_idx = timestamps.searchsorted(self.anchor_date)

        # First test starts after min_train_period
        test_start = anchor_idx + self.min_train_period + self.gap

        while test_start + self.test_period <= n_samples:
            train_indices = np.arange(anchor_idx, test_start - self.gap)
            test_indices = np.arange(test_start, test_start + self.test_period)

            yield train_indices, test_indices

            test_start += self.test_period


class RollingWindowBacktester:
    """
    Rolling window backtester with model persistence.

    Key features:
    - Saves models for each window
    - Tracks feature importance over time
    - Detects model degradation
    """

    def __init__(
        self,
        model_factory: Callable[[], BaseEstimator],
        train_window: int = 252,
        test_window: int = 21,
        step: int = 21,
        min_samples: int = 100
    ):
        self.model_factory = model_factory
        self.train_window = train_window
        self.test_window = test_window
        self.step = step
        self.min_samples = min_samples

        self.models: List[BaseEstimator] = []
        self.feature_importances: List[np.ndarray] = []
        self.performance_history: List[Dict] = []

    def run(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        early_stop_degradation: float = 0.3  # Stop if test perf drops this much
    ) -> pd.DataFrame:
        """Run rolling backtest with degradation monitoring."""

        X = data[feature_cols].values
        y = data[target_col].values
        timestamps = data.index

        all_predictions = []
        baseline_perf = None

        idx = 0
        while idx + self.train_window + self.test_window <= len(X):
            # Window boundaries
            train_start = idx
            train_end = idx + self.train_window
            test_start = train_end
            test_end = min(test_start + self.test_window, len(X))

            # Training data
            X_train = X[train_start:train_end]
            y_train = y[train_start:train_end]

            # Test data
            X_test = X[test_start:test_end]
            y_test = y[test_start:test_end]

            # Skip if not enough samples
            if len(X_train) < self.min_samples:
                idx += self.step
                continue

            # Train model
            model = self.model_factory()
            model.fit(X_train, y_train)
            self.models.append(model)

            # Store feature importance if available
            if hasattr(model, 'feature_importances_'):
                self.feature_importances.append(model.feature_importances_)

            # Predict
            predictions = model.predict(X_test)

            # Calculate performance
            perf = self._calculate_performance(y_test, predictions)
            perf['window_start'] = timestamps[train_start]
            perf['window_end'] = timestamps[test_end - 1]
            self.performance_history.append(perf)

            # Check for degradation
            if baseline_perf is None:
                baseline_perf = perf.get('sharpe', perf.get('accuracy', 0))
            else:
                current_perf = perf.get('sharpe', perf.get('accuracy', 0))
                if current_perf < baseline_perf * (1 - early_stop_degradation):
                    print(f"Warning: Performance degraded from {baseline_perf:.3f} to {current_perf:.3f}")

            # Store predictions
            pred_series = pd.Series(predictions, index=timestamps[test_start:test_end])
            all_predictions.append(pred_series)

            idx += self.step

        return pd.concat(all_predictions)

    def _calculate_performance(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate trading-relevant performance metrics."""

        # For signal predictions
        if len(np.unique(y_true)) <= 3:
            correct = (np.sign(y_true) == np.sign(y_pred))
            accuracy = correct.mean()

            # Directional profit
            returns = y_true * np.sign(y_pred)
            sharpe = returns.mean() / (returns.std() + 1e-8) * np.sqrt(252)

            return {'accuracy': accuracy, 'sharpe': sharpe}

        # For return predictions
        returns = y_true * np.sign(y_pred)
        sharpe = returns.mean() / (returns.std() + 1e-8) * np.sqrt(252)

        return {
            'sharpe': sharpe,
            'hit_rate': (np.sign(y_true) == np.sign(y_pred)).mean(),
            'mean_return': returns.mean(),
        }

    def feature_importance_over_time(self, feature_names: List[str]) -> pd.DataFrame:
        """Track how feature importance evolves."""
        if not self.feature_importances:
            return pd.DataFrame()

        df = pd.DataFrame(
            self.feature_importances,
            columns=feature_names
        )
        df['window'] = range(len(df))
        return df
```

---

## Hyperparameter Optimization with Walkforward

```python
from sklearn.model_selection import ParameterGrid
from concurrent.futures import ProcessPoolExecutor
import warnings

class WalkforwardOptimizer:
    """
    Hyperparameter optimization using walkforward validation.

    Key insight: Optimize on walkforward performance, not standard CV.
    This prevents overfitting to in-sample patterns.
    """

    def __init__(
        self,
        model_class: type,
        param_grid: Dict[str, List],
        splitter: WalkforwardSplit,
        metric: str = 'sharpe'
    ):
        self.model_class = model_class
        self.param_grid = param_grid
        self.splitter = splitter
        self.metric = metric
        self.results: List[Dict] = []

    def optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_jobs: int = -1
    ) -> Dict[str, Any]:
        """
        Find best hyperparameters using walkforward.

        Returns:
            Best parameters and performance
        """
        param_combinations = list(ParameterGrid(self.param_grid))
        print(f"Testing {len(param_combinations)} parameter combinations...")

        best_score = -np.inf
        best_params = None

        for params in param_combinations:
            score = self._evaluate_params(X, y, params)
            self.results.append({'params': params, 'score': score})

            if score > best_score:
                best_score = score
                best_params = params
                print(f"New best: {score:.4f} with {params}")

        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': self.results
        }

    def _evaluate_params(
        self,
        X: np.ndarray,
        y: np.ndarray,
        params: Dict
    ) -> float:
        """Evaluate one parameter combination with walkforward."""
        scores = []

        for train_idx, test_idx in self.splitter.split(X):
            try:
                model = self.model_class(**params)
                model.fit(X[train_idx], y[train_idx])

                predictions = model.predict(X[test_idx])
                score = self._calculate_metric(y[test_idx], predictions)
                scores.append(score)
            except Exception as e:
                warnings.warn(f"Failed with params {params}: {e}")
                scores.append(-np.inf)

        return np.mean(scores) if scores else -np.inf

    def _calculate_metric(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate optimization metric."""
        if self.metric == 'sharpe':
            returns = y_true * np.sign(y_pred)
            return returns.mean() / (returns.std() + 1e-8) * np.sqrt(252)
        elif self.metric == 'accuracy':
            return (np.sign(y_true) == np.sign(y_pred)).mean()
        elif self.metric == 'profit':
            return (y_true * np.sign(y_pred)).sum()
        else:
            raise ValueError(f"Unknown metric: {self.metric}")


def bayesian_walkforward_optimization(
    model_class: type,
    param_space: Dict,
    X: np.ndarray,
    y: np.ndarray,
    splitter: WalkforwardSplit,
    n_trials: int = 100
) -> Dict:
    """
    Bayesian optimization with walkforward validation.
    More efficient than grid search for large parameter spaces.
    """
    import optuna

    def objective(trial):
        # Sample parameters
        params = {}
        for name, spec in param_space.items():
            if spec['type'] == 'int':
                params[name] = trial.suggest_int(name, spec['low'], spec['high'])
            elif spec['type'] == 'float':
                params[name] = trial.suggest_float(
                    name, spec['low'], spec['high'],
                    log=spec.get('log', False)
                )
            elif spec['type'] == 'categorical':
                params[name] = trial.suggest_categorical(name, spec['choices'])

        # Evaluate with walkforward
        scores = []
        for train_idx, test_idx in splitter.split(X):
            try:
                model = model_class(**params)
                model.fit(X[train_idx], y[train_idx])
                pred = model.predict(X[test_idx])

                # Sharpe ratio
                returns = y[test_idx] * np.sign(pred)
                score = returns.mean() / (returns.std() + 1e-8) * np.sqrt(252)
                scores.append(score)
            except:
                return -np.inf

        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return {
        'best_params': study.best_params,
        'best_score': study.best_value,
        'study': study
    }
```

---

## Complete Trading Backtest Framework

```python
class TradingBacktest:
    """
    Complete trading backtest with walkforward ML.
    """

    def __init__(
        self,
        model: BaseEstimator,
        train_period: int = 252,
        test_period: int = 21,
        commission: float = 0.001,
        slippage: float = 0.0005
    ):
        self.model = model
        self.train_period = train_period
        self.test_period = test_period
        self.commission = commission
        self.slippage = slippage

    def run(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        price_col: str = 'close'
    ) -> pd.DataFrame:
        """
        Run complete trading backtest.

        Args:
            data: OHLCV + features DataFrame
            feature_cols: List of feature column names
            price_col: Column to use for trade execution

        Returns:
            DataFrame with signals, returns, and equity curve
        """
        results = data.copy()
        results['signal'] = 0.0
        results['position'] = 0.0
        results['strategy_return'] = 0.0

        X = data[feature_cols].values
        prices = data[price_col].values
        returns = np.log(prices[1:] / prices[:-1])

        # Target: next period return
        y = np.concatenate([returns, [0]])  # Pad last

        splitter = WalkforwardSplit(
            n_splits=100,
            train_period=self.train_period,
            test_period=self.test_period
        )

        for train_idx, test_idx in splitter.split(X):
            # Train
            model = clone(self.model)
            model.fit(X[train_idx], y[train_idx])

            # Predict
            predictions = model.predict(X[test_idx])

            # Generate signals
            signals = np.sign(predictions)

            # Store signals
            results.iloc[test_idx, results.columns.get_loc('signal')] = signals

        # Calculate positions (with execution delay)
        results['position'] = results['signal'].shift(1).fillna(0)

        # Calculate returns
        results['price_return'] = np.log(data[price_col] / data[price_col].shift(1))

        # Strategy returns with costs
        position_change = results['position'].diff().abs()
        costs = position_change * (self.commission + self.slippage)

        results['strategy_return'] = results['position'] * results['price_return'] - costs
        results['cumulative_return'] = results['strategy_return'].cumsum()
        results['equity'] = np.exp(results['cumulative_return'])

        return results

    def calculate_metrics(self, results: pd.DataFrame) -> Dict[str, float]:
        """Calculate performance metrics."""
        returns = results['strategy_return'].dropna()

        total_return = np.exp(returns.sum()) - 1
        sharpe = returns.mean() / returns.std() * np.sqrt(252)
        sortino = returns.mean() / returns[returns < 0].std() * np.sqrt(252)

        # Max drawdown
        equity = results['equity']
        rolling_max = equity.expanding().max()
        drawdown = equity / rolling_max - 1
        max_dd = drawdown.min()

        # Win rate
        trades = results[results['position'] != results['position'].shift(1)]
        winning_trades = (results.loc[trades.index, 'strategy_return'] > 0).sum()
        total_trades = len(trades)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        return {
            'total_return': total_return,
            'sharpe': sharpe,
            'sortino': sortino,
            'max_drawdown': max_dd,
            'win_rate': win_rate,
            'total_trades': total_trades,
            'avg_return_per_trade': returns.mean() if len(returns) > 0 else 0
        }


# Usage example
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    import yfinance as yf

    # Get data
    data = yf.download('ES=F', start='2018-01-01', end='2024-01-01')
    data.columns = [c.lower() for c in data.columns]

    # Create features
    data['returns'] = np.log(data['close'] / data['close'].shift(1))
    data['ma_5'] = data['close'].rolling(5).mean()
    data['ma_20'] = data['close'].rolling(20).mean()
    data['ma_cross'] = data['ma_5'] / data['ma_20'] - 1
    data['volatility'] = data['returns'].rolling(20).std()
    data['rsi'] = 100 - 100 / (1 + data['returns'].rolling(14).apply(
        lambda x: (x[x > 0].sum()) / (-x[x < 0].sum() + 1e-8)
    ))

    data = data.dropna()

    feature_cols = ['ma_cross', 'volatility', 'rsi']

    # Run walkforward backtest
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    backtester = TradingBacktest(model, train_period=252, test_period=21)

    results = backtester.run(data, feature_cols)
    metrics = backtester.calculate_metrics(results)

    print("\nBacktest Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
```

---

## Key Insights

1. **Never train and test on same data** - guaranteed overfitting
2. **Purging is essential** when labels look forward (triple barrier, etc.)
3. **Embargo periods** prevent subtle lookahead from autocorrelation
4. **Expanding windows** learn from all history, good for regime-stable strategies
5. **Rolling windows** adapt to changing regimes, better for non-stationary markets
6. **CPCV** (Combinatorial Purged CV) is most robust but computationally expensive
7. **Optimize on walkforward** performance, not standard CV
8. **Monitor degradation** - models decay, markets change

---

## Source Repositories

- [PyBroker](https://github.com/edtechre/pybroker) - ML-focused backtesting
- [mlfinlab](https://github.com/hudson-and-thames/mlfinlab) - Lopez de Prado implementations

---

*Implementation ready for futures strategy development with proper ML methodology*
