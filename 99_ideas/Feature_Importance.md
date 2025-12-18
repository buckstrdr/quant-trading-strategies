# Feature Importance

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Understanding which features drive ML trading model predictions
**Adaptation:** Feature selection and model interpretation for futures strategies

Feature Importance methods (MDA, MDI, SFI) help understand which inputs matter to your model. This enables: (1) feature selection, (2) model debugging, (3) economic intuition, and (4) detecting overfitting.

---

## Core Concept

### Why Feature Importance Matters

```
Problem:
- ML models are "black boxes"
- Don't know which features drive predictions
- Can't tell if model found real patterns or noise
- Hard to trust for live trading

Solution:
- Measure importance of each feature
- Drop unimportant features (reduce noise)
- Validate important features make economic sense
- Build confidence in model logic
```

### Three Key Methods

| Method | Name | Measures | Pros | Cons |
|--------|------|----------|------|------|
| **MDI** | Mean Decrease Impurity | Reduction in node impurity | Fast, built-in | Biased toward high-cardinality |
| **MDA** | Mean Decrease Accuracy | Drop in accuracy when shuffled | Unbiased | Slow, needs refit |
| **SFI** | Single Feature Importance | Accuracy using only one feature | Economic intuition | Ignores interactions |

---

## Implementation

### Mean Decrease Impurity (MDI)

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Tuple

def mdi_importance(model,
                   feature_names: list) -> pd.DataFrame:
    """
    Mean Decrease Impurity (MDI) feature importance

    Built into tree-based models. Measures how much
    each feature reduces impurity (Gini/entropy) across all splits.

    Parameters:
    -----------
    model : Fitted tree-based model (RF, XGBoost, etc.)
    feature_names : List of feature names

    Returns:
    --------
    DataFrame with feature importances
    """
    importances = model.feature_importances_

    return pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)


def mdi_clustered(model,
                  X: pd.DataFrame,
                  clusters: Dict[str, list]) -> pd.DataFrame:
    """
    MDI importance by feature clusters

    Groups correlated features together to avoid
    diluting importance across redundant features

    Parameters:
    -----------
    model : Fitted tree-based model
    X : Feature DataFrame
    clusters : Dict mapping cluster name to feature list

    Returns:
    --------
    DataFrame with cluster importances
    """
    importances = model.feature_importances_
    feature_importance = dict(zip(X.columns, importances))

    cluster_importance = {}
    for cluster_name, features in clusters.items():
        cluster_importance[cluster_name] = sum(
            feature_importance.get(f, 0) for f in features
        )

    return pd.DataFrame({
        'cluster': list(cluster_importance.keys()),
        'importance': list(cluster_importance.values())
    }).sort_values('importance', ascending=False)


def mdi_with_std(X: pd.DataFrame,
                 y: pd.Series,
                 n_estimators: int = 100,
                 n_runs: int = 10) -> pd.DataFrame:
    """
    MDI with uncertainty estimates

    Runs model multiple times with different random states
    to get standard deviation of importance

    Parameters:
    -----------
    X : Features
    y : Labels
    n_estimators : Trees per forest
    n_runs : Number of independent runs

    Returns:
    --------
    DataFrame with mean and std importance
    """
    all_importances = []

    for run in range(n_runs):
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            random_state=run
        )
        model.fit(X, y)
        all_importances.append(model.feature_importances_)

    all_importances = np.array(all_importances)

    return pd.DataFrame({
        'feature': X.columns,
        'importance_mean': all_importances.mean(axis=0),
        'importance_std': all_importances.std(axis=0)
    }).sort_values('importance_mean', ascending=False)
```

### Mean Decrease Accuracy (MDA)

```python
def mda_importance(model,
                   X: pd.DataFrame,
                   y: pd.Series,
                   cv=None,
                   sample_weight: pd.Series = None,
                   n_repeats: int = 10) -> pd.DataFrame:
    """
    Mean Decrease Accuracy (MDA) feature importance

    Also called "permutation importance".
    Measures accuracy drop when feature values are shuffled.

    Parameters:
    -----------
    model : Fitted model
    X : Features
    y : Labels
    cv : Cross-validation splitter (for proper purged CV)
    sample_weight : Optional sample weights
    n_repeats : Number of permutation repeats

    Returns:
    --------
    DataFrame with feature importances
    """
    from sklearn.metrics import accuracy_score

    # Baseline accuracy
    y_pred = model.predict(X)
    baseline_acc = accuracy_score(y, y_pred,
                                  sample_weight=sample_weight)

    importances = {}

    for feature in X.columns:
        feature_importances = []

        for _ in range(n_repeats):
            # Shuffle single feature
            X_shuffled = X.copy()
            X_shuffled[feature] = np.random.permutation(
                X_shuffled[feature].values
            )

            # Calculate accuracy with shuffled feature
            y_pred_shuffled = model.predict(X_shuffled)
            shuffled_acc = accuracy_score(y, y_pred_shuffled,
                                          sample_weight=sample_weight)

            # Importance = accuracy drop
            feature_importances.append(baseline_acc - shuffled_acc)

        importances[feature] = {
            'mean': np.mean(feature_importances),
            'std': np.std(feature_importances)
        }

    result = pd.DataFrame(importances).T
    result.index.name = 'feature'
    result = result.reset_index()
    result.columns = ['feature', 'importance_mean', 'importance_std']

    return result.sort_values('importance_mean', ascending=False)


def mda_purged(model,
               X: pd.DataFrame,
               y: pd.Series,
               t1: pd.Series,
               n_splits: int = 5,
               pct_embargo: float = 0.01,
               n_repeats: int = 10) -> pd.DataFrame:
    """
    MDA with purged cross-validation

    Proper financial CV to avoid leakage in importance estimates

    Parameters:
    -----------
    model : Unfitted model (will be refit)
    X : Features
    y : Labels
    t1 : Observation to label end mapping
    n_splits : CV folds
    pct_embargo : Embargo percentage
    n_repeats : Permutation repeats

    Returns:
    --------
    DataFrame with purged importance estimates
    """
    from sklearn.model_selection import BaseCrossValidator

    # Use PurgedKFold from Purged_Cross_Validation
    # (simplified version here)
    class SimplePurgedKFold(BaseCrossValidator):
        def __init__(self, n_splits, t1, pct_embargo):
            self.n_splits = n_splits
            self.t1 = t1
            self.pct_embargo = pct_embargo

        def split(self, X, y=None, groups=None):
            indices = np.arange(len(X))
            fold_size = len(X) // self.n_splits
            embargo = int(len(X) * self.pct_embargo)

            for i in range(self.n_splits):
                test_start = i * fold_size
                test_end = min((i + 1) * fold_size, len(X))
                test_idx = indices[test_start:test_end]

                train_idx = np.concatenate([
                    indices[:max(0, test_start - embargo)],
                    indices[test_end + embargo:]
                ])

                yield train_idx.astype(int), test_idx.astype(int)

        def get_n_splits(self, X=None, y=None, groups=None):
            return self.n_splits

    cv = SimplePurgedKFold(n_splits, t1, pct_embargo)

    # Calculate MDA per fold
    fold_importances = []

    for train_idx, test_idx in cv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Fit model
        model_clone = clone(model)
        model_clone.fit(X_train, y_train)

        # Baseline
        baseline_acc = accuracy_score(y_test, model_clone.predict(X_test))

        # Per-feature importance
        feature_imp = {}
        for feature in X.columns:
            imp_scores = []
            for _ in range(n_repeats):
                X_test_shuffled = X_test.copy()
                X_test_shuffled[feature] = np.random.permutation(
                    X_test_shuffled[feature].values
                )
                shuffled_acc = accuracy_score(
                    y_test, model_clone.predict(X_test_shuffled)
                )
                imp_scores.append(baseline_acc - shuffled_acc)
            feature_imp[feature] = np.mean(imp_scores)

        fold_importances.append(feature_imp)

    # Aggregate across folds
    all_features = X.columns
    result = pd.DataFrame({
        'feature': all_features,
        'importance_mean': [
            np.mean([fold[f] for fold in fold_importances])
            for f in all_features
        ],
        'importance_std': [
            np.std([fold[f] for fold in fold_importances])
            for f in all_features
        ]
    })

    return result.sort_values('importance_mean', ascending=False)


from sklearn.base import clone
from sklearn.metrics import accuracy_score
```

### Single Feature Importance (SFI)

```python
def sfi_importance(model_class,
                   X: pd.DataFrame,
                   y: pd.Series,
                   cv=None,
                   **model_params) -> pd.DataFrame:
    """
    Single Feature Importance (SFI)

    Trains model using ONLY one feature at a time.
    Shows standalone predictive power of each feature.

    Parameters:
    -----------
    model_class : Model class (not instance)
    X : Features
    y : Labels
    cv : Cross-validator
    **model_params : Parameters for model

    Returns:
    --------
    DataFrame with single feature accuracies
    """
    from sklearn.model_selection import cross_val_score

    if cv is None:
        cv = 5

    results = []

    for feature in X.columns:
        X_single = X[[feature]]

        model = model_class(**model_params)
        scores = cross_val_score(model, X_single, y, cv=cv,
                                scoring='accuracy')

        results.append({
            'feature': feature,
            'accuracy_mean': scores.mean(),
            'accuracy_std': scores.std()
        })

    return pd.DataFrame(results).sort_values(
        'accuracy_mean', ascending=False
    )


def sfi_with_baseline(model_class,
                      X: pd.DataFrame,
                      y: pd.Series,
                      cv=None,
                      **model_params) -> pd.DataFrame:
    """
    SFI compared to random baseline

    Compares each feature to shuffled version
    to ensure importance is above chance

    Parameters:
    -----------
    model_class : Model class
    X : Features
    y : Labels
    cv : Cross-validator
    **model_params : Model parameters

    Returns:
    --------
    DataFrame with accuracy above random baseline
    """
    from sklearn.model_selection import cross_val_score

    if cv is None:
        cv = 5

    results = []

    for feature in X.columns:
        X_single = X[[feature]]

        # Real feature
        model = model_class(**model_params)
        real_scores = cross_val_score(model, X_single, y, cv=cv)

        # Shuffled baseline
        X_shuffled = X_single.copy()
        X_shuffled[feature] = np.random.permutation(X_shuffled[feature].values)
        model = model_class(**model_params)
        random_scores = cross_val_score(model, X_shuffled, y, cv=cv)

        results.append({
            'feature': feature,
            'accuracy': real_scores.mean(),
            'random_baseline': random_scores.mean(),
            'lift': real_scores.mean() - random_scores.mean(),
            'significant': real_scores.mean() > random_scores.mean() + random_scores.std()
        })

    return pd.DataFrame(results).sort_values('lift', ascending=False)
```

---

## Complete Feature Importance System

```python
class FeatureImportanceAnalyzer:
    """
    Comprehensive feature importance analysis

    Combines MDI, MDA, and SFI for robust insights
    """

    def __init__(self,
                 model_class=RandomForestClassifier,
                 n_estimators: int = 100,
                 max_depth: int = 5,
                 n_repeats: int = 10):
        """
        Parameters:
        -----------
        model_class : Model class for analysis
        n_estimators : Trees for RF
        max_depth : Tree depth limit
        n_repeats : Repeats for uncertainty
        """
        self.model_class = model_class
        self.model_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'random_state': 42
        }
        self.n_repeats = n_repeats
        self.results = {}

    def analyze(self,
                X: pd.DataFrame,
                y: pd.Series,
                t1: pd.Series = None) -> dict:
        """
        Run all importance methods

        Parameters:
        -----------
        X : Features
        y : Labels
        t1 : Optional t1 for purged CV

        Returns:
        --------
        Dict with all importance results
        """
        # Fit base model
        model = self.model_class(**self.model_params)
        model.fit(X, y)

        # MDI
        self.results['mdi'] = mdi_importance(model, X.columns.tolist())

        # MDA
        self.results['mda'] = mda_importance(
            model, X, y, n_repeats=self.n_repeats
        )

        # SFI
        self.results['sfi'] = sfi_importance(
            self.model_class, X, y, **self.model_params
        )

        # Combined ranking
        self.results['combined'] = self._combine_rankings()

        return self.results

    def _combine_rankings(self) -> pd.DataFrame:
        """
        Combine all methods into single ranking
        """
        mdi = self.results['mdi'].set_index('feature')['importance']
        mda = self.results['mda'].set_index('feature')['importance_mean']
        sfi = self.results['sfi'].set_index('feature')['accuracy_mean']

        # Normalize each to [0, 1]
        mdi_norm = (mdi - mdi.min()) / (mdi.max() - mdi.min())
        mda_norm = (mda - mda.min()) / (mda.max() - mda.min())
        sfi_norm = (sfi - sfi.min()) / (sfi.max() - sfi.min())

        combined = pd.DataFrame({
            'mdi_rank': mdi_norm.rank(ascending=False),
            'mda_rank': mda_norm.rank(ascending=False),
            'sfi_rank': sfi_norm.rank(ascending=False)
        })

        combined['avg_rank'] = combined.mean(axis=1)
        combined['mdi_score'] = mdi_norm
        combined['mda_score'] = mda_norm
        combined['sfi_score'] = sfi_norm

        return combined.sort_values('avg_rank')

    def select_features(self,
                        X: pd.DataFrame,
                        method: str = 'combined',
                        top_n: int = None,
                        threshold: float = None) -> list:
        """
        Select top features based on importance

        Parameters:
        -----------
        X : Original features
        method : 'mdi', 'mda', 'sfi', or 'combined'
        top_n : Select top N features
        threshold : Select features above threshold

        Returns:
        --------
        List of selected feature names
        """
        if method == 'combined':
            ranking = self.results['combined']['avg_rank']
        else:
            df = self.results[method]
            if 'importance' in df.columns:
                ranking = df.set_index('feature')['importance']
            elif 'importance_mean' in df.columns:
                ranking = df.set_index('feature')['importance_mean']
            else:
                ranking = df.set_index('feature')['accuracy_mean']

        if top_n is not None:
            if method == 'combined':
                selected = ranking.nsmallest(top_n).index.tolist()
            else:
                selected = ranking.nlargest(top_n).index.tolist()
        elif threshold is not None:
            selected = ranking[ranking > threshold].index.tolist()
        else:
            raise ValueError("Provide either top_n or threshold")

        return selected

    def plot_importance(self,
                        method: str = 'combined',
                        top_n: int = 20):
        """
        Visualize feature importance
        """
        import matplotlib.pyplot as plt

        if method == 'combined':
            data = self.results['combined'].head(top_n)
            features = data.index
            values = 1 / data['avg_rank']  # Invert for visualization
        else:
            data = self.results[method].head(top_n)
            features = data['feature']
            if 'importance' in data.columns:
                values = data['importance']
            elif 'importance_mean' in data.columns:
                values = data['importance_mean']
            else:
                values = data['accuracy_mean']

        plt.figure(figsize=(10, 8))
        plt.barh(range(len(features)), values)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance')
        plt.title(f'Feature Importance ({method.upper()})')
        plt.tight_layout()
        plt.show()
```

---

## Adapting for Futures

### Futures-Specific Feature Importance

```python
def futures_feature_importance(df: pd.DataFrame,
                               features: pd.DataFrame,
                               y: pd.Series,
                               t1: pd.Series,
                               model_class=RandomForestClassifier) -> dict:
    """
    Feature importance analysis for futures trading

    Additional considerations:
    - Session effects
    - Time-of-day features
    - Volatility-adjusted importance

    Parameters:
    -----------
    df : OHLCV DataFrame
    features : Feature DataFrame
    y : Labels
    t1 : Observation to label end mapping
    model_class : Model for analysis

    Returns:
    --------
    Dict with importance results
    """
    # Standard importance analysis
    analyzer = FeatureImportanceAnalyzer(model_class=model_class)
    results = analyzer.analyze(features, y, t1)

    # Group features by category
    categories = {
        'price': [f for f in features.columns if 'price' in f.lower() or
                  'close' in f.lower() or 'return' in f.lower()],
        'volume': [f for f in features.columns if 'volume' in f.lower() or
                   'vol' in f.lower()],
        'volatility': [f for f in features.columns if 'atr' in f.lower() or
                       'volatility' in f.lower() or 'std' in f.lower()],
        'time': [f for f in features.columns if 'hour' in f.lower() or
                 'day' in f.lower() or 'session' in f.lower()],
        'technical': [f for f in features.columns if 'rsi' in f.lower() or
                      'ma' in f.lower() or 'ema' in f.lower()]
    }

    # Category importance
    category_importance = {}
    for cat_name, cat_features in categories.items():
        if cat_features:
            cat_imp = results['mda'].set_index('feature').loc[
                cat_features, 'importance_mean'
            ].sum()
            category_importance[cat_name] = cat_imp

    results['category_importance'] = pd.DataFrame({
        'category': list(category_importance.keys()),
        'importance': list(category_importance.values())
    }).sort_values('importance', ascending=False)

    return results


def regime_conditional_importance(model_class,
                                  X: pd.DataFrame,
                                  y: pd.Series,
                                  regime_col: str = 'regime') -> pd.DataFrame:
    """
    Feature importance by market regime

    Different features matter in different regimes

    Parameters:
    -----------
    model_class : Model class
    X : Features including regime column
    y : Labels
    regime_col : Column identifying regime

    Returns:
    --------
    DataFrame with regime-specific importance
    """
    results = []
    feature_cols = [c for c in X.columns if c != regime_col]

    for regime in X[regime_col].unique():
        mask = X[regime_col] == regime
        X_regime = X.loc[mask, feature_cols]
        y_regime = y[mask]

        if len(y_regime) < 100:
            continue

        # Fit model and get importance
        model = model_class(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X_regime, y_regime)

        for feature, imp in zip(feature_cols, model.feature_importances_):
            results.append({
                'regime': regime,
                'feature': feature,
                'importance': imp
            })

    return pd.DataFrame(results).pivot(
        index='feature',
        columns='regime',
        values='importance'
    )


def time_varying_importance(model_class,
                            X: pd.DataFrame,
                            y: pd.Series,
                            window: int = 252,
                            step: int = 21) -> pd.DataFrame:
    """
    Rolling window feature importance

    Shows how feature importance changes over time
    Useful for detecting regime changes

    Parameters:
    -----------
    model_class : Model class
    X : Features
    y : Labels
    window : Rolling window size
    step : Step between windows

    Returns:
    --------
    DataFrame with time-varying importance
    """
    results = []

    for start in range(0, len(X) - window, step):
        end = start + window

        X_window = X.iloc[start:end]
        y_window = y.iloc[start:end]

        # Fit and get importance
        model = model_class(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X_window, y_window)

        window_result = {
            'date': X.index[end - 1]
        }
        for feature, imp in zip(X.columns, model.feature_importances_):
            window_result[feature] = imp

        results.append(window_result)

    return pd.DataFrame(results).set_index('date')
```

---

## Recommended Parameters

### Model Settings for Importance

| Parameter | MDI | MDA | SFI |
|-----------|-----|-----|-----|
| n_estimators | 100-500 | 100 | 100 |
| max_depth | 5-10 | 5 | 5 |
| n_repeats | N/A | 10-30 | N/A |
| cv_folds | N/A | 5 | 5 |

### Feature Selection Thresholds

| Method | Keep if | Drop if |
|--------|---------|---------|
| MDI | > 0.01 | < 0.005 |
| MDA | > 0 (accuracy gain) | < 0 |
| SFI | > random baseline | < baseline |
| Combined | Top 30% | Bottom 30% |

---

## Advantages

1. **MDI**: Fast, built-in, no refitting needed
2. **MDA**: Unbiased, captures feature interactions
3. **SFI**: Economic intuition, standalone power
4. **Combined**: Robust consensus ranking

## Limitations

1. **MDI**: Biased toward high-cardinality features
2. **MDA**: Slow (requires permutations)
3. **SFI**: Ignores feature interactions
4. **All**: Depend on model choice

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Only using MDI | Biased importance | Use all three methods |
| Ignoring correlation | Importance diluted | Cluster correlated features |
| Not using purged CV | Leakage in estimates | Use PurgedKFold for MDA |
| Trusting single run | High variance | Multiple runs with std |
| Dropping all low features | May lose interactions | Validate with ablation |

---

## Feature Selection Workflow

```python
def feature_selection_pipeline(X: pd.DataFrame,
                               y: pd.Series,
                               t1: pd.Series,
                               target_features: int = 20) -> list:
    """
    Complete feature selection pipeline

    1. Run all importance methods
    2. Create consensus ranking
    3. Validate selection with CV
    """
    # Analyze importance
    analyzer = FeatureImportanceAnalyzer()
    results = analyzer.analyze(X, y, t1)

    # Select top features
    selected = analyzer.select_features(X, method='combined',
                                       top_n=target_features)

    # Validate: Compare full model vs selected features
    from sklearn.model_selection import cross_val_score

    model = RandomForestClassifier(n_estimators=100, max_depth=5)

    full_score = cross_val_score(model, X, y, cv=5).mean()
    selected_score = cross_val_score(model, X[selected], y, cv=5).mean()

    print(f"Full features ({len(X.columns)}): {full_score:.4f}")
    print(f"Selected features ({len(selected)}): {selected_score:.4f}")
    print(f"Features removed: {len(X.columns) - len(selected)}")

    return selected
```

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 8

2. Breiman, L. (2001) - "Random Forests" (original MDI)

3. Fisher, A., Rudin, C. & Dominici, F. (2019) - "All Models are Wrong, but Many are Useful"

4. mlfinlab library - Implementation
