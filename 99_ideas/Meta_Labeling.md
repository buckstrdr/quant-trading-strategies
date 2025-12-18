# Meta-Labeling

## Overview

**Source:** Marcos Lopez de Prado - "Advances in Financial Machine Learning" (2018)
**Original Application:** Bet sizing and signal filtering for ML trading
**Adaptation:** Position sizing and trade filtering for futures strategies

Meta-Labeling is a **two-model approach**: the primary model predicts direction, and a secondary "meta" model predicts whether to take the trade and how much to bet. This separates the "what" (direction) from the "how much" (sizing).

---

## Core Concept

### The Problem

A single ML model must simultaneously learn:
1. **Direction**: Will price go up or down?
2. **Confidence**: How sure should we be?
3. **Sizing**: How much to bet?

This is too much for one model. Result: mediocre at everything.

### Meta-Labeling Solution

```
Two-Stage Approach:

Stage 1 (Primary Model):
- Input: Features
- Output: Direction (long/short/flat)
- Goal: Get direction right

Stage 2 (Meta Model):
- Input: Features + Primary Model's prediction
- Output: Take trade? (1/0) and Size (0 to 1)
- Goal: Filter bad signals, size good ones
```

### Key Insight

The meta-model learns:
- **When** the primary model is reliable
- **When** to sit out despite a signal
- **How much** to bet based on confidence

---

## Mathematical Framework

### Label Definition

```
Primary Model: y_pred ∈ {-1, 0, +1}  (direction)

Meta-Label:
- If y_pred != 0 and y_actual has same sign → meta_label = 1
- If y_pred != 0 and y_actual has different sign → meta_label = 0
- If y_pred == 0 → No meta-label (excluded)

Meta-Model predicts: P(correct | features, y_pred)
```

### Position Sizing

```
Final Position = y_pred × meta_probability × max_position

Where:
- y_pred: Primary model direction (-1, 0, +1)
- meta_probability: Meta-model confidence [0, 1]
- max_position: Maximum position size
```

---

## Implementation

### Basic Meta-Labeling

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

def create_meta_labels(primary_predictions: pd.Series,
                       actual_returns: pd.Series,
                       threshold: float = 0) -> pd.Series:
    """
    Create meta-labels from primary model predictions

    Parameters:
    -----------
    primary_predictions : Primary model signals (-1, 0, +1)
    actual_returns : Actual forward returns
    threshold : Minimum return to consider "correct"

    Returns:
    --------
    Meta-labels (1 = primary was correct, 0 = primary was wrong)
    """
    # Only consider cases where primary made a prediction
    mask = primary_predictions != 0

    # Determine if primary was correct
    # Primary predicts +1, actual return > threshold → correct
    # Primary predicts -1, actual return < -threshold → correct
    correct = (
        (primary_predictions > 0) & (actual_returns > threshold) |
        (primary_predictions < 0) & (actual_returns < -threshold)
    )

    meta_labels = pd.Series(np.nan, index=primary_predictions.index)
    meta_labels[mask] = correct[mask].astype(int)

    return meta_labels


def create_meta_features(features: pd.DataFrame,
                         primary_predictions: pd.Series,
                         primary_probabilities: pd.Series = None) -> pd.DataFrame:
    """
    Create feature set for meta-model

    Includes original features plus primary model information

    Parameters:
    -----------
    features : Original feature DataFrame
    primary_predictions : Primary model signals
    primary_probabilities : Primary model confidence (optional)

    Returns:
    --------
    Extended feature DataFrame for meta-model
    """
    meta_features = features.copy()

    # Add primary model prediction
    meta_features['primary_pred'] = primary_predictions

    # Add primary model confidence if available
    if primary_probabilities is not None:
        meta_features['primary_prob'] = primary_probabilities

    # Add interaction features
    for col in features.columns[:5]:  # Top 5 features
        meta_features[f'{col}_x_pred'] = features[col] * primary_predictions

    return meta_features
```

### Complete Meta-Labeling System

```python
class MetaLabelingSystem:
    """
    Complete Meta-Labeling trading system

    Combines primary model (direction) with meta-model (sizing)
    """

    def __init__(self,
                 primary_model,
                 meta_model=None,
                 max_position: float = 1.0,
                 min_meta_prob: float = 0.5):
        """
        Parameters:
        -----------
        primary_model : Fitted model that predicts direction
        meta_model : Model to predict when primary is correct (optional)
        max_position : Maximum position size
        min_meta_prob : Minimum meta probability to take trade
        """
        self.primary_model = primary_model
        self.meta_model = meta_model or RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=50,
            class_weight='balanced_subsample',
            random_state=42
        )
        self.max_position = max_position
        self.min_meta_prob = min_meta_prob
        self.is_fitted = False

    def fit(self,
            X: pd.DataFrame,
            y_direction: pd.Series,
            y_returns: pd.Series) -> 'MetaLabelingSystem':
        """
        Fit the meta-model

        Parameters:
        -----------
        X : Feature DataFrame
        y_direction : True direction labels (for primary model evaluation)
        y_returns : Actual returns (for meta-label creation)

        Returns:
        --------
        Self
        """
        # Get primary model predictions
        primary_pred = pd.Series(
            self.primary_model.predict(X),
            index=X.index
        )

        # Get primary probabilities if available
        if hasattr(self.primary_model, 'predict_proba'):
            primary_prob = pd.Series(
                self.primary_model.predict_proba(X).max(axis=1),
                index=X.index
            )
        else:
            primary_prob = None

        # Create meta-labels
        meta_labels = create_meta_labels(primary_pred, y_returns)

        # Create meta-features
        meta_features = create_meta_features(X, primary_pred, primary_prob)

        # Filter to only where primary made a prediction
        mask = primary_pred != 0
        X_meta = meta_features[mask]
        y_meta = meta_labels[mask].dropna()

        # Align indices
        common_idx = X_meta.index.intersection(y_meta.index)
        X_meta = X_meta.loc[common_idx]
        y_meta = y_meta.loc[common_idx]

        # Fit meta-model
        self.meta_model.fit(X_meta, y_meta)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Generate final trading signals with position sizes

        Returns:
        --------
        DataFrame with:
            - direction: Primary model direction
            - meta_prob: Meta-model probability
            - position: Final position size
        """
        # Primary prediction
        primary_pred = pd.Series(
            self.primary_model.predict(X),
            index=X.index
        )

        # Primary probability
        if hasattr(self.primary_model, 'predict_proba'):
            primary_prob = pd.Series(
                self.primary_model.predict_proba(X).max(axis=1),
                index=X.index
            )
        else:
            primary_prob = pd.Series(1.0, index=X.index)

        # Create meta-features
        meta_features = create_meta_features(X, primary_pred, primary_prob)

        # Meta prediction (probability of primary being correct)
        meta_prob = pd.Series(
            self.meta_model.predict_proba(meta_features)[:, 1],
            index=X.index
        )

        # Calculate final position
        position = primary_pred * meta_prob * self.max_position

        # Apply minimum threshold
        position = position.where(meta_prob >= self.min_meta_prob, 0)

        return pd.DataFrame({
            'direction': primary_pred,
            'primary_prob': primary_prob,
            'meta_prob': meta_prob,
            'position': position
        })

    def backtest(self,
                 X: pd.DataFrame,
                 returns: pd.Series) -> pd.DataFrame:
        """
        Backtest the meta-labeling system
        """
        signals = self.predict(X)

        # Strategy returns
        signals['returns'] = returns
        signals['strategy_returns'] = signals['position'].shift(1) * returns

        # Cumulative
        signals['cumulative'] = (1 + signals['strategy_returns'].fillna(0)).cumprod()

        # Compare with primary-only
        signals['primary_returns'] = signals['direction'].shift(1) * returns
        signals['primary_cumulative'] = (1 + signals['primary_returns'].fillna(0)).cumprod()

        # Metrics
        meta_sharpe = (signals['strategy_returns'].mean() /
                       signals['strategy_returns'].std() * np.sqrt(252))
        primary_sharpe = (signals['primary_returns'].mean() /
                          signals['primary_returns'].std() * np.sqrt(252))

        print(f"=== Meta-Labeling Results ===")
        print(f"Meta-Strategy Sharpe: {meta_sharpe:.2f}")
        print(f"Primary-Only Sharpe: {primary_sharpe:.2f}")
        print(f"Improvement: {(meta_sharpe - primary_sharpe):.2f}")

        return signals
```

---

## Advanced Techniques

### Probability Calibration

```python
from sklearn.calibration import CalibratedClassifierCV

def calibrate_meta_model(meta_model,
                         X: pd.DataFrame,
                         y: pd.Series,
                         method: str = 'isotonic') -> object:
    """
    Calibrate meta-model probabilities

    Raw classifier probabilities are often not well-calibrated.
    Calibration ensures P(correct) = 0.7 means 70% accuracy.

    Parameters:
    -----------
    meta_model : Fitted meta-model
    X : Validation features
    y : Validation labels
    method : 'isotonic' or 'sigmoid'

    Returns:
    --------
    Calibrated model
    """
    calibrated = CalibratedClassifierCV(
        meta_model,
        method=method,
        cv='prefit'
    )
    calibrated.fit(X, y)
    return calibrated
```

### Kelly Criterion Integration

```python
def kelly_position_size(meta_prob: float,
                        avg_win: float,
                        avg_loss: float,
                        max_kelly_fraction: float = 0.5) -> float:
    """
    Position size using Kelly Criterion with meta-probability

    Kelly Fraction = p - (1-p)/b
    Where p = probability of winning, b = win/loss ratio

    Parameters:
    -----------
    meta_prob : Meta-model probability of success
    avg_win : Average winning return
    avg_loss : Average losing return (positive number)
    max_kelly_fraction : Cap on Kelly bet (full Kelly is aggressive)

    Returns:
    --------
    Optimal position size
    """
    if avg_loss == 0:
        return 0

    b = avg_win / avg_loss  # Win/loss ratio
    p = meta_prob

    kelly = p - (1 - p) / b

    # Clip to reasonable range
    kelly = max(0, min(kelly, max_kelly_fraction))

    return kelly


def meta_kelly_sizing(signals: pd.DataFrame,
                      returns: pd.Series,
                      lookback: int = 252) -> pd.Series:
    """
    Dynamic position sizing using rolling Kelly with meta-probability
    """
    positions = pd.Series(index=signals.index, dtype=float)

    for i in range(lookback, len(signals)):
        window_returns = returns.iloc[i-lookback:i]
        window_directions = signals['direction'].iloc[i-lookback:i]

        # Calculate avg win/loss
        trade_returns = window_returns * window_directions.shift(1)
        wins = trade_returns[trade_returns > 0]
        losses = trade_returns[trade_returns < 0]

        avg_win = wins.mean() if len(wins) > 0 else 0.01
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.01

        meta_prob = signals['meta_prob'].iloc[i]
        direction = signals['direction'].iloc[i]

        kelly_size = kelly_position_size(meta_prob, avg_win, avg_loss)
        positions.iloc[i] = direction * kelly_size

    return positions
```

---

## Adapting for Futures

### Futures-Specific Considerations

```python
def futures_meta_labeling(df: pd.DataFrame,
                          primary_signals: pd.Series,
                          atr_window: int = 14,
                          risk_per_trade: float = 0.02) -> pd.DataFrame:
    """
    Meta-labeling adapted for futures with ATR-based sizing

    Parameters:
    -----------
    df : OHLCV DataFrame
    primary_signals : Primary model signals (-1, 0, +1)
    atr_window : ATR calculation window
    risk_per_trade : Risk per trade as fraction of equity

    Returns:
    --------
    DataFrame with position sizes in contracts
    """
    result = df.copy()

    # Calculate ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result['atr'] = tr.rolling(atr_window).mean()

    # Assume we have meta-probabilities
    # In practice, these come from a fitted meta-model
    result['primary_signal'] = primary_signals

    # Position sizing: Higher meta-prob → more contracts
    # But ATR scales the size (higher vol → fewer contracts)
    result['dollar_risk'] = result['atr'] * 2  # 2 ATR stop

    # Contracts = (Risk $) / (Dollar Risk per Contract)
    # Scale by meta-probability
    # result['contracts'] = meta_prob * (account_size * risk_per_trade) / result['dollar_risk']

    return result


def multi_timeframe_meta(df_1h: pd.DataFrame,
                         df_4h: pd.DataFrame,
                         df_daily: pd.DataFrame,
                         primary_model) -> pd.DataFrame:
    """
    Meta-labeling with multi-timeframe confirmation

    Higher timeframe agreement → higher position size
    """
    # Get signals from each timeframe
    sig_1h = primary_model.predict(df_1h)
    sig_4h = primary_model.predict(df_4h)
    sig_daily = primary_model.predict(df_daily)

    # Resample higher TF signals to 1H
    # (implementation depends on your data structure)

    # Agreement score (0 to 3)
    agreement = (
        (sig_1h == sig_4h).astype(int) +
        (sig_1h == sig_daily).astype(int) +
        (sig_4h == sig_daily).astype(int)
    )

    # Position scaling
    position_scale = agreement / 3  # 0 to 1

    return pd.DataFrame({
        'signal': sig_1h,
        'agreement': agreement,
        'position_scale': position_scale
    })
```

---

## Recommended Parameters

### Model Selection

| Component | Recommended Model | Why |
|-----------|-------------------|-----|
| Primary | Random Forest, XGBoost | Good at direction |
| Meta | Random Forest | Handles class imbalance well |
| Calibration | Isotonic | Better for financial data |

### Meta-Model Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| n_estimators | 100-500 | More is better |
| max_depth | 3-5 | Avoid overfitting |
| min_samples_leaf | 50-100 | Ensures statistical significance |
| class_weight | balanced_subsample | Handles imbalanced labels |

### Position Sizing

| Parameter | Conservative | Moderate | Aggressive |
|-----------|--------------|----------|------------|
| min_meta_prob | 0.6 | 0.5 | 0.4 |
| max_kelly_fraction | 0.25 | 0.5 | 1.0 |
| max_position | 0.5 | 1.0 | 2.0 |

---

## Advantages

1. **Separation of concerns**: Direction and sizing are decoupled
2. **Better sizing**: Size based on confidence, not just direction
3. **Trade filtering**: Avoid low-confidence signals
4. **Improved Sharpe**: Reduces drawdowns from bad trades
5. **Interpretable**: Can analyze when meta-model filters

## Limitations

1. **Requires labels**: Need actual returns for meta-labels
2. **Two models**: More complexity, more to maintain
3. **Data hungry**: Needs enough trades to train meta-model
4. **Overfitting risk**: Meta-model can overfit to primary errors

---

## When to Use Meta-Labeling

| Scenario | Use Meta-Labeling? |
|----------|-------------------|
| Primary model has good direction accuracy | Yes |
| Primary model has poor direction accuracy | No - fix primary first |
| Want to improve position sizing | Yes |
| Want to reduce drawdowns | Yes |
| Limited data | No - need enough for both models |
| Simple strategy | Maybe not - adds complexity |

---

## References

1. Lopez de Prado, M. (2018) - "Advances in Financial Machine Learning", Chapter 3

2. Lopez de Prado, M. - "Meta-Labeling" (SSRN paper)

3. mlfinlab library - Implementation

4. Hudson & Thames - "Meta-Labeling Guide"
