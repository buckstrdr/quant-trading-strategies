# HHT Model (Hilbert-Huang Transform) for Market Timing

## Overview

**Source:** China Merchants Securities (2024)
**Original Application:** A-Share index timing
**Adaptation:** Futures trend detection and timing

The HHT (Hilbert-Huang Transform) model uses signal decomposition to extract the underlying trend from noisy price data. It combines Empirical Mode Decomposition (EMD) with Hilbert Spectral Analysis to identify dominant market cycles.

---

## Core Concept

### The Problem with Traditional Methods

Traditional filters (moving averages, Fourier transforms) have limitations:
- **Moving Averages**: Lag behind price, lose information
- **Fourier Transform**: Assumes stationarity (markets aren't stationary)

### HHT Solution

HHT is **adaptive** and works on **non-stationary, non-linear** data - perfect for financial markets.

**Two-Step Process:**
1. **EMD (Empirical Mode Decomposition)**: Decompose price into Intrinsic Mode Functions (IMFs)
2. **Hilbert Transform**: Extract instantaneous frequency and amplitude from each IMF

---

## How EMD Works

EMD breaks down a signal into oscillatory components called **IMFs**:

```
Price = IMF1 + IMF2 + IMF3 + ... + IMFn + Residual

Where:
- IMF1 = Highest frequency (noise)
- IMF2, IMF3 = Medium frequency (cycles)
- IMFn = Lowest frequency
- Residual = Overall trend
```

**Visual Example:**
```
Original Price:  ~~~∿∿∿~~~∿∿∿~~~
                    ↓ EMD
IMF1 (noise):    ∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿  (high freq)
IMF2 (cycle):    ~~~  ~~~  ~~~    (medium freq)
IMF3 (trend):    ___/‾‾‾\___      (low freq)
Residual:        ___________/     (overall direction)
```

---

## Implementation

### Basic EMD

```python
from PyEMD import EMD
import numpy as np
import pandas as pd

def calculate_emd(prices: np.ndarray, n_imfs: int = None) -> dict:
    """
    Decompose price series using Empirical Mode Decomposition

    Parameters:
    -----------
    prices : array-like - Price series
    n_imfs : int - Number of IMFs to extract (None = auto)

    Returns:
    --------
    dict with 'imfs' array and 'residual'
    """
    emd = EMD()
    imfs = emd(prices)

    return {
        'imfs': imfs[:-1],      # All IMFs except residual
        'residual': imfs[-1],    # The trend/residual
        'n_imfs': len(imfs) - 1
    }
```

### Extract Trend for Trading

```python
def hht_trend_signal(df: pd.DataFrame,
                     price_col: str = 'close',
                     n_trend_imfs: int = 3) -> pd.DataFrame:
    """
    Extract trend using HHT and generate trading signals

    Parameters:
    -----------
    df : DataFrame with price data
    price_col : Column name for price
    n_trend_imfs : Number of lowest-frequency IMFs to sum for trend

    Returns:
    --------
    DataFrame with trend and signals
    """
    from PyEMD import EMD

    result = df.copy()
    prices = df[price_col].values

    # Decompose
    emd = EMD()
    imfs = emd(prices)

    # Trend = sum of lowest frequency IMFs + residual
    # Lower IMFs (higher index) = lower frequency = trend
    trend = np.sum(imfs[-n_trend_imfs:], axis=0)

    result['hht_trend'] = trend

    # Signal: price vs trend
    result['hht_signal'] = np.where(prices > trend, 1, -1)

    # Smooth signal to reduce whipsaws
    result['hht_signal_smooth'] = result['hht_signal'].rolling(3).mean()
    result['hht_signal_smooth'] = np.sign(result['hht_signal_smooth'])

    return result
```

### Enhanced HHT with Classification

The China Merchants research combines HHT with ML classification:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def hht_ml_signal(df: pd.DataFrame,
                  lookback: int = 20,
                  n_imfs_features: int = 5) -> pd.DataFrame:
    """
    HHT combined with ML classification for improved timing

    Features extracted from IMFs:
    - IMF amplitudes
    - IMF frequencies (via zero crossings)
    - IMF energy
    - Trend slope
    """
    from PyEMD import EMD
    from scipy.signal import hilbert

    result = df.copy()
    prices = df['close'].values

    # Rolling HHT features
    features_list = []

    for i in range(lookback, len(prices)):
        window = prices[i-lookback:i]

        emd = EMD()
        try:
            imfs = emd(window)
        except:
            features_list.append([np.nan] * (n_imfs_features * 3 + 2))
            continue

        features = []

        # Extract features from each IMF
        for j in range(min(n_imfs_features, len(imfs))):
            imf = imfs[j]

            # Amplitude (RMS)
            amplitude = np.sqrt(np.mean(imf ** 2))
            features.append(amplitude)

            # Frequency (zero crossings)
            zero_crossings = np.sum(np.diff(np.sign(imf)) != 0)
            features.append(zero_crossings / lookback)

            # Energy
            energy = np.sum(imf ** 2)
            features.append(energy)

        # Pad if fewer IMFs
        while len(features) < n_imfs_features * 3:
            features.append(0)

        # Trend features
        trend = imfs[-1] if len(imfs) > 0 else window
        trend_slope = (trend[-1] - trend[0]) / lookback
        trend_curvature = np.mean(np.diff(np.diff(trend)))

        features.extend([trend_slope, trend_curvature])
        features_list.append(features)

    # Pad beginning
    features_list = [[np.nan] * len(features_list[0])] * lookback + features_list

    # Create feature DataFrame
    feature_cols = []
    for j in range(n_imfs_features):
        feature_cols.extend([f'imf{j}_amp', f'imf{j}_freq', f'imf{j}_energy'])
    feature_cols.extend(['trend_slope', 'trend_curvature'])

    features_df = pd.DataFrame(features_list, index=df.index, columns=feature_cols)
    result = pd.concat([result, features_df], axis=1)

    return result


def train_hht_classifier(df: pd.DataFrame,
                         forward_period: int = 5,
                         train_ratio: float = 0.7):
    """
    Train ML classifier on HHT features

    Target: Future return direction
    """
    # Calculate forward returns
    df['forward_return'] = df['close'].pct_change(forward_period).shift(-forward_period)
    df['target'] = (df['forward_return'] > 0).astype(int)

    # Get feature columns
    feature_cols = [c for c in df.columns if c.startswith('imf') or c.startswith('trend_')]

    # Drop NaN
    df_clean = df.dropna()

    # Train/test split
    train_size = int(len(df_clean) * train_ratio)
    train = df_clean.iloc[:train_size]
    test = df_clean.iloc[train_size:]

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    y_train = train['target']
    y_test = test['target']

    # Train classifier
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)

    # Predict
    train_pred = clf.predict(X_train)
    test_pred = clf.predict(X_test)

    print(f"Train Accuracy: {(train_pred == y_train).mean():.2%}")
    print(f"Test Accuracy: {(test_pred == y_test).mean():.2%}")

    return clf, scaler
```

---

## EEMD and CEEMDAN (Improved Variants)

EMD can suffer from **mode mixing** (different frequencies in same IMF). Improved variants:

### EEMD (Ensemble EMD)

```python
from PyEMD import EEMD

def calculate_eemd(prices: np.ndarray, noise_width: float = 0.05) -> dict:
    """
    Ensemble EMD - adds noise to reduce mode mixing

    Parameters:
    -----------
    prices : Price series
    noise_width : Standard deviation of added noise
    """
    eemd = EEMD()
    eemd.noise_seed(42)

    imfs = eemd(prices)

    return {
        'imfs': imfs[:-1],
        'residual': imfs[-1],
        'n_imfs': len(imfs) - 1
    }
```

### CEEMDAN (Complete EEMD with Adaptive Noise)

```python
from PyEMD import CEEMDAN

def calculate_ceemdan(prices: np.ndarray) -> dict:
    """
    CEEMDAN - Most robust EMD variant
    """
    ceemdan = CEEMDAN()
    imfs = ceemdan(prices)

    return {
        'imfs': imfs[:-1],
        'residual': imfs[-1],
        'n_imfs': len(imfs) - 1
    }
```

---

## Complete HHT Trading System

```python
import numpy as np
import pandas as pd
from PyEMD import CEEMDAN
from typing import Tuple

class HHTTimingSystem:
    """
    HHT-based market timing system for futures

    Uses CEEMDAN decomposition to extract trend and generate signals.
    """

    def __init__(self,
                 n_trend_imfs: int = 3,
                 signal_smoothing: int = 3,
                 threshold: float = 0.0):
        """
        Parameters:
        -----------
        n_trend_imfs : Number of low-freq IMFs to use for trend
        signal_smoothing : Bars to smooth signal
        threshold : Trend slope threshold for signal generation
        """
        self.n_trend_imfs = n_trend_imfs
        self.signal_smoothing = signal_smoothing
        self.threshold = threshold

    def decompose(self, prices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Decompose prices into IMFs and trend"""
        ceemdan = CEEMDAN()

        try:
            imfs = ceemdan(prices)
        except Exception as e:
            print(f"CEEMDAN failed: {e}, using simple trend")
            trend = pd.Series(prices).rolling(20).mean().values
            return np.array([prices - trend]), trend

        # Trend = sum of lowest frequency IMFs
        n_use = min(self.n_trend_imfs, len(imfs))
        trend = np.sum(imfs[-n_use:], axis=0)

        return imfs[:-n_use], trend

    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate HHT indicators and signals

        Parameters:
        -----------
        df : DataFrame with 'close' column

        Returns:
        --------
        DataFrame with HHT indicators and signals
        """
        result = df.copy()
        prices = df['close'].values

        # Decompose
        imfs, trend = self.decompose(prices)

        result['hht_trend'] = trend

        # Trend slope
        trend_slope = np.gradient(trend)
        result['hht_trend_slope'] = trend_slope

        # Normalized slope
        result['hht_slope_norm'] = trend_slope / np.abs(prices) * 100

        # Price vs trend
        result['price_vs_trend'] = (prices - trend) / trend * 100

        # Raw signal
        result['hht_raw_signal'] = np.where(prices > trend, 1, -1)

        # Slope-based signal
        result['hht_slope_signal'] = np.where(
            trend_slope > self.threshold, 1,
            np.where(trend_slope < -self.threshold, -1, 0)
        )

        # Combined signal
        result['hht_signal'] = np.where(
            (prices > trend) & (trend_slope > 0), 1,
            np.where((prices < trend) & (trend_slope < 0), -1, 0)
        )

        # Smooth signal
        if self.signal_smoothing > 1:
            result['hht_signal'] = (
                result['hht_signal']
                .rolling(self.signal_smoothing)
                .mean()
                .apply(lambda x: 1 if x > 0.3 else (-1 if x < -0.3 else 0))
            )

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run backtest"""
        result = self.fit(df)

        result['returns'] = df['close'].pct_change()
        result['strategy_returns'] = result['hht_signal'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns']).cumprod()

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        sharpe = result['strategy_returns'].mean() / result['strategy_returns'].std() * np.sqrt(252)
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== HHT Backtest Results ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return result
```

---

## Adapting HHT for Futures

### Key Considerations

| Aspect | Equities | Futures |
|--------|----------|---------|
| **Data frequency** | Daily | 15min - 4H |
| **Noise level** | Medium | Higher (leverage) |
| **Best IMFs for trend** | 2-3 lowest | 3-4 lowest |
| **Signal smoothing** | 3 bars | 3-5 bars |

### Recommended Parameters

| Instrument | n_trend_imfs | signal_smoothing | Timeframe |
|------------|--------------|------------------|-----------|
| ES/MES | 3 | 3 | 1H |
| NQ/MNQ | 3 | 5 | 1H |
| GC/MGC | 4 | 3 | 1H |
| CL/MCL | 3 | 5 | 30min |

---

## Combining HHT with Other Indicators

```python
def hht_rsrs_combined(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine HHT trend detection with RSRS regime filter

    - HHT: Identifies trend direction
    - RSRS: Confirms support/resistance dynamics
    """
    # HHT
    hht = HHTTimingSystem(n_trend_imfs=3)
    result = hht.fit(df)

    # RSRS (simplified)
    from scipy import stats
    N = 18
    rsrs = []
    for i in range(N, len(df)):
        slope, _, _, _, _ = stats.linregress(
            df['low'].iloc[i-N:i],
            df['high'].iloc[i-N:i]
        )
        rsrs.append(slope)
    result['rsrs'] = [np.nan]*N + rsrs
    result['rsrs_z'] = (result['rsrs'] - result['rsrs'].rolling(250).mean()) / result['rsrs'].rolling(250).std()

    # Combined signal
    result['combined_signal'] = np.where(
        (result['hht_signal'] == 1) & (result['rsrs_z'] > 0), 1,
        np.where((result['hht_signal'] == -1) & (result['rsrs_z'] < 0), -1, 0)
    )

    return result
```

---

## Installation

```bash
pip install EMD-signal  # PyEMD
pip install scipy numpy pandas
```

---

## References

1. Huang, N. E., et al. (1998) - "The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis"

2. China Merchants Securities (2024) - "Technical Timing Series: Trading Strategy Combining Improved HHT Model and Classification Algorithm"

3. Wu, Z. & Huang, N. E. (2009) - "Ensemble Empirical Mode Decomposition"
