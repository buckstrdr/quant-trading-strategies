# Wavelet Analysis for Market Timing

## Overview

**Source:** Guosen Securities (2010), Ping An Securities (2012)
**Original Application:** A-Share index prediction
**Adaptation:** Futures denoising and cycle detection

Wavelet analysis decomposes price data into different frequency components while preserving time information - unlike Fourier transforms. This makes it ideal for detecting cycles and trends in non-stationary financial data.

---

## Core Concept

### Wavelets vs Fourier

| Fourier Transform | Wavelet Transform |
|-------------------|-------------------|
| Frequency only | Frequency + Time |
| Global view | Local view |
| Assumes stationarity | Handles non-stationarity |
| Fixed resolution | Multi-resolution |

### Key Insight

Price data contains multiple overlapping cycles:
- **High frequency**: Noise, intraday fluctuations
- **Medium frequency**: Weekly/monthly cycles
- **Low frequency**: Long-term trends

Wavelets let you **isolate and analyze each separately**.

---

## Implementation

### Basic Wavelet Decomposition

```python
import pywt
import numpy as np
import pandas as pd

def wavelet_decompose(prices: np.ndarray,
                      wavelet: str = 'db4',
                      level: int = 4) -> dict:
    """
    Decompose price series using Discrete Wavelet Transform

    Parameters:
    -----------
    prices : Price series
    wavelet : Wavelet type ('db4', 'haar', 'sym5', etc.)
    level : Decomposition level

    Returns:
    --------
    dict with approximation (trend) and details (cycles)
    """
    # Decompose
    coeffs = pywt.wavedec(prices, wavelet, level=level)

    # coeffs[0] = approximation (lowest frequency / trend)
    # coeffs[1:] = details (higher frequencies)

    return {
        'approximation': coeffs[0],  # Trend
        'details': coeffs[1:],       # Cycles (high to low freq)
        'coeffs': coeffs,
        'wavelet': wavelet,
        'level': level
    }


def wavelet_reconstruct(coeffs: list, wavelet: str, level: int) -> np.ndarray:
    """Reconstruct signal from wavelet coefficients"""
    return pywt.waverec(coeffs, wavelet)
```

### Denoising with Wavelets

```python
def wavelet_denoise(prices: np.ndarray,
                    wavelet: str = 'db4',
                    level: int = 4,
                    threshold_mode: str = 'soft') -> np.ndarray:
    """
    Denoise price series using wavelet thresholding

    Parameters:
    -----------
    prices : Price series
    wavelet : Wavelet type
    level : Decomposition level
    threshold_mode : 'soft' or 'hard'

    Returns:
    --------
    Denoised price series
    """
    # Decompose
    coeffs = pywt.wavedec(prices, wavelet, level=level)

    # Calculate threshold (universal threshold)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(prices)))

    # Apply threshold to detail coefficients (keep approximation)
    denoised_coeffs = [coeffs[0]]  # Keep approximation unchanged
    for detail in coeffs[1:]:
        if threshold_mode == 'soft':
            denoised = pywt.threshold(detail, threshold, mode='soft')
        else:
            denoised = pywt.threshold(detail, threshold, mode='hard')
        denoised_coeffs.append(denoised)

    # Reconstruct
    denoised_signal = pywt.waverec(denoised_coeffs, wavelet)

    # Match length (reconstruction may add extra sample)
    return denoised_signal[:len(prices)]
```

### Extract Trend (Low Frequency)

```python
def wavelet_trend(prices: np.ndarray,
                  wavelet: str = 'db4',
                  level: int = 4) -> np.ndarray:
    """
    Extract trend by keeping only approximation coefficients

    This removes high-frequency noise and cycles
    """
    coeffs = pywt.wavedec(prices, wavelet, level=level)

    # Zero out all detail coefficients
    trend_coeffs = [coeffs[0]]  # Keep approximation
    for detail in coeffs[1:]:
        trend_coeffs.append(np.zeros_like(detail))

    # Reconstruct trend
    trend = pywt.waverec(trend_coeffs, wavelet)

    return trend[:len(prices)]
```

---

## Trading Signals from Wavelets

### Price vs Denoised Trend

```python
def wavelet_trend_signal(df: pd.DataFrame,
                         wavelet: str = 'db4',
                         level: int = 4) -> pd.DataFrame:
    """
    Generate signals based on price vs wavelet trend

    Long: Price > Trend
    Short: Price < Trend
    """
    result = df.copy()
    prices = df['close'].values

    # Extract trend
    trend = wavelet_trend(prices, wavelet, level)
    result['wavelet_trend'] = trend

    # Denoised price
    denoised = wavelet_denoise(prices, wavelet, level)
    result['wavelet_denoised'] = denoised

    # Signal
    result['signal'] = np.where(prices > trend, 1, -1)

    # Trend slope for confirmation
    result['trend_slope'] = np.gradient(trend)
    result['confirmed_signal'] = np.where(
        (prices > trend) & (result['trend_slope'] > 0), 1,
        np.where((prices < trend) & (result['trend_slope'] < 0), -1, 0)
    )

    return result
```

### Cycle Detection

```python
def wavelet_cycle_signal(df: pd.DataFrame,
                         wavelet: str = 'db4',
                         level: int = 4,
                         cycle_level: int = 2) -> pd.DataFrame:
    """
    Generate signals based on dominant cycle

    Parameters:
    -----------
    cycle_level : Which detail level to use (1=fastest, level=slowest)
    """
    result = df.copy()
    prices = df['close'].values

    # Decompose
    coeffs = pywt.wavedec(prices, wavelet, level=level)

    # Extract specific cycle
    # Reconstruct only the chosen detail level
    cycle_coeffs = [np.zeros_like(coeffs[0])]  # Zero approximation
    for i, detail in enumerate(coeffs[1:], 1):
        if i == cycle_level:
            cycle_coeffs.append(detail)
        else:
            cycle_coeffs.append(np.zeros_like(detail))

    cycle = pywt.waverec(cycle_coeffs, wavelet)[:len(prices)]
    result['cycle'] = cycle

    # Cycle signal: buy at troughs, sell at peaks
    cycle_diff = np.gradient(cycle)
    result['cycle_momentum'] = cycle_diff

    # Zero crossings of cycle derivative = turning points
    result['signal'] = np.where(
        (cycle_diff > 0) & (cycle < 0), 1,   # Rising from below zero
        np.where((cycle_diff < 0) & (cycle > 0), -1, 0)  # Falling from above
    )

    return result
```

---

## Multi-Resolution Analysis

```python
class WaveletMRA:
    """
    Multi-Resolution Analysis for trading

    Analyzes price at multiple timeframes simultaneously
    """

    def __init__(self, wavelet: str = 'db4', max_level: int = 6):
        self.wavelet = wavelet
        self.max_level = max_level

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform multi-resolution analysis

        Returns DataFrame with trend and cycles at each level
        """
        result = df.copy()
        prices = df['close'].values

        # Decompose
        coeffs = pywt.wavedec(prices, self.wavelet, level=self.max_level)

        # Reconstruct each level separately
        for i in range(len(coeffs)):
            # Create coefficient list with only this level
            recon_coeffs = [np.zeros_like(c) for c in coeffs]
            recon_coeffs[i] = coeffs[i]

            component = pywt.waverec(recon_coeffs, self.wavelet)[:len(prices)]

            if i == 0:
                result['trend'] = component
            else:
                result[f'cycle_D{i}'] = component

        # Combined trend signal
        result['trend_signal'] = np.where(prices > result['trend'], 1, -1)

        # Cycle momentum
        for i in range(1, len(coeffs)):
            col = f'cycle_D{i}'
            if col in result.columns:
                result[f'{col}_momentum'] = np.gradient(result[col])

        return result

    def get_dominant_cycle(self, df: pd.DataFrame) -> tuple:
        """
        Find the dominant cycle (highest energy)
        """
        prices = df['close'].values
        coeffs = pywt.wavedec(prices, self.wavelet, level=self.max_level)

        # Calculate energy of each detail level
        energies = []
        for i, detail in enumerate(coeffs[1:], 1):
            energy = np.sum(detail ** 2)
            energies.append((i, energy))

        # Sort by energy
        energies.sort(key=lambda x: x[1], reverse=True)

        dominant_level = energies[0][0]
        return dominant_level, energies
```

---

## Wavelet + SVM Prediction

The original Guosen research combined wavelets with SVM:

```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

def wavelet_svm_predictor(df: pd.DataFrame,
                          wavelet: str = 'db4',
                          level: int = 4,
                          lookback: int = 20,
                          forward: int = 5):
    """
    Wavelet features + SVM classifier for direction prediction

    Features:
    - Wavelet coefficients at each level
    - Trend slope
    - Cycle phases
    """
    result = df.copy()
    prices = df['close'].values

    features_list = []

    for i in range(lookback, len(prices)):
        window = prices[i-lookback:i]

        # Decompose window
        coeffs = pywt.wavedec(window, wavelet, level=level)

        features = []

        # Approximation features (trend)
        approx = coeffs[0]
        features.extend([
            approx[-1],                    # Last value
            np.mean(approx),               # Mean
            approx[-1] - approx[0],        # Slope
        ])

        # Detail features (cycles)
        for detail in coeffs[1:]:
            features.extend([
                detail[-1],                # Last value
                np.std(detail),            # Volatility
                np.sum(detail ** 2),       # Energy
            ])

        features_list.append(features)

    # Pad beginning
    n_features = len(features_list[0])
    features_list = [[np.nan] * n_features] * lookback + features_list

    # Create feature DataFrame
    feature_df = pd.DataFrame(features_list, index=df.index)

    # Target: future direction
    result['forward_return'] = df['close'].pct_change(forward).shift(-forward)
    result['target'] = (result['forward_return'] > 0).astype(int)

    # Combine
    result = pd.concat([result, feature_df], axis=1)

    return result


def train_wavelet_svm(df: pd.DataFrame, train_ratio: float = 0.7):
    """Train and evaluate wavelet + SVM model"""

    # Get features
    feature_cols = [c for c in df.columns if isinstance(c, int)]

    # Clean data
    df_clean = df.dropna()

    # Split
    train_size = int(len(df_clean) * train_ratio)
    train = df_clean.iloc[:train_size]
    test = df_clean.iloc[train_size:]

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    y_train = train['target']
    y_test = test['target']

    # Train SVM
    svm = SVC(kernel='rbf', C=1.0, gamma='scale')
    svm.fit(X_train, y_train)

    # Evaluate
    train_acc = (svm.predict(X_train) == y_train).mean()
    test_acc = (svm.predict(X_test) == y_test).mean()

    print(f"Train Accuracy: {train_acc:.2%}")
    print(f"Test Accuracy: {test_acc:.2%}")

    return svm, scaler
```

---

## Complete Wavelet Trading System

```python
import numpy as np
import pandas as pd
import pywt

class WaveletTradingSystem:
    """
    Wavelet-based trading system for futures

    Combines trend following with cycle timing
    """

    def __init__(self,
                 wavelet: str = 'db4',
                 level: int = 4,
                 denoise: bool = True):
        self.wavelet = wavelet
        self.level = level
        self.denoise = denoise

    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate indicators and signals"""
        result = df.copy()
        prices = df['close'].values

        # Denoise
        if self.denoise:
            denoised = wavelet_denoise(prices, self.wavelet, self.level)
            result['denoised'] = denoised
        else:
            denoised = prices

        # Extract trend
        trend = wavelet_trend(prices, self.wavelet, self.level)
        result['trend'] = trend

        # Trend slope
        result['trend_slope'] = pd.Series(np.gradient(trend), index=df.index)

        # Price relative to trend
        result['price_vs_trend'] = (prices - trend) / trend * 100

        # Decompose for cycles
        coeffs = pywt.wavedec(prices, self.wavelet, level=self.level)

        # Get dominant cycle (detail level 2 typically)
        cycle_coeffs = [np.zeros_like(coeffs[0])]
        for i, detail in enumerate(coeffs[1:], 1):
            if i == 2:  # Use level 2 detail
                cycle_coeffs.append(detail)
            else:
                cycle_coeffs.append(np.zeros_like(detail))

        cycle = pywt.waverec(cycle_coeffs, self.wavelet)[:len(prices)]
        result['cycle'] = cycle
        result['cycle_momentum'] = np.gradient(cycle)

        # Generate signals
        # Trend signal
        result['trend_signal'] = np.where(
            (prices > trend) & (result['trend_slope'] > 0), 1,
            np.where((prices < trend) & (result['trend_slope'] < 0), -1, 0)
        )

        # Cycle signal (mean reversion within trend)
        result['cycle_signal'] = np.where(
            result['cycle_momentum'] > 0, 1, -1
        )

        # Combined signal
        result['signal'] = np.where(
            (result['trend_signal'] == 1) & (result['cycle_signal'] == 1), 1,
            np.where((result['trend_signal'] == -1) & (result['cycle_signal'] == -1), -1, 0)
        )

        return result

    def backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run backtest"""
        result = self.fit(df)

        result['returns'] = df['close'].pct_change()
        result['strategy_returns'] = result['signal'].shift(1) * result['returns']
        result['cumulative'] = (1 + result['strategy_returns']).cumprod()

        total_return = result['cumulative'].iloc[-1] - 1
        sharpe = result['strategy_returns'].mean() / result['strategy_returns'].std() * np.sqrt(252)
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== Wavelet Backtest Results ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return result
```

---

## Recommended Wavelets for Financial Data

| Wavelet | Characteristics | Best For |
|---------|-----------------|----------|
| **db4** (Daubechies 4) | Good balance | General purpose |
| **db8** | Smoother | Trend extraction |
| **haar** | Simplest | Step detection |
| **sym5** | Near-symmetric | Avoiding phase shift |
| **coif3** | Near-symmetric | Signal analysis |

---

## Parameters for Futures

| Instrument | Wavelet | Level | Timeframe |
|------------|---------|-------|-----------|
| ES/MES | db4 | 4 | 1H |
| NQ/MNQ | db4 | 4 | 1H |
| GC/MGC | db8 | 5 | 1H |
| CL/MCL | db4 | 4 | 30min |

---

## Installation

```bash
pip install PyWavelets
pip install scipy numpy pandas
```

---

## References

1. Guosen Securities (2010) - "Index Prediction Model Based on Wavelet Analysis and SVM"

2. Ping An Securities (2012) - "Wavelet Analysis and SVM Timing Research"

3. Mallat, S. (1989) - "A Theory for Multiresolution Signal Decomposition"
