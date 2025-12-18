# Time-Varying Sharpe Ratio (T-Sharpe)

## Overview

**Source:** Guosen Securities, based on Robert Whitelaw (1994, 1997)
**Original Application:** A-Share index timing
**Adaptation:** Futures regime detection and timing

The Time-Varying Sharpe Ratio model estimates conditional Sharpe ratios that change over time based on economic variables. High T-Sharpe indicates favorable risk-adjusted returns ahead; low T-Sharpe suggests caution.

---

## Core Concept

### The Intuition

Traditional Sharpe ratio is backward-looking. T-Sharpe attempts to **predict** the Sharpe ratio going forward using:
- Economic indicators (M1 growth, bond yields)
- Valuation metrics (P/E ratio)
- Market volatility

### Key Insight

When T-Sharpe is:
- **High (> 0.3)**: Market offers good risk-adjusted returns - be long
- **Low (< -0.3)**: Poor risk/reward - stay in cash
- **Near zero**: Stable/uncertain - hold current position

---

## Implementation

### Direct Estimation Method (Simpler)

```python
import numpy as np
import pandas as pd

def time_varying_sharpe_direct(df: pd.DataFrame,
                                risk_free_rate: float = 0.03) -> pd.Series:
    """
    Direct estimation of Time-Varying Sharpe Ratio

    Uses Whitelaw (1997) method:
    S_t = (R_t - Rf) / sigma_t

    Where sigma_t = sqrt(sum(daily_returns^2)) for the period

    Parameters:
    -----------
    df : DataFrame with 'close' column (daily data)
    risk_free_rate : Annual risk-free rate (default 3%)

    Returns:
    --------
    Monthly T-Sharpe series
    """
    # Calculate daily log returns
    returns = np.log(df['close'] / df['close'].shift(1))

    # Monthly return (sum of log returns)
    monthly_return = returns.groupby(pd.Grouper(freq='M')).sum()

    # Monthly volatility: sqrt(sum of squared returns)
    # This is the realized volatility measure
    monthly_vol = returns.groupby(pd.Grouper(freq='M')).apply(
        lambda x: np.sqrt((x ** 2).sum())
    )

    # Monthly risk-free return
    rf_monthly = risk_free_rate / 12

    # Excess return
    excess_return = monthly_return - rf_monthly

    # T-Sharpe
    t_sharpe = excess_return / monthly_vol
    t_sharpe.name = 'T_Sharpe'

    return t_sharpe


def tsharpe_with_wavelet_smoothing(t_sharpe: pd.Series,
                                    wavelet: str = 'db4',
                                    level: int = 4) -> pd.Series:
    """
    Apply wavelet denoising to T-Sharpe for smoother signals
    """
    import pywt

    values = t_sharpe.dropna().values

    # Decompose
    coeffs = pywt.wavedec(values, wavelet, level=level)

    # Calculate threshold
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(values)))

    # Apply soft thresholding to details
    denoised_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        denoised = pywt.threshold(detail, threshold, mode='soft')
        denoised_coeffs.append(denoised)

    # Reconstruct
    smoothed = pywt.waverec(denoised_coeffs, wavelet)[:len(values)]

    result = pd.Series(smoothed, index=t_sharpe.dropna().index)
    result.name = 'T_Sharpe_Smoothed'

    return result
```

### Regression-Based Estimation (Advanced)

```python
import statsmodels.api as sm
from typing import Tuple, List

def tsharpe_regression(df: pd.DataFrame,
                       explanatory_vars: List[str],
                       lookback: int = 30) -> pd.DataFrame:
    """
    Rolling regression to predict T-Sharpe

    Model: S_t+1 = X_t * beta + epsilon

    Uses lagged economic variables to predict next period's Sharpe

    Parameters:
    -----------
    df : DataFrame with T-Sharpe and explanatory variables
    explanatory_vars : List of column names for X variables
    lookback : Rolling window size in months

    Returns:
    --------
    DataFrame with predicted T-Sharpe values
    """
    result = df.copy()

    y_col = 'T_Sharpe'
    predictions = []

    for i in range(lookback, len(df)):
        # Training window
        train_df = df.iloc[i-lookback:i]

        # Current X for prediction
        current_x = df[explanatory_vars].iloc[i:i+1]

        # Prepare data
        X = sm.add_constant(train_df[explanatory_vars].fillna(0))
        y = train_df[y_col].fillna(0)

        try:
            # Fit OLS
            model = sm.OLS(y, X).fit()

            # Predict
            X_pred = sm.add_constant(current_x.fillna(0))
            pred = model.predict(X_pred)[0]
            predictions.append(pred)
        except:
            predictions.append(np.nan)

    # Pad beginning
    predictions = [np.nan] * lookback + predictions

    result['T_Sharpe_Predicted'] = predictions

    return result


def two_step_tsharpe(df: pd.DataFrame,
                     x_cols: List[str],
                     lookback: int = 30) -> pd.Series:
    """
    Whitelaw (1994) Two-Step Regression Model

    Step 1: R_t = X_t * beta + epsilon
    Step 2: sqrt(pi/2) * |epsilon| = X_t * gamma + error

    T-Sharpe = (X_t * beta) / (X_t * gamma)

    Parameters:
    -----------
    df : DataFrame with returns and explanatory variables
    x_cols : Explanatory variable columns
    lookback : Rolling window

    Returns:
    --------
    Predicted T-Sharpe series
    """
    results = []

    for i in range(lookback, len(df)):
        window = df.iloc[i-lookback:i]
        current_x = df[x_cols].iloc[i]

        y = window['returns'].fillna(0)
        X = sm.add_constant(window[x_cols].fillna(0))

        try:
            # Step 1: Regression on returns
            model_1 = sm.OLS(y, X).fit()
            beta = model_1.params

            # Step 2: Regression on absolute residuals
            resid = np.sqrt(np.pi / 2) * np.abs(model_1.resid)
            model_2 = sm.OLS(resid, X).fit()
            gamma = model_2.params

            # Calculate T-Sharpe
            x_with_const = np.concatenate([[1], current_x.values])
            t_sharpe = (x_with_const @ beta) / (x_with_const @ gamma)
            results.append(t_sharpe)
        except:
            results.append(np.nan)

    # Pad beginning
    results = [np.nan] * lookback + results

    return pd.Series(results, index=df.index, name='T_Sharpe_TwoStep')
```

---

## Trading System

```python
class TSharpeTradingSystem:
    """
    Time-Varying Sharpe Ratio Trading System

    Uses T-Sharpe to time market entry/exit
    """

    def __init__(self,
                 open_threshold: float = 0.3,
                 close_threshold: float = -0.3,
                 use_smoothing: bool = True):
        """
        Parameters:
        -----------
        open_threshold : T-Sharpe above this = go long
        close_threshold : T-Sharpe below this = exit to cash
        use_smoothing : Apply wavelet smoothing
        """
        self.open_threshold = open_threshold
        self.close_threshold = close_threshold
        self.use_smoothing = use_smoothing

    def generate_signals(self, t_sharpe: pd.Series) -> pd.Series:
        """
        Generate trading signals with hysteresis

        Signal:
        1 = Long position
        0 = Cash/Flat

        Logic:
        - If T-Sharpe > open_threshold: Go long
        - If T-Sharpe < close_threshold: Exit to cash
        - Between thresholds: Maintain current position
        """
        if self.use_smoothing:
            signal_data = tsharpe_with_wavelet_smoothing(t_sharpe)
        else:
            signal_data = t_sharpe

        positions = np.zeros(len(signal_data))

        for i in range(1, len(signal_data)):
            value = signal_data.iloc[i]

            if value > self.open_threshold:
                positions[i] = 1
            elif value < self.close_threshold:
                positions[i] = 0
            else:
                # Maintain previous position
                positions[i] = positions[i-1]

        return pd.Series(positions, index=signal_data.index, name='position')

    def backtest(self, df: pd.DataFrame, t_sharpe: pd.Series) -> pd.DataFrame:
        """
        Run backtest on T-Sharpe strategy

        Parameters:
        -----------
        df : DataFrame with 'close' prices (daily or monthly)
        t_sharpe : T-Sharpe series (monthly)

        Returns:
        --------
        DataFrame with strategy results
        """
        # Align data to monthly
        monthly_close = df['close'].resample('M').last()
        monthly_close = monthly_close.reindex(t_sharpe.index)

        # Generate signals
        positions = self.generate_signals(t_sharpe)

        # Calculate returns
        monthly_returns = monthly_close.pct_change()

        # Strategy returns (position from previous period)
        strategy_returns = positions.shift(1) * monthly_returns

        # Results
        result = pd.DataFrame({
            'close': monthly_close,
            't_sharpe': t_sharpe,
            'position': positions,
            'monthly_return': monthly_returns,
            'strategy_return': strategy_returns,
            'cumulative': (1 + strategy_returns.fillna(0)).cumprod()
        })

        # Metrics
        total_return = result['cumulative'].iloc[-1] - 1
        sharpe = (result['strategy_return'].mean() /
                  result['strategy_return'].std() * np.sqrt(12))
        max_dd = (result['cumulative'] / result['cumulative'].cummax() - 1).min()

        print(f"=== T-Sharpe Backtest ===")
        print(f"Total Return: {total_return:.2%}")
        print(f"Annual Sharpe: {sharpe:.2f}")
        print(f"Max Drawdown: {max_dd:.2%}")

        return result
```

---

## Adapting for Futures

### Key Differences from Equities

| Aspect | Equities | Futures |
|--------|----------|---------|
| Frequency | Monthly | Weekly or Daily |
| Risk-free rate | Treasury yield | Fed Funds or SOFR |
| Volatility | Historical | Implied or Realized |
| Position | Long only | Long/Short |

### Futures Implementation

```python
def futures_tsharpe(df: pd.DataFrame,
                    lookback: int = 20,
                    rf_rate: float = 0.05) -> pd.DataFrame:
    """
    T-Sharpe adapted for futures trading

    Uses shorter lookback and daily frequency

    Parameters:
    -----------
    df : DataFrame with OHLCV data
    lookback : Days for rolling calculation
    rf_rate : Annual risk-free rate

    Returns:
    --------
    DataFrame with T-Sharpe and signals
    """
    result = df.copy()

    # Daily returns
    result['returns'] = df['close'].pct_change()

    # Rolling metrics
    result['rolling_return'] = result['returns'].rolling(lookback).sum()
    result['rolling_vol'] = result['returns'].rolling(lookback).apply(
        lambda x: np.sqrt((x ** 2).sum())
    )

    # Daily risk-free rate
    rf_daily = rf_rate / 252 * lookback

    # T-Sharpe
    result['t_sharpe'] = (result['rolling_return'] - rf_daily) / result['rolling_vol']

    # Z-score normalization for comparability
    result['t_sharpe_z'] = (
        (result['t_sharpe'] - result['t_sharpe'].rolling(252).mean()) /
        result['t_sharpe'].rolling(252).std()
    )

    # Trading signals for futures (can go short)
    result['signal'] = np.where(
        result['t_sharpe_z'] > 1.0, 1,    # Long
        np.where(result['t_sharpe_z'] < -1.0, -1, 0)  # Short or Flat
    )

    return result
```

---

## Recommended Parameters

### For Monthly Equity Timing (Original)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Lookback | 30 months | For regression model |
| Open threshold | 0.3 | Go long |
| Close threshold | -0.3 | Exit |
| Wavelet | db4, level 4 | For smoothing |

### For Futures (Adapted)

| Instrument | Lookback | Open | Close | Frequency |
|------------|----------|------|-------|-----------|
| ES/MES | 20 days | 1.0 std | -1.0 std | Daily |
| NQ/MNQ | 15 days | 1.2 std | -1.2 std | Daily |
| GC/MGC | 30 days | 0.8 std | -0.8 std | Daily |
| CL/MCL | 20 days | 1.0 std | -1.0 std | Daily |

---

## Explanatory Variables for Regression

### Original (Chinese Markets)

1. **M1 Growth Rate** - Money supply momentum
2. **Index P/E Ratio** - Valuation
3. **1-Year Treasury Yield** - Risk-free rate
4. **Credit Spread** - Risk appetite

### Adapted for US Futures

1. **VIX Level** - Market fear
2. **Yield Curve Slope** - Economic outlook
3. **Dollar Index** - Currency strength
4. **Put/Call Ratio** - Sentiment

---

## Combining with Other Indicators

```python
def tsharpe_rsrs_combined(df: pd.DataFrame,
                          t_sharpe: pd.Series,
                          rsrs: pd.Series) -> pd.DataFrame:
    """
    Combine T-Sharpe with RSRS for confirmation

    - T-Sharpe: Overall market regime
    - RSRS: Support/resistance dynamics

    Signal:
    - Both positive: Strong long
    - Both negative: Strong short/exit
    - Mixed: Reduced position
    """
    result = df.copy()

    # Align signals
    result['t_sharpe'] = t_sharpe
    result['rsrs'] = rsrs

    # Combined signal
    result['signal'] = np.where(
        (result['t_sharpe'] > 0.3) & (result['rsrs'] > 0.7), 1,
        np.where(
            (result['t_sharpe'] < -0.3) & (result['rsrs'] < -0.7), -1, 0
        )
    )

    return result
```

---

## Limitations

1. **Lagging indicator** - Based on historical data
2. **Regime dependent** - Works better in trending markets
3. **Economic data delays** - Monthly data arrives late
4. **Model risk** - Regression relationships can break down

---

## References

1. Whitelaw, R. (1994) - "Time-Varying Sharpe Ratios and Market Timing"

2. Whitelaw, R. (1997) - "Time Variation and Covariability in the Expectation and Volatility of Stock Market Returns"

3. Guosen Securities - "Time-Varying Sharpe Ratio Market Timing Model"
