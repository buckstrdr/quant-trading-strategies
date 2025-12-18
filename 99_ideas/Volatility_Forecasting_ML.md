# ML Volatility Forecasting

Hybrid LSTM-GARCH models for realized volatility prediction, extracted from bitcoin_volatility_forecasting and LSTM_GARCH repositories.

---

## Core Concept

Traditional GARCH models capture volatility clustering but assume fixed functional form. Neural networks (LSTM) learn complex patterns but may miss econometric structure. **Hybrid models combine both**: GARCH for baseline volatility dynamics, LSTM for residual patterns and regime changes.

---

## Realized Volatility Calculation

```python
import numpy as np
import pandas as pd

def realized_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    """
    Calculate realized volatility (annualized standard deviation).

    Args:
        returns: Log returns series
        window: Rolling window size (default 21 = monthly)

    Returns:
        Annualized realized volatility
    """
    return returns.rolling(window).std() * np.sqrt(252)


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 21) -> pd.Series:
    """
    Parkinson volatility estimator using high-low range.
    More efficient than close-to-close when you have intraday data.
    """
    log_hl = np.log(high / low)
    return np.sqrt(
        (1 / (4 * np.log(2))) * (log_hl ** 2).rolling(window).mean()
    ) * np.sqrt(252)


def garman_klass_volatility(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series,
    window: int = 21
) -> pd.Series:
    """
    Garman-Klass volatility - uses OHLC for better efficiency.
    """
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)

    gk = 0.5 * log_hl**2 - (2*np.log(2) - 1) * log_co**2
    return np.sqrt(gk.rolling(window).mean() * 252)


def yang_zhang_volatility(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series,
    window: int = 21
) -> pd.Series:
    """
    Yang-Zhang volatility - handles overnight jumps.
    Best estimator when you have OHLC data.
    """
    log_ho = np.log(high / open_)
    log_lo = np.log(low / open_)
    log_co = np.log(close / open_)

    # Rogers-Satchell component
    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

    # Overnight variance
    log_oc = np.log(open_ / close.shift(1))
    overnight_var = log_oc.rolling(window).var()

    # Open-to-close variance
    open_close_var = log_co.rolling(window).var()

    # Yang-Zhang estimator
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    yz_var = overnight_var + k * open_close_var + (1 - k) * rs.rolling(window).mean()

    return np.sqrt(yz_var * 252)
```

---

## GARCH Baseline Model

```python
from arch import arch_model
from arch.univariate import GARCH, EGARCH, FIGARCH
import warnings
warnings.filterwarnings('ignore')

class GARCHForecaster:
    """
    GARCH family models for volatility forecasting.
    """

    def __init__(self, model_type: str = 'GARCH', p: int = 1, q: int = 1):
        """
        Args:
            model_type: 'GARCH', 'EGARCH', 'GJR-GARCH', 'FIGARCH'
            p: ARCH order
            q: GARCH order
        """
        self.model_type = model_type
        self.p = p
        self.q = q
        self.fitted_model = None

    def fit(self, returns: pd.Series, dist: str = 'normal'):
        """
        Fit GARCH model.

        Args:
            returns: Log returns (scaled by 100 for numerical stability)
            dist: 'normal', 't', 'skewt', 'ged'
        """
        # Scale returns for numerical stability
        scaled_returns = returns * 100

        if self.model_type == 'GARCH':
            model = arch_model(
                scaled_returns,
                mean='Constant',
                vol='GARCH',
                p=self.p,
                q=self.q,
                dist=dist
            )
        elif self.model_type == 'EGARCH':
            # EGARCH captures asymmetric volatility (leverage effect)
            model = arch_model(
                scaled_returns,
                mean='Constant',
                vol='EGARCH',
                p=self.p,
                q=self.q,
                dist=dist
            )
        elif self.model_type == 'GJR-GARCH':
            # GJR-GARCH: another asymmetric model
            model = arch_model(
                scaled_returns,
                mean='Constant',
                vol='GARCH',
                p=self.p,
                o=1,  # Asymmetric order
                q=self.q,
                dist=dist
            )
        elif self.model_type == 'FIGARCH':
            # FIGARCH: long memory in volatility
            model = arch_model(
                scaled_returns,
                mean='Constant',
                vol='FIGARCH',
                p=self.p,
                q=self.q,
                dist=dist
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.fitted_model = model.fit(disp='off')
        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """
        Forecast volatility.

        Returns:
            Array of forecasted volatility (annualized)
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted")

        forecasts = self.fitted_model.forecast(horizon=horizon)
        # Convert variance to annualized volatility
        # Divide by 100^2 to undo scaling, multiply by sqrt(252) to annualize
        return np.sqrt(forecasts.variance.values[-1] / 10000 * 252)

    def conditional_volatility(self) -> pd.Series:
        """Get in-sample conditional volatility."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted")
        # Undo scaling and annualize
        return np.sqrt(self.fitted_model.conditional_volatility**2 / 10000 * 252)


def fit_best_garch(returns: pd.Series, max_p: int = 3, max_q: int = 3) -> GARCHForecaster:
    """
    Find best GARCH model using AIC.
    """
    best_aic = np.inf
    best_model = None

    for model_type in ['GARCH', 'EGARCH', 'GJR-GARCH']:
        for p in range(1, max_p + 1):
            for q in range(1, max_q + 1):
                try:
                    forecaster = GARCHForecaster(model_type, p, q)
                    forecaster.fit(returns, dist='t')  # t-dist handles fat tails

                    aic = forecaster.fitted_model.aic
                    if aic < best_aic:
                        best_aic = aic
                        best_model = forecaster
                except:
                    continue

    return best_model
```

---

## LSTM Volatility Model

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

class VolatilityDataset(Dataset):
    """Dataset for volatility forecasting."""

    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_len: int = 20):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.features) - self.seq_len

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.seq_len]
        y = self.targets[idx + self.seq_len]
        return x, y


class LSTMVolatility(nn.Module):
    """
    LSTM model for volatility forecasting.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softmax(dim=1)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Softplus()  # Ensure positive output
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)

        # Attention mechanism
        attention_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        context = torch.sum(attention_weights * lstm_out, dim=1)  # (batch, hidden)

        # Output
        out = self.fc(context)  # (batch, 1)
        return out.squeeze(-1)


class HARVolatility(nn.Module):
    """
    HAR-RV inspired neural network.
    Heterogeneous Autoregressive model uses daily, weekly, monthly lags.
    """

    def __init__(self, hidden_size: int = 32):
        super().__init__()

        # Daily (1-day), Weekly (5-day), Monthly (22-day) features
        self.daily_fc = nn.Linear(1, hidden_size)
        self.weekly_fc = nn.Linear(1, hidden_size)
        self.monthly_fc = nn.Linear(1, hidden_size)

        self.combine = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Softplus()
        )

    def forward(self, daily_rv, weekly_rv, monthly_rv):
        d = self.daily_fc(daily_rv.unsqueeze(-1))
        w = self.weekly_fc(weekly_rv.unsqueeze(-1))
        m = self.monthly_fc(monthly_rv.unsqueeze(-1))

        combined = torch.cat([d, w, m], dim=-1)
        return self.combine(combined).squeeze(-1)


def prepare_vol_features(df: pd.DataFrame, target_col: str = 'realized_vol') -> tuple:
    """
    Prepare features for volatility forecasting.

    Expected columns: open, high, low, close, volume
    """
    features = pd.DataFrame(index=df.index)

    # Returns
    features['returns'] = np.log(df['close'] / df['close'].shift(1))
    features['abs_returns'] = features['returns'].abs()

    # Volatility estimators
    features['rv_daily'] = features['returns'].rolling(1).std()
    features['rv_weekly'] = features['returns'].rolling(5).std()
    features['rv_monthly'] = features['returns'].rolling(22).std()

    # Range-based estimators
    features['parkinson'] = parkinson_volatility(df['high'], df['low'], window=5)
    features['gk'] = garman_klass_volatility(
        df['open'], df['high'], df['low'], df['close'], window=5
    )

    # Lagged volatility (autoregressive features)
    for lag in [1, 2, 3, 5, 10, 22]:
        features[f'rv_lag_{lag}'] = features['rv_monthly'].shift(lag)

    # Squared returns (proxy for variance)
    features['squared_returns'] = features['returns'] ** 2
    features['sq_ret_ma5'] = features['squared_returns'].rolling(5).mean()
    features['sq_ret_ma22'] = features['squared_returns'].rolling(22).mean()

    # Volume features (if available)
    if 'volume' in df.columns:
        features['volume_ma'] = df['volume'].rolling(20).mean()
        features['volume_ratio'] = df['volume'] / features['volume_ma']

    # Target: next-day realized volatility
    target = realized_volatility(features['returns'], window=22).shift(-1)

    # Drop NaN
    valid_idx = features.dropna().index.intersection(target.dropna().index)
    features = features.loc[valid_idx]
    target = target.loc[valid_idx]

    return features, target


def train_lstm_vol(
    features: pd.DataFrame,
    target: pd.Series,
    seq_len: int = 20,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 0.001,
    train_ratio: float = 0.8
) -> LSTMVolatility:
    """
    Train LSTM volatility model.
    """
    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)
    y = target.values

    # Train/val split (time series, no shuffle)
    split_idx = int(len(X) * train_ratio)

    train_dataset = VolatilityDataset(X[:split_idx], y[:split_idx], seq_len)
    val_dataset = VolatilityDataset(X[split_idx:], y[split_idx:], seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Model
    model = LSTMVolatility(input_size=features.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )

    best_val_loss = np.inf
    patience_counter = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                pred = model(X_batch)
                val_loss += criterion(pred, y_batch).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= 20:
                break

    model.load_state_dict(best_state)
    return model, scaler
```

---

## Hybrid LSTM-GARCH Model

```python
class HybridLSTMGARCH:
    """
    Hybrid model: GARCH for baseline + LSTM for residual patterns.

    The idea: GARCH captures volatility clustering well but misses
    complex patterns. Train LSTM on GARCH residuals to capture
    what GARCH misses.
    """

    def __init__(self, garch_type: str = 'GJR-GARCH', seq_len: int = 20):
        self.garch_type = garch_type
        self.seq_len = seq_len
        self.garch_model = None
        self.lstm_model = None
        self.scaler = None

    def fit(self, returns: pd.Series, df: pd.DataFrame, epochs: int = 100):
        """
        Fit hybrid model.

        Args:
            returns: Log returns
            df: OHLCV dataframe for feature extraction
        """
        # Step 1: Fit GARCH
        self.garch_model = fit_best_garch(returns)
        garch_vol = self.garch_model.conditional_volatility()

        # Step 2: Compute GARCH residuals
        actual_vol = realized_volatility(returns, window=22)

        # Align indices
        common_idx = garch_vol.dropna().index.intersection(actual_vol.dropna().index)
        garch_vol = garch_vol.loc[common_idx]
        actual_vol = actual_vol.loc[common_idx]

        # Residuals: what GARCH couldn't explain
        residuals = actual_vol - garch_vol

        # Step 3: Prepare features for LSTM (including GARCH output)
        features, _ = prepare_vol_features(df.loc[common_idx])
        features['garch_vol'] = garch_vol
        features['garch_residual'] = residuals

        # Target: residuals (LSTM learns to predict what GARCH misses)
        target = residuals.shift(-1).loc[features.index]

        valid_idx = features.dropna().index.intersection(target.dropna().index)
        features = features.loc[valid_idx]
        target = target.loc[valid_idx]

        # Step 4: Train LSTM on residuals
        self.lstm_model, self.scaler = train_lstm_vol(
            features, target, seq_len=self.seq_len, epochs=epochs
        )

        return self

    def forecast(self, returns: pd.Series, df: pd.DataFrame) -> float:
        """
        Forecast next-period volatility.

        Returns:
            Forecasted volatility = GARCH forecast + LSTM residual forecast
        """
        # GARCH component
        self.garch_model.fit(returns)
        garch_forecast = self.garch_model.forecast(horizon=1)[0]

        # Prepare LSTM features
        features, _ = prepare_vol_features(df)
        garch_vol = self.garch_model.conditional_volatility()
        actual_vol = realized_volatility(returns.loc[df.index], window=22)

        features['garch_vol'] = garch_vol
        features['garch_residual'] = actual_vol - garch_vol

        # Get last seq_len observations
        last_features = features.iloc[-self.seq_len:]
        X = self.scaler.transform(last_features.values)
        X = torch.FloatTensor(X).unsqueeze(0)

        # LSTM residual prediction
        self.lstm_model.eval()
        with torch.no_grad():
            residual_forecast = self.lstm_model(X).item()

        # Combined forecast
        return garch_forecast + residual_forecast


class EnsembleVolForecaster:
    """
    Ensemble of volatility models with dynamic weighting.
    """

    def __init__(self):
        self.models = {}
        self.weights = {}

    def add_model(self, name: str, model, initial_weight: float = 1.0):
        self.models[name] = model
        self.weights[name] = initial_weight

    def update_weights(self, forecasts: dict, actual: float, alpha: float = 0.1):
        """
        Update weights based on recent forecast accuracy.
        Uses exponential weighting of squared errors.
        """
        errors = {name: (forecasts[name] - actual)**2 for name in forecasts}

        # Inverse error weighting
        total_inv_error = sum(1 / (e + 1e-8) for e in errors.values())

        for name in self.weights:
            target_weight = (1 / (errors[name] + 1e-8)) / total_inv_error
            self.weights[name] = (1 - alpha) * self.weights[name] + alpha * target_weight

    def forecast(self) -> dict:
        """Get forecasts from all models."""
        forecasts = {}
        for name, model in self.models.items():
            forecasts[name] = model.forecast(horizon=1)[0] if hasattr(model, 'forecast') else model.predict()
        return forecasts

    def ensemble_forecast(self) -> float:
        """Get weighted ensemble forecast."""
        forecasts = self.forecast()
        total_weight = sum(self.weights.values())
        return sum(
            forecasts[name] * self.weights[name] / total_weight
            for name in forecasts
        )
```

---

## Regime-Switching Volatility

```python
from scipy.stats import norm
from scipy.optimize import minimize

class MarkovRegimeVolatility:
    """
    Markov Regime-Switching model for volatility.
    Captures different volatility regimes (low vol, high vol).
    """

    def __init__(self, n_regimes: int = 2):
        self.n_regimes = n_regimes
        self.means = None
        self.stds = None
        self.transition_matrix = None
        self.smoothed_probs = None

    def fit(self, returns: pd.Series, max_iter: int = 100):
        """
        Fit regime-switching model using EM algorithm.
        """
        returns = returns.dropna().values
        n = len(returns)

        # Initialize parameters
        sorted_returns = np.sort(returns)
        self.means = np.array([
            sorted_returns[:n//2].mean(),
            sorted_returns[n//2:].mean()
        ])
        self.stds = np.array([
            sorted_returns[:n//2].std(),
            sorted_returns[n//2:].std()
        ])

        # Transition matrix (rows sum to 1)
        self.transition_matrix = np.array([
            [0.95, 0.05],  # Low vol regime is persistent
            [0.10, 0.90]   # High vol regime is persistent
        ])

        for _ in range(max_iter):
            # E-step: compute filtered and smoothed probabilities
            filtered, smoothed, ll = self._filter_smooth(returns)

            # M-step: update parameters
            for j in range(self.n_regimes):
                weights = smoothed[:, j]
                self.means[j] = np.average(returns, weights=weights)
                self.stds[j] = np.sqrt(np.average(
                    (returns - self.means[j])**2, weights=weights
                ))

            # Update transition matrix
            for i in range(self.n_regimes):
                for j in range(self.n_regimes):
                    num = np.sum(filtered[:-1, i] * smoothed[1:, j])
                    denom = np.sum(filtered[:-1, i])
                    self.transition_matrix[i, j] = num / (denom + 1e-10)

            # Normalize rows
            self.transition_matrix /= self.transition_matrix.sum(axis=1, keepdims=True)

        self.smoothed_probs = smoothed
        return self

    def _filter_smooth(self, returns: np.ndarray):
        """Hamilton filter and smoother."""
        n = len(returns)

        # Emission probabilities
        emissions = np.zeros((n, self.n_regimes))
        for j in range(self.n_regimes):
            emissions[:, j] = norm.pdf(returns, self.means[j], self.stds[j])

        # Forward pass (filtering)
        filtered = np.zeros((n, self.n_regimes))
        filtered[0] = emissions[0] / emissions[0].sum()

        for t in range(1, n):
            pred = filtered[t-1] @ self.transition_matrix
            filtered[t] = pred * emissions[t]
            filtered[t] /= filtered[t].sum() + 1e-10

        # Backward pass (smoothing)
        smoothed = np.zeros((n, self.n_regimes))
        smoothed[-1] = filtered[-1]

        for t in range(n-2, -1, -1):
            for j in range(self.n_regimes):
                smoothed[t, j] = filtered[t, j] * np.sum(
                    self.transition_matrix[j] * smoothed[t+1] /
                    (filtered[t] @ self.transition_matrix + 1e-10)
                )
            smoothed[t] /= smoothed[t].sum() + 1e-10

        ll = np.sum(np.log(emissions.sum(axis=1) + 1e-10))

        return filtered, smoothed, ll

    def current_regime(self) -> int:
        """Return most likely current regime."""
        return np.argmax(self.smoothed_probs[-1])

    def forecast_vol(self, horizon: int = 1) -> float:
        """Forecast volatility accounting for regime probabilities."""
        # Current regime probabilities
        probs = self.smoothed_probs[-1]

        # Evolve probabilities through transition matrix
        for _ in range(horizon):
            probs = probs @ self.transition_matrix

        # Expected volatility
        return np.sum(probs * np.abs(self.stds)) * np.sqrt(252)
```

---

## Complete Forecasting Pipeline

```python
class VolatilityForecastingPipeline:
    """
    Complete pipeline for volatility forecasting.
    """

    def __init__(self, lookback: int = 252):
        self.lookback = lookback
        self.hybrid_model = None
        self.regime_model = None
        self.ensemble = EnsembleVolForecaster()

    def fit(self, df: pd.DataFrame):
        """
        Fit all models.

        Args:
            df: OHLCV dataframe
        """
        returns = np.log(df['close'] / df['close'].shift(1)).dropna()

        # Fit GARCH models
        garch_models = ['GARCH', 'EGARCH', 'GJR-GARCH']
        for garch_type in garch_models:
            try:
                model = GARCHForecaster(garch_type, 1, 1)
                model.fit(returns[-self.lookback:], dist='t')
                self.ensemble.add_model(garch_type, model)
            except:
                pass

        # Fit hybrid LSTM-GARCH
        self.hybrid_model = HybridLSTMGARCH()
        self.hybrid_model.fit(returns[-self.lookback:], df.iloc[-self.lookback:])

        # Fit regime-switching
        self.regime_model = MarkovRegimeVolatility(n_regimes=2)
        self.regime_model.fit(returns[-self.lookback:])

        return self

    def forecast(self, df: pd.DataFrame) -> dict:
        """
        Generate all forecasts.
        """
        returns = np.log(df['close'] / df['close'].shift(1)).dropna()

        results = {
            'garch_ensemble': self.ensemble.ensemble_forecast(),
            'hybrid_lstm_garch': self.hybrid_model.forecast(returns, df),
            'regime_switching': self.regime_model.forecast_vol(),
            'current_regime': 'high_vol' if self.regime_model.current_regime() == 1 else 'low_vol'
        }

        # Final forecast: average of models
        results['final_forecast'] = np.mean([
            results['garch_ensemble'],
            results['hybrid_lstm_garch'],
            results['regime_switching']
        ])

        return results


# Usage example
if __name__ == "__main__":
    import yfinance as yf

    # Download data
    data = yf.download('ES=F', start='2020-01-01', end='2024-01-01')
    data.columns = [c.lower() for c in data.columns]

    # Fit pipeline
    pipeline = VolatilityForecastingPipeline(lookback=252)
    pipeline.fit(data)

    # Forecast
    forecasts = pipeline.forecast(data)
    print(f"GARCH Ensemble: {forecasts['garch_ensemble']:.4f}")
    print(f"Hybrid LSTM-GARCH: {forecasts['hybrid_lstm_garch']:.4f}")
    print(f"Regime-Switching: {forecasts['regime_switching']:.4f}")
    print(f"Current Regime: {forecasts['current_regime']}")
    print(f"Final Forecast: {forecasts['final_forecast']:.4f}")
```

---

## Futures-Specific Adaptations

```python
def intraday_volatility_forecast(
    df: pd.DataFrame,
    session_hours: tuple = (9, 16),
    tz: str = 'America/Chicago'
) -> pd.DataFrame:
    """
    Intraday volatility forecasting for futures.
    Uses session-specific patterns.
    """
    df = df.copy()
    df['hour'] = df.index.hour
    df['returns'] = np.log(df['close'] / df['close'].shift(1))

    # Session volatility by hour
    hourly_vol = df.groupby('hour')['returns'].std()

    # Weight by trading activity (higher vol hours get more weight)
    vol_weights = hourly_vol / hourly_vol.sum()

    # Forecast intraday pattern
    df['intraday_vol_forecast'] = df['hour'].map(hourly_vol * np.sqrt(252 * 24))

    return df


def term_structure_volatility(
    front_month: pd.DataFrame,
    back_month: pd.DataFrame,
    calendar_spread: bool = True
) -> pd.DataFrame:
    """
    Volatility term structure analysis for futures.
    """
    result = pd.DataFrame(index=front_month.index)

    # Front and back volatility
    result['front_vol'] = realized_volatility(
        np.log(front_month['close'] / front_month['close'].shift(1)),
        window=22
    )
    result['back_vol'] = realized_volatility(
        np.log(back_month['close'] / back_month['close'].shift(1)),
        window=22
    )

    # Term structure slope
    result['vol_term_slope'] = result['back_vol'] - result['front_vol']

    if calendar_spread:
        # Calendar spread volatility (roll signal)
        spread = front_month['close'] - back_month['close']
        result['spread_vol'] = realized_volatility(
            spread.pct_change().dropna(),
            window=22
        )

    return result
```

---

## Key Insights

1. **Yang-Zhang** is the best volatility estimator when you have OHLC data
2. **GJR-GARCH** captures the leverage effect (down moves increase vol more)
3. **Hybrid models** outperform pure GARCH or pure ML - they combine best of both
4. **Regime-switching** is critical for futures - vol regimes are distinct
5. **HAR-RV** (daily/weekly/monthly) features consistently improve forecasts
6. **Ensemble with dynamic weights** adapts to changing market conditions

---

## Source Repositories

- [bitcoin_volatility_forecasting](https://github.com/chibui191/bitcoin_volatility_forecasting)
- [LSTM_GARCH](https://github.com/tlemenestrel/LSTM_GARCH)
- [arch](https://github.com/bashtage/arch)

---

*Implementation ready for ES, MES, NQ, MNQ, GC, MGC futures*
