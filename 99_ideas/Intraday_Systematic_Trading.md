# Intraday Systematic Trading

Rob Carver's framework adapted for intraday futures trading - minute bars, session management, and flat-by-EOD.

---

## Key Differences from Daily Trading

| Aspect | Daily (Carver) | Intraday (Adapted) |
|--------|----------------|-------------------|
| Bar size | Daily | 1-5 minute |
| Holding period | Weeks-months | Minutes-hours |
| Volatility calc | 35-day EWMA | Session-based, 30-60 min EWMA |
| Target risk | 25% annual | 0.5-2% per session |
| EWMAC speeds | 8/32, 16/64, 64/256 | 5/15, 10/30, 20/60 (bars) |
| Costs | Commission dominant | Spread dominant |
| Position mgmt | Continuous | Flat by EOD |
| Turnover | ~12 trades/year | 2-10 trades/session |

---

## Intraday Volatility Estimation

```python
import numpy as np
import pandas as pd
from typing import Optional, Tuple
from datetime import time, datetime

def intraday_volatility(
    price: pd.Series,
    lookback_bars: int = 60,
    min_periods: int = 20,
    annualize: bool = True,
    bars_per_session: int = 390  # 6.5 hours * 60 min for ES
) -> pd.Series:
    """
    Intraday volatility using exponential weighting.

    Key difference from daily: we care about per-session risk,
    not annual risk. Annualization factor is different.
    """
    returns = price.pct_change()

    # EWMA volatility
    vol = returns.ewm(span=lookback_bars, min_periods=min_periods).std()

    if annualize:
        # Annualize: sqrt(bars_per_session * 252)
        vol = vol * np.sqrt(bars_per_session * 252)

    return vol


def session_volatility(
    df: pd.DataFrame,
    price_col: str = 'close',
    session_col: str = 'session_date'
) -> pd.DataFrame:
    """
    Calculate volatility metrics per session.

    Returns session-level stats for calibration.
    """
    results = []

    for session, group in df.groupby(session_col):
        prices = group[price_col]
        returns = prices.pct_change().dropna()

        results.append({
            'session': session,
            'realized_vol': returns.std() * np.sqrt(len(returns)),
            'high_low_range': (prices.max() - prices.min()) / prices.iloc[0],
            'open_close_return': (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0],
            'n_bars': len(prices),
            'max_drawdown': (prices / prices.cummax() - 1).min()
        })

    return pd.DataFrame(results)


def time_of_day_volatility(
    df: pd.DataFrame,
    price_col: str = 'close',
    time_col: str = 'time'
) -> pd.DataFrame:
    """
    Volatility by time of day - critical for intraday.

    Typical pattern (U-shape):
    - High vol: 9:30-10:30 (open)
    - Low vol: 12:00-14:00 (lunch)
    - High vol: 15:00-16:00 (close)
    """
    df = df.copy()
    df['return'] = df[price_col].pct_change()
    df['hour'] = df.index.hour
    df['minute'] = df.index.minute
    df['time_bucket'] = df['hour'] + df['minute'] / 60

    # Group into 30-min buckets
    df['half_hour'] = (df['time_bucket'] * 2).astype(int) / 2

    vol_by_time = df.groupby('half_hour')['return'].agg(['std', 'mean', 'count'])
    vol_by_time.columns = ['volatility', 'avg_return', 'n_samples']

    # Normalize to show relative vol
    vol_by_time['rel_volatility'] = vol_by_time['volatility'] / vol_by_time['volatility'].mean()

    return vol_by_time


def adaptive_intraday_vol(
    price: pd.Series,
    base_lookback: int = 60,
    time_index: pd.DatetimeIndex = None,
    vol_by_time: pd.DataFrame = None
) -> pd.Series:
    """
    Time-of-day adjusted volatility estimate.

    Scale base volatility by typical vol for this time of day.
    """
    base_vol = intraday_volatility(price, lookback_bars=base_lookback, annualize=False)

    if vol_by_time is None or time_index is None:
        return base_vol

    # Get time bucket for each bar
    hours = time_index.hour + time_index.minute / 60
    half_hours = (hours * 2).astype(int) / 2

    # Map to relative volatility
    rel_vol = half_hours.map(vol_by_time['rel_volatility'].to_dict()).fillna(1.0)

    # Adjusted volatility
    adjusted_vol = base_vol * rel_vol.values

    return adjusted_vol


class IntradayVolatilityEstimator:
    """
    Complete intraday volatility estimation with multiple methods.
    """

    def __init__(
        self,
        fast_lookback: int = 20,
        slow_lookback: int = 60,
        session_lookback: int = 5,  # Sessions for session-level estimates
        use_time_adjustment: bool = True
    ):
        self.fast_lookback = fast_lookback
        self.slow_lookback = slow_lookback
        self.session_lookback = session_lookback
        self.use_time_adjustment = use_time_adjustment

        self.vol_by_time: Optional[pd.DataFrame] = None
        self.session_vol_history: list = []

    def fit_time_pattern(self, historical_df: pd.DataFrame, price_col: str = 'close'):
        """Fit time-of-day volatility pattern from historical data."""
        self.vol_by_time = time_of_day_volatility(historical_df, price_col)

    def estimate(self, price: pd.Series, timestamp: pd.Timestamp = None) -> dict:
        """
        Get current volatility estimates.

        Returns multiple estimates for robustness.
        """
        fast_vol = intraday_volatility(price, self.fast_lookback, annualize=False).iloc[-1]
        slow_vol = intraday_volatility(price, self.slow_lookback, annualize=False).iloc[-1]

        # Blend fast and slow
        blended_vol = 0.3 * fast_vol + 0.7 * slow_vol

        # Time adjustment
        if self.use_time_adjustment and self.vol_by_time is not None and timestamp:
            hour = timestamp.hour + timestamp.minute / 60
            half_hour = int(hour * 2) / 2
            rel_vol = self.vol_by_time.loc[half_hour, 'rel_volatility'] if half_hour in self.vol_by_time.index else 1.0
            adjusted_vol = blended_vol * rel_vol
        else:
            adjusted_vol = blended_vol

        return {
            'fast_vol': fast_vol,
            'slow_vol': slow_vol,
            'blended_vol': blended_vol,
            'adjusted_vol': adjusted_vol,
            'annualized_vol': adjusted_vol * np.sqrt(390 * 252)
        }
```

---

## Intraday Forecast Generation

```python
def intraday_ewmac(
    price: pd.Series,
    fast_span: int = 10,
    slow_span: int = 30,
    vol_lookback: int = 60
) -> pd.Series:
    """
    EWMAC for intraday - faster speeds than daily.

    Typical intraday speeds:
    - Ultra-fast: 3/10 (scalping)
    - Fast: 5/15 (momentum)
    - Medium: 10/30 (trend)
    - Slow: 20/60 (swing within day)
    """
    fast_ma = price.ewm(span=fast_span, min_periods=fast_span).mean()
    slow_ma = price.ewm(span=slow_span, min_periods=slow_span).mean()

    raw_forecast = fast_ma - slow_ma

    # Normalize by price volatility
    price_vol = price.diff().ewm(span=vol_lookback).std()
    forecast = raw_forecast / price_vol

    return forecast


def opening_range_breakout(
    df: pd.DataFrame,
    range_minutes: int = 30,
    price_col: str = 'close',
    high_col: str = 'high',
    low_col: str = 'low'
) -> pd.Series:
    """
    Opening Range Breakout - classic intraday strategy.

    Logic:
    - Calculate high/low of first N minutes
    - Long on break above range high
    - Short on break below range low
    """
    forecasts = []

    for date, group in df.groupby(df.index.date):
        # First N minutes
        opening = group.iloc[:range_minutes]
        rest = group.iloc[range_minutes:]

        if len(opening) < range_minutes or len(rest) == 0:
            forecasts.extend([0] * len(group))
            continue

        range_high = opening[high_col].max()
        range_low = opening[low_col].min()
        range_mid = (range_high + range_low) / 2
        range_size = range_high - range_low

        # Forecast for opening period = 0
        day_forecasts = [0] * len(opening)

        # Forecast for rest of day
        for _, row in rest.iterrows():
            price = row[price_col]

            if price > range_high:
                # Breakout long - strength based on distance
                strength = (price - range_high) / range_size
                forecast = min(strength * 10, 20)
            elif price < range_low:
                # Breakout short
                strength = (range_low - price) / range_size
                forecast = max(-strength * 10, -20)
            else:
                # Inside range - fade toward middle
                deviation = (price - range_mid) / (range_size / 2)
                forecast = -deviation * 5  # Mean reversion inside range

            day_forecasts.append(forecast)

        forecasts.extend(day_forecasts)

    return pd.Series(forecasts, index=df.index)


def vwap_reversion(
    df: pd.DataFrame,
    price_col: str = 'close',
    volume_col: str = 'volume',
    lookback: int = 60
) -> pd.Series:
    """
    VWAP mean reversion - price tends to revert to VWAP.

    Long when below VWAP, short when above.
    """
    # Session VWAP
    df = df.copy()
    df['cum_volume'] = df.groupby(df.index.date)[volume_col].cumsum()
    df['cum_pv'] = df.groupby(df.index.date).apply(
        lambda x: (x[price_col] * x[volume_col]).cumsum()
    ).values
    df['vwap'] = df['cum_pv'] / df['cum_volume']

    # Deviation from VWAP
    deviation = (df['vwap'] - df[price_col]) / df[price_col]

    # Smooth
    forecast = deviation.ewm(span=10).mean() * 100  # Scale to forecast units

    # Cap
    forecast = forecast.clip(-20, 20)

    return forecast


def session_momentum(
    df: pd.DataFrame,
    price_col: str = 'close',
    lookback_bars: int = 30
) -> pd.Series:
    """
    Session momentum - trend within the current session.

    Different from daily momentum: resets each session.
    """
    forecasts = []

    for date, group in df.groupby(df.index.date):
        prices = group[price_col]
        session_open = prices.iloc[0]

        # Calculate rolling momentum within session
        session_forecasts = []
        for i in range(len(prices)):
            if i < lookback_bars:
                # Not enough data, use session return
                ret = (prices.iloc[i] - session_open) / session_open
            else:
                # Rolling momentum
                ret = (prices.iloc[i] - prices.iloc[i - lookback_bars]) / prices.iloc[i - lookback_bars]

            # Scale to forecast
            forecast = ret * 1000  # 0.1% move = forecast of 1
            forecast = np.clip(forecast, -20, 20)
            session_forecasts.append(forecast)

        forecasts.extend(session_forecasts)

    return pd.Series(forecasts, index=df.index)


def time_of_day_filter(
    forecast: pd.Series,
    timestamps: pd.DatetimeIndex,
    active_hours: list = [(9, 30, 11, 30), (14, 0, 15, 45)]  # (start_h, start_m, end_h, end_m)
) -> pd.Series:
    """
    Zero out forecasts outside active trading hours.

    Avoids lunch doldrums and overnight.
    """
    filtered = forecast.copy()

    for i, ts in enumerate(timestamps):
        is_active = False
        for start_h, start_m, end_h, end_m in active_hours:
            start = time(start_h, start_m)
            end = time(end_h, end_m)
            if start <= ts.time() <= end:
                is_active = True
                break

        if not is_active:
            filtered.iloc[i] = 0

    return filtered


# Pre-calculated scalars for intraday EWMAC (1-minute bars)
INTRADAY_EWMAC_SCALARS = {
    (3, 10): 15.0,
    (5, 15): 12.0,
    (10, 30): 8.5,
    (15, 45): 6.5,
    (20, 60): 5.0,
    (30, 90): 4.0,
}


def scale_intraday_forecast(
    raw_forecast: pd.Series,
    rule: str,
    params: tuple
) -> pd.Series:
    """Apply pre-calculated scalar to intraday forecast."""
    if rule == 'ewmac' and params in INTRADAY_EWMAC_SCALARS:
        scalar = INTRADAY_EWMAC_SCALARS[params]
    else:
        # Calculate from data
        scalar = 10.0 / raw_forecast.abs().mean()

    scaled = raw_forecast * scalar
    return scaled.clip(-20, 20)
```

---

## Intraday Position Sizing

```python
def intraday_position(
    forecast: float,
    capital: float,
    session_vol: float,  # Expected session volatility (% of price)
    price: float,
    multiplier: float,
    session_risk_target: float = 0.01,  # 1% risk per session
    avg_forecast: float = 10.0
) -> float:
    """
    Position sizing for intraday trading.

    Key difference: target risk is per SESSION, not annual.

    Position = (Capital * SessionRisk * Forecast) / (AvgForecast * SessionVol * Price * Mult)
    """
    if session_vol <= 0 or price <= 0:
        return 0.0

    numerator = capital * session_risk_target * forecast
    denominator = avg_forecast * session_vol * price * multiplier

    position = numerator / denominator

    return position


def kelly_intraday_position(
    forecast: float,
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    capital: float,
    price: float,
    multiplier: float,
    kelly_fraction: float = 0.25  # Quarter Kelly for safety
) -> float:
    """
    Kelly criterion position sizing for intraday.

    More aggressive than Carver's approach but with reduced fraction.
    """
    # Kelly formula
    # f = (p * b - q) / b
    # where p = win rate, q = 1-p, b = win/loss ratio

    if avg_loss == 0:
        return 0

    win_loss_ratio = avg_win / avg_loss
    q = 1 - win_rate

    kelly_f = (win_rate * win_loss_ratio - q) / win_loss_ratio

    if kelly_f <= 0:
        return 0  # Negative edge

    # Apply fraction and forecast scaling
    position_fraction = kelly_f * kelly_fraction * (forecast / 10.0)

    # Convert to contracts
    contract_value = price * multiplier
    position = (capital * position_fraction) / contract_value

    return position


class IntradayPositionSizer:
    """
    Complete intraday position sizing with multiple methods.
    """

    def __init__(
        self,
        capital: float,
        session_risk_target: float = 0.01,
        max_position: int = 10,
        min_position: int = 1
    ):
        self.capital = capital
        self.session_risk_target = session_risk_target
        self.max_position = max_position
        self.min_position = min_position

    def calculate(
        self,
        forecast: float,
        price: float,
        multiplier: float,
        session_vol: float,
        method: str = 'carver'
    ) -> int:
        """Calculate position size."""

        if method == 'carver':
            raw_position = intraday_position(
                forecast=forecast,
                capital=self.capital,
                session_vol=session_vol,
                price=price,
                multiplier=multiplier,
                session_risk_target=self.session_risk_target
            )
        elif method == 'fixed_risk':
            # Fixed dollar risk per trade
            risk_per_trade = self.capital * self.session_risk_target * 0.5
            stop_distance = session_vol * price * 2  # 2 sigma stop
            raw_position = risk_per_trade / (stop_distance * multiplier)
        else:
            raw_position = forecast / 10.0  # Simple scaling

        # Apply limits
        position = int(round(raw_position))
        position = max(-self.max_position, min(self.max_position, position))

        # Minimum position filter
        if 0 < abs(position) < self.min_position:
            position = 0

        return position

    def scale_for_time_of_day(
        self,
        position: int,
        timestamp: pd.Timestamp,
        vol_by_time: pd.DataFrame
    ) -> int:
        """
        Reduce position during high-vol periods.

        Rationale: Same dollar risk = smaller position when vol is high.
        """
        hour = timestamp.hour + timestamp.minute / 60
        half_hour = int(hour * 2) / 2

        if half_hour in vol_by_time.index:
            rel_vol = vol_by_time.loc[half_hour, 'rel_volatility']
            # Inverse scaling: high vol = smaller position
            scale_factor = 1.0 / rel_vol
            position = int(round(position * scale_factor))

        return position
```

---

## Session Management

```python
from dataclasses import dataclass
from enum import Enum

class SessionPhase(Enum):
    PRE_MARKET = "pre_market"
    OPENING = "opening"       # First 30 min
    MORNING = "morning"       # 10:00 - 12:00
    LUNCH = "lunch"           # 12:00 - 14:00
    AFTERNOON = "afternoon"   # 14:00 - 15:30
    CLOSING = "closing"       # Last 30 min
    POST_MARKET = "post_market"


@dataclass
class SessionConfig:
    """Configuration for a trading session."""
    market_open: time = time(9, 30)
    market_close: time = time(16, 0)
    opening_duration: int = 30  # minutes
    closing_duration: int = 30  # minutes
    lunch_start: time = time(12, 0)
    lunch_end: time = time(14, 0)
    flatten_time: time = time(15, 45)  # When to start flattening
    hard_flatten_time: time = time(15, 55)  # Must be flat by this time


class SessionManager:
    """
    Manage intraday session lifecycle.
    """

    def __init__(self, config: SessionConfig = None):
        self.config = config or SessionConfig()
        self.session_pnl: float = 0
        self.session_trades: int = 0
        self.session_high_water: float = 0
        self.session_drawdown: float = 0

    def get_phase(self, timestamp: pd.Timestamp) -> SessionPhase:
        """Determine current session phase."""
        t = timestamp.time()
        cfg = self.config

        if t < cfg.market_open:
            return SessionPhase.PRE_MARKET

        opening_end = (datetime.combine(datetime.today(), cfg.market_open) +
                      pd.Timedelta(minutes=cfg.opening_duration)).time()
        if t < opening_end:
            return SessionPhase.OPENING

        if t < cfg.lunch_start:
            return SessionPhase.MORNING

        if t < cfg.lunch_end:
            return SessionPhase.LUNCH

        closing_start = (datetime.combine(datetime.today(), cfg.market_close) -
                        pd.Timedelta(minutes=cfg.closing_duration)).time()
        if t < closing_start:
            return SessionPhase.AFTERNOON

        if t < cfg.market_close:
            return SessionPhase.CLOSING

        return SessionPhase.POST_MARKET

    def should_trade(self, timestamp: pd.Timestamp, forecast: float) -> bool:
        """
        Determine if we should take a new position.

        Filters:
        - No new positions during lunch
        - No new positions in last 15 min
        - Reduced trading in opening (higher threshold)
        """
        phase = self.get_phase(timestamp)

        # Hard no-trade periods
        if phase in [SessionPhase.PRE_MARKET, SessionPhase.POST_MARKET]:
            return False

        if timestamp.time() >= self.config.flatten_time:
            return False  # Only flatten, no new trades

        # Lunch filter - only strong signals
        if phase == SessionPhase.LUNCH:
            return abs(forecast) >= 15  # Higher threshold

        # Opening filter - higher threshold
        if phase == SessionPhase.OPENING:
            return abs(forecast) >= 12

        # Normal trading
        return abs(forecast) >= 10

    def should_flatten(self, timestamp: pd.Timestamp) -> bool:
        """Check if we should flatten position."""
        return timestamp.time() >= self.config.flatten_time

    def must_flatten(self, timestamp: pd.Timestamp) -> bool:
        """Check if we MUST be flat (hard deadline)."""
        return timestamp.time() >= self.config.hard_flatten_time

    def update_pnl(self, pnl_change: float):
        """Update session P&L tracking."""
        self.session_pnl += pnl_change
        self.session_high_water = max(self.session_high_water, self.session_pnl)
        self.session_drawdown = self.session_high_water - self.session_pnl

    def reset_session(self):
        """Reset for new session."""
        self.session_pnl = 0
        self.session_trades = 0
        self.session_high_water = 0
        self.session_drawdown = 0


class IntradayRiskManager:
    """
    Intraday-specific risk management.
    """

    def __init__(
        self,
        max_session_loss: float = 0.02,  # 2% max daily loss
        max_drawdown: float = 0.015,      # 1.5% max drawdown before stopping
        max_trades: int = 20,             # Max trades per session
        capital: float = 100000
    ):
        self.max_session_loss = max_session_loss
        self.max_drawdown = max_drawdown
        self.max_trades = max_trades
        self.capital = capital

        self.session_manager = SessionManager()

    def can_trade(self, timestamp: pd.Timestamp) -> Tuple[bool, str]:
        """Check if trading is allowed."""
        sm = self.session_manager

        # Session loss limit
        if sm.session_pnl < -self.max_session_loss * self.capital:
            return False, "Session loss limit reached"

        # Drawdown limit
        if sm.session_drawdown > self.max_drawdown * self.capital:
            return False, "Drawdown limit reached"

        # Trade count limit
        if sm.session_trades >= self.max_trades:
            return False, "Max trades reached"

        # Time-based
        if sm.must_flatten(timestamp):
            return False, "Must be flat - end of session"

        return True, "OK"

    def position_scale_factor(self) -> float:
        """
        Scale position size based on session performance.

        Reduce size after losses, increase slightly after wins.
        """
        pnl_pct = self.session_manager.session_pnl / self.capital

        if pnl_pct < -0.01:
            return 0.5  # Half size after 1% loss
        elif pnl_pct < -0.005:
            return 0.75
        elif pnl_pct > 0.01:
            return 1.1  # Slight increase after good session

        return 1.0
```

---

## Intraday Cost Model

```python
def intraday_cost_model(
    spread_ticks: float = 1.0,
    tick_value: float = 12.50,  # ES
    commission: float = 2.50,   # Per contract round trip
    slippage_ticks: float = 0.5
) -> dict:
    """
    Intraday cost components.

    For intraday, spread is dominant cost (not commission).
    """
    half_spread_cost = (spread_ticks / 2) * tick_value
    slippage_cost = slippage_ticks * tick_value

    # Total round-trip cost
    total_rt_cost = 2 * half_spread_cost + slippage_cost + commission

    return {
        'half_spread': half_spread_cost,
        'slippage': slippage_cost,
        'commission': commission,
        'total_round_trip': total_rt_cost,
        'per_side': total_rt_cost / 2
    }


def breakeven_move(
    costs: dict,
    tick_value: float = 12.50
) -> float:
    """
    Calculate breakeven move in ticks.

    You need price to move this much just to cover costs.
    """
    return costs['total_round_trip'] / tick_value


def cost_adjusted_forecast(
    forecast: float,
    expected_holding_bars: int,
    bar_volatility: float,  # Expected move per bar in ticks
    costs: dict,
    tick_value: float = 12.50
) -> float:
    """
    Reduce forecast based on trading costs.

    If costs eat most of expected profit, don't trade.
    """
    # Expected move over holding period
    expected_move_ticks = bar_volatility * np.sqrt(expected_holding_bars)
    expected_profit_per_contract = expected_move_ticks * tick_value * (forecast / 10.0)

    # Net after costs
    net_expected = expected_profit_per_contract - costs['total_round_trip']

    if net_expected <= 0:
        return 0  # Costs exceed expected profit

    # Scale forecast by profit retention ratio
    retention_ratio = net_expected / expected_profit_per_contract
    adjusted_forecast = forecast * retention_ratio

    return adjusted_forecast


class IntradayCostTracker:
    """Track and analyze trading costs."""

    def __init__(self, tick_value: float = 12.50):
        self.tick_value = tick_value
        self.trades: list = []

    def record_trade(
        self,
        entry_price: float,
        exit_price: float,
        contracts: int,
        commission: float
    ):
        """Record a completed trade."""
        gross_pnl = (exit_price - entry_price) * contracts * self.tick_value

        # Estimate slippage (difference from expected fill)
        # This requires comparing to mid-price at time of execution

        self.trades.append({
            'gross_pnl': gross_pnl,
            'commission': commission,
            'net_pnl': gross_pnl - commission,
            'contracts': contracts
        })

    def cost_analysis(self) -> dict:
        """Analyze costs as percentage of gross."""
        if not self.trades:
            return {}

        total_gross = sum(abs(t['gross_pnl']) for t in self.trades)
        total_commission = sum(t['commission'] for t in self.trades)
        total_net = sum(t['net_pnl'] for t in self.trades)

        return {
            'total_gross': total_gross,
            'total_commission': total_commission,
            'total_net': total_net,
            'cost_ratio': total_commission / total_gross if total_gross > 0 else 0,
            'avg_cost_per_trade': total_commission / len(self.trades)
        }
```

---

## Complete Intraday System

```python
class IntradaySystem:
    """
    Complete intraday systematic trading system.

    Adapts Carver's framework for intraday futures.
    """

    def __init__(
        self,
        capital: float,
        instrument: str,
        price_data: pd.DataFrame,
        multiplier: float,
        tick_size: float = 0.25,
        tick_value: float = 12.50,
        session_risk: float = 0.01
    ):
        self.capital = capital
        self.instrument = instrument
        self.data = price_data
        self.multiplier = multiplier
        self.tick_size = tick_size
        self.tick_value = tick_value

        # Components
        self.vol_estimator = IntradayVolatilityEstimator()
        self.position_sizer = IntradayPositionSizer(capital, session_risk)
        self.session_mgr = SessionManager()
        self.risk_mgr = IntradayRiskManager(capital=capital)
        self.costs = intraday_cost_model(tick_value=tick_value)

        # State
        self.position = 0
        self.entry_price = 0
        self.forecasts: dict = {}

    def generate_forecasts(self, current_idx: int) -> dict:
        """Generate all forecasts for current bar."""
        lookback = min(current_idx, 200)
        price = self.data['close'].iloc[current_idx - lookback:current_idx + 1]

        forecasts = {}

        # EWMAC variants
        for fast, slow in [(5, 15), (10, 30), (20, 60)]:
            raw = intraday_ewmac(price, fast, slow)
            scaled = scale_intraday_forecast(raw, 'ewmac', (fast, slow))
            forecasts[f'ewmac_{fast}_{slow}'] = scaled.iloc[-1]

        # VWAP reversion (if volume available)
        if 'volume' in self.data.columns:
            df_slice = self.data.iloc[current_idx - lookback:current_idx + 1]
            vwap = vwap_reversion(df_slice)
            forecasts['vwap_reversion'] = vwap.iloc[-1]

        # Session momentum
        df_slice = self.data.iloc[current_idx - lookback:current_idx + 1]
        mom = session_momentum(df_slice)
        forecasts['session_momentum'] = mom.iloc[-1]

        return forecasts

    def combine_forecasts(self, forecasts: dict) -> float:
        """Combine forecasts with equal weights."""
        if not forecasts:
            return 0

        values = [v for v in forecasts.values() if not np.isnan(v)]
        if not values:
            return 0

        combined = np.mean(values)

        # Apply FDM (simplified)
        n_forecasts = len(values)
        fdm = min(1.0 + 0.1 * (n_forecasts - 1), 1.5)

        combined *= fdm

        return np.clip(combined, -20, 20)

    def on_bar(self, idx: int) -> dict:
        """
        Process one bar.

        Returns trade signal if any.
        """
        timestamp = self.data.index[idx]
        current_price = self.data['close'].iloc[idx]

        # Check risk limits
        can_trade, reason = self.risk_mgr.can_trade(timestamp)

        # Must flatten check
        if self.session_mgr.must_flatten(timestamp) and self.position != 0:
            return {
                'action': 'FLATTEN',
                'position_change': -self.position,
                'reason': 'End of session'
            }

        if not can_trade:
            return {'action': 'HOLD', 'reason': reason}

        # Generate forecasts
        self.forecasts = self.generate_forecasts(idx)
        combined_forecast = self.combine_forecasts(self.forecasts)

        # Cost adjustment
        vol_estimate = self.vol_estimator.estimate(
            self.data['close'].iloc[:idx + 1],
            timestamp
        )
        adjusted_forecast = cost_adjusted_forecast(
            combined_forecast,
            expected_holding_bars=30,
            bar_volatility=vol_estimate['fast_vol'] / self.tick_size,
            costs=self.costs,
            tick_value=self.tick_value
        )

        # Time filter
        if not self.session_mgr.should_trade(timestamp, adjusted_forecast):
            adjusted_forecast = 0

        # Position sizing
        target_position = self.position_sizer.calculate(
            forecast=adjusted_forecast,
            price=current_price,
            multiplier=self.multiplier,
            session_vol=vol_estimate['blended_vol']
        )

        # Risk scaling
        target_position = int(target_position * self.risk_mgr.position_scale_factor())

        # Determine action
        position_change = target_position - self.position

        if abs(position_change) >= 1:
            self.position = target_position
            self.session_mgr.session_trades += 1

            return {
                'action': 'TRADE',
                'position_change': position_change,
                'new_position': target_position,
                'forecast': combined_forecast,
                'adjusted_forecast': adjusted_forecast,
                'price': current_price
            }

        return {'action': 'HOLD', 'forecast': combined_forecast}

    def run_session(self, session_data: pd.DataFrame) -> pd.DataFrame:
        """
        Run system for one session.
        """
        self.data = session_data
        self.position = 0
        self.session_mgr.reset_session()

        results = []

        for idx in range(60, len(session_data)):  # Start after warmup
            signal = self.on_bar(idx)
            signal['timestamp'] = session_data.index[idx]
            signal['price'] = session_data['close'].iloc[idx]
            results.append(signal)

        return pd.DataFrame(results)


# Usage example
if __name__ == "__main__":
    # Simulate with synthetic minute data
    np.random.seed(42)
    n_bars = 390  # One session

    # Generate realistic intraday price
    price = 5000.0
    prices = [price]

    for i in range(n_bars - 1):
        # U-shaped volatility
        hour = 9.5 + i / 60
        if hour < 10.5 or hour > 15:
            vol = 0.0003
        elif 12 < hour < 14:
            vol = 0.0001
        else:
            vol = 0.0002

        price *= (1 + np.random.randn() * vol)
        prices.append(price)

    # Create DataFrame
    idx = pd.date_range('2024-01-15 09:30', periods=n_bars, freq='1min')
    df = pd.DataFrame({
        'open': prices,
        'high': [p * 1.0001 for p in prices],
        'low': [p * 0.9999 for p in prices],
        'close': prices,
        'volume': np.random.randint(100, 1000, n_bars)
    }, index=idx)

    # Run system
    system = IntradaySystem(
        capital=100000,
        instrument='ES',
        price_data=df,
        multiplier=50,
        tick_size=0.25,
        tick_value=12.50
    )

    results = system.run_session(df)

    trades = results[results['action'] == 'TRADE']
    print(f"\nSession Summary:")
    print(f"Total signals: {len(results)}")
    print(f"Trades executed: {len(trades)}")

    if len(trades) > 0:
        print(f"\nTrades:")
        for _, trade in trades.iterrows():
            print(f"  {trade['timestamp'].time()}: {trade['position_change']:+d} @ {trade['price']:.2f} (forecast: {trade['forecast']:.1f})")
```

---

## Key Adaptations for Intraday

| Carver (Daily) | Intraday Adaptation |
|----------------|---------------------|
| 35-day vol EWMA | 30-60 bar vol EWMA |
| EWMAC 8/32 | EWMAC 5/15 or 10/30 |
| 25% annual risk target | 0.5-2% session risk target |
| 10% buffer | 5% buffer or no buffer |
| Trade any time | Time-of-day filters |
| Hold overnight | Flat by EOD |
| Commission focus | Spread focus |
| FDM ~1.2-1.5 | FDM ~1.1-1.3 (more correlated) |

---

## Key Insights for Intraday

1. **Time-of-day matters enormously** - vol is U-shaped, avoid lunch
2. **Costs dominate** - spread is 10x more important than commission
3. **Faster signals needed** - daily EWMAC too slow, use minute-bar variants
4. **Session risk, not annual** - think in terms of daily loss limits
5. **Flat by EOD** - overnight risk is different beast, avoid it
6. **Fewer instruments** - focus on liquid markets (ES, NQ, CL)
7. **Queue position** - if market making, don't cancel orders frivolously
8. **Opening range is tradeable** - specific intraday setups work

---

*Implementation ready for ES, MES, NQ, MNQ intraday trading*
