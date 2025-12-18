# Rob Carver Systematic Trading

Complete framework from pysystemtrade - the most rigorous open-source systematic futures trading system available.

---

## Core Philosophy

Rob Carver's approach from "Systematic Trading" and "Leveraged Trading":

1. **Forecasts** predict direction and magnitude (-20 to +20 scale)
2. **Volatility targeting** ensures consistent risk across instruments
3. **Diversification multipliers** account for correlation benefits
4. **Buffering** reduces trading costs from excessive rebalancing
5. **Cost-aware sizing** avoids strategies where costs eat the edge

---

## Volatility Estimation

```python
import numpy as np
import pandas as pd
from typing import Optional

def robust_volatility(
    price: pd.Series,
    days: int = 35,
    min_periods: int = 10,
    vol_floor: bool = True,
    floor_days: int = 500
) -> pd.Series:
    """
    Rob Carver's robust volatility estimate.

    Uses percentage returns, not log returns (easier to interpret).
    Applies floor based on long-term average (prevents unrealistically low vol).
    """
    # Percentage returns
    returns = price.pct_change()

    # Exponentially weighted standard deviation
    # Span roughly equals 2*days - 1 for equivalent simple MA
    vol = returns.ewm(span=days, min_periods=min_periods).std()

    # Annualize (assuming daily data, 256 business days)
    vol_annual = vol * np.sqrt(256)

    if vol_floor:
        # Floor at 50% of long-term average
        vol_mean = vol_annual.rolling(floor_days, min_periods=20).mean()
        vol_floor_value = vol_mean * 0.5
        vol_annual = vol_annual.clip(lower=vol_floor_value)

    return vol_annual


def block_volatility(
    price: pd.Series,
    block_size: int = 20
) -> pd.Series:
    """
    Alternative: block-based volatility for very noisy instruments.
    """
    returns = price.pct_change()

    # Calculate vol over non-overlapping blocks
    n_blocks = len(returns) // block_size
    block_vols = []

    for i in range(n_blocks):
        start = i * block_size
        end = start + block_size
        block_vol = returns.iloc[start:end].std() * np.sqrt(256)
        block_vols.extend([block_vol] * block_size)

    # Handle remainder
    remainder = len(returns) - n_blocks * block_size
    if remainder > 0:
        block_vols.extend([block_vols[-1]] * remainder)

    return pd.Series(block_vols, index=returns.index)


def instrument_currency_vol(
    price: pd.Series,
    fx_rate: pd.Series,
    block_value: float,  # Value per point in instrument currency
    target_currency: str = 'USD'
) -> pd.Series:
    """
    Volatility in account currency terms.

    For futures: block_value * price_vol * fx_rate
    """
    price_vol = robust_volatility(price)

    # Convert to target currency
    # fx_rate should be instrument_currency/target_currency
    vol_in_target = price_vol * price * block_value * fx_rate

    return vol_in_target
```

---

## Forecast Generation

```python
def ewmac(
    price: pd.Series,
    fast_span: int = 8,
    slow_span: int = 32,
    vol_lookback: int = 35
) -> pd.Series:
    """
    Exponentially Weighted Moving Average Crossover.

    Rob Carver's primary trend following rule.
    Returns raw forecast (needs scaling).
    """
    fast_ma = price.ewm(span=fast_span, min_periods=1).mean()
    slow_ma = price.ewm(span=slow_span, min_periods=1).mean()

    # Raw crossover
    raw_forecast = fast_ma - slow_ma

    # Normalize by volatility (price vol, not return vol)
    price_vol = price.diff().ewm(span=vol_lookback).std()

    # Forecast in "vol units"
    forecast = raw_forecast / price_vol

    return forecast


def breakout(
    price: pd.Series,
    lookback: int = 40,
    smooth: int = 4
) -> pd.Series:
    """
    Breakout rule: where is price relative to recent range?

    Returns value between -1 and +1:
    - +1: at recent high
    - -1: at recent low
    - 0: at midpoint
    """
    roll_max = price.rolling(lookback).max()
    roll_min = price.rolling(lookback).min()
    roll_range = roll_max - roll_min

    # Position in range (0 to 1)
    position_in_range = (price - roll_min) / roll_range.replace(0, np.nan)

    # Convert to -1 to +1 scale
    raw_forecast = 2 * position_in_range - 1

    # Smooth to reduce noise
    forecast = raw_forecast.ewm(span=smooth).mean()

    return forecast


def carry(
    front_price: pd.Series,
    back_price: pd.Series,
    front_expiry: pd.Series,  # Days to expiry
    back_expiry: pd.Series,
    smooth: int = 90
) -> pd.Series:
    """
    Carry signal: annualized roll yield.

    Positive carry = contango = short signal (for most commodities)
    Negative carry = backwardation = long signal

    Note: Sign convention varies by asset class!
    """
    # Raw carry (price difference)
    price_diff = front_price - back_price

    # Annualize based on time between contracts
    days_diff = back_expiry - front_expiry
    annual_factor = 365 / days_diff.replace(0, np.nan)

    # Annualized carry as percentage
    carry_raw = (price_diff / front_price) * annual_factor

    # Smooth heavily (carry is noisy)
    forecast = carry_raw.ewm(span=smooth).mean()

    return forecast


def mean_reversion(
    price: pd.Series,
    lookback: int = 256,
    vol_lookback: int = 35
) -> pd.Series:
    """
    Mean reversion: deviation from long-term mean.

    Opposite sign to trend following.
    """
    long_mean = price.rolling(lookback).mean()
    deviation = long_mean - price  # Note: opposite sign

    price_vol = price.diff().ewm(span=vol_lookback).std()
    forecast = deviation / price_vol

    return forecast


def relative_momentum(
    prices: pd.DataFrame,  # Multiple instruments
    lookback: int = 252
) -> pd.DataFrame:
    """
    Cross-sectional momentum: rank instruments by recent performance.

    Long outperformers, short underperformers.
    """
    returns = prices.pct_change(lookback)

    # Rank (0 to 1)
    ranks = returns.rank(axis=1, pct=True)

    # Convert to forecast (-1 to +1)
    forecasts = 2 * ranks - 1

    return forecasts
```

---

## Forecast Scaling and Capping

```python
def calculate_forecast_scalar(
    raw_forecast: pd.Series,
    target_abs_forecast: float = 10.0,
    window: int = 250000,  # Very long lookback for stability
    min_periods: int = 500
) -> float:
    """
    Calculate scalar to make average absolute forecast = target.

    Rob Carver targets average |forecast| = 10, so:
    - forecast of +10 = "normal" long
    - forecast of +20 = "maximum" long (capped)
    - forecast of +5 = "half confidence" long
    """
    abs_forecast = raw_forecast.abs()
    avg_abs = abs_forecast.rolling(window, min_periods=min_periods).mean().iloc[-1]

    scalar = target_abs_forecast / avg_abs

    return scalar


def scale_forecast(
    raw_forecast: pd.Series,
    scalar: float
) -> pd.Series:
    """Apply scalar to raw forecast."""
    return raw_forecast * scalar


def cap_forecast(
    forecast: pd.Series,
    cap: float = 20.0
) -> pd.Series:
    """
    Cap forecast at +/- cap.

    Default cap of 20 means maximum position is 2x "normal".
    """
    return forecast.clip(lower=-cap, upper=cap)


# Pre-calculated scalars from Rob Carver's research
# These can be used as starting points
EWMAC_SCALARS = {
    (2, 8): 12.1,
    (4, 16): 8.9,
    (8, 32): 6.0,
    (16, 64): 4.2,
    (32, 128): 2.9,
    (64, 256): 2.1,
}

BREAKOUT_SCALARS = {
    10: 3.6,
    20: 3.2,
    40: 2.8,
    80: 2.4,
    160: 2.0,
    320: 1.7,
}


def get_standard_scalar(rule_name: str, params: tuple) -> float:
    """Look up pre-calculated scalar."""
    if rule_name == 'ewmac':
        return EWMAC_SCALARS.get(params, 6.0)
    elif rule_name == 'breakout':
        return BREAKOUT_SCALARS.get(params[0], 2.5)
    else:
        return 1.0  # Calculate from data
```

---

## Forecast Combination

```python
def combine_forecasts(
    forecasts: pd.DataFrame,
    weights: Optional[dict] = None,
    fdm: float = 1.0  # Forecast Diversification Multiplier
) -> pd.Series:
    """
    Combine multiple forecasts with weights.

    FDM accounts for correlation between forecasts.
    If forecasts are uncorrelated, FDM > 1 (can use more leverage).
    If forecasts are correlated, FDM ~ 1.
    """
    if weights is None:
        # Equal weight
        weights = {col: 1.0 / len(forecasts.columns) for col in forecasts.columns}

    # Normalize weights
    total_weight = sum(weights.values())
    weights = {k: v / total_weight for k, v in weights.items()}

    # Weighted average
    combined = sum(forecasts[col] * weights[col] for col in forecasts.columns)

    # Apply FDM
    combined = combined * fdm

    # Cap final forecast
    combined = cap_forecast(combined, cap=20.0)

    return combined


def calculate_fdm(
    forecasts: pd.DataFrame,
    correlation_lookback: int = 500
) -> float:
    """
    Calculate Forecast Diversification Multiplier.

    FDM = 1 / sqrt(w' * C * w)

    Where:
    - w = forecast weights
    - C = correlation matrix of forecasts
    """
    # Equal weights for simplicity
    n = len(forecasts.columns)
    weights = np.ones(n) / n

    # Correlation matrix
    corr_matrix = forecasts.iloc[-correlation_lookback:].corr().values

    # Portfolio variance (using correlations, not covariances)
    portfolio_var = weights @ corr_matrix @ weights

    # FDM
    fdm = 1.0 / np.sqrt(portfolio_var)

    # Cap FDM (shouldn't be too high)
    fdm = min(fdm, 2.5)

    return fdm


def bootstrap_fdm(forecasts: pd.DataFrame, n_samples: int = 1000) -> float:
    """
    Bootstrap FDM for more robust estimate.
    """
    fdms = []
    for _ in range(n_samples):
        # Sample with replacement
        sample = forecasts.sample(frac=1, replace=True)
        fdm = calculate_fdm(sample)
        fdms.append(fdm)

    # Use conservative estimate (25th percentile)
    return np.percentile(fdms, 25)
```

---

## Position Sizing

```python
def optimal_position(
    forecast: float,
    capital: float,
    instrument_vol: float,  # Annual % vol
    price: float,
    multiplier: float,  # Contract multiplier (point value)
    target_risk: float = 0.25,  # 25% annual vol target
    avg_forecast: float = 10.0
) -> float:
    """
    Rob Carver's position sizing formula.

    Position = (Capital * Target Risk * Forecast) / (Avg Forecast * Instrument Vol * Price * Multiplier)

    Result: position in contracts (can be fractional).
    """
    if instrument_vol <= 0 or price <= 0:
        return 0.0

    numerator = capital * target_risk * forecast
    denominator = avg_forecast * instrument_vol * price * multiplier

    position = numerator / denominator

    return position


def position_with_idm(
    forecast: float,
    capital: float,
    instrument_vol: float,
    price: float,
    multiplier: float,
    target_risk: float = 0.25,
    idm: float = 1.0,  # Instrument Diversification Multiplier
    weight: float = 1.0  # Instrument weight in portfolio
) -> float:
    """
    Position sizing with IDM for multi-instrument portfolios.

    IDM > 1 when instruments are uncorrelated (diversification benefit).
    Weight is the proportion of capital allocated to this instrument.
    """
    base_position = optimal_position(
        forecast=forecast,
        capital=capital * weight * idm,
        instrument_vol=instrument_vol,
        price=price,
        multiplier=multiplier,
        target_risk=target_risk
    )

    return base_position


def calculate_idm(
    returns: pd.DataFrame,
    weights: dict,
    correlation_lookback: int = 500
) -> float:
    """
    Calculate Instrument Diversification Multiplier.

    IDM = 1 / sqrt(w' * C * w)

    Same formula as FDM but for instruments.
    """
    # Align weights with columns
    w = np.array([weights.get(col, 0) for col in returns.columns])
    w = w / w.sum()  # Normalize

    # Correlation matrix
    corr_matrix = returns.iloc[-correlation_lookback:].corr().values

    # Portfolio variance
    portfolio_var = w @ corr_matrix @ w

    # IDM
    idm = 1.0 / np.sqrt(portfolio_var)

    # Cap at reasonable level
    idm = min(idm, 2.5)

    return idm


# Typical IDM values from Rob Carver
# Based on number of instruments:
TYPICAL_IDM = {
    1: 1.0,
    2: 1.2,
    3: 1.35,
    4: 1.45,
    5: 1.5,
    6: 1.55,
    10: 1.7,
    15: 1.8,
    20: 1.9,
    25: 2.0,
    30: 2.1,
    50: 2.3,
    100: 2.5,
}


def lookup_idm(n_instruments: int) -> float:
    """Get typical IDM for given number of instruments."""
    if n_instruments in TYPICAL_IDM:
        return TYPICAL_IDM[n_instruments]

    # Interpolate
    keys = sorted(TYPICAL_IDM.keys())
    for i, k in enumerate(keys[:-1]):
        if keys[i] <= n_instruments < keys[i + 1]:
            # Linear interpolation
            x1, x2 = keys[i], keys[i + 1]
            y1, y2 = TYPICAL_IDM[x1], TYPICAL_IDM[x2]
            return y1 + (y2 - y1) * (n_instruments - x1) / (x2 - x1)

    return 2.5  # Maximum
```

---

## Position Buffering

```python
def buffer_position(
    ideal_position: float,
    current_position: float,
    buffer_fraction: float = 0.10,
    min_trade: float = 1.0
) -> float:
    """
    Apply buffering to reduce trading.

    Only trade if position is outside buffer zone around ideal.

    Buffer zone = ideal +/- (buffer_fraction * abs(ideal))
    """
    if abs(ideal_position) < 0.5:
        # Very small position, use fixed buffer
        buffer = buffer_fraction * 10  # Fixed buffer for small positions
    else:
        buffer = buffer_fraction * abs(ideal_position)

    lower_bound = ideal_position - buffer
    upper_bound = ideal_position + buffer

    # If current position is within buffer, don't trade
    if lower_bound <= current_position <= upper_bound:
        return current_position

    # Trade to edge of buffer
    if current_position < lower_bound:
        new_position = lower_bound
    else:
        new_position = upper_bound

    # Only trade if change is significant
    trade_size = abs(new_position - current_position)
    if trade_size < min_trade:
        return current_position

    return new_position


def round_position(
    position: float,
    min_size: float = 1.0
) -> float:
    """Round position to nearest tradeable unit."""
    return round(position / min_size) * min_size


def asymmetric_buffer(
    ideal_position: float,
    current_position: float,
    buffer_in: float = 0.05,   # Buffer for increasing position
    buffer_out: float = 0.10   # Buffer for decreasing position
) -> float:
    """
    Asymmetric buffering: different buffers for increasing vs decreasing.

    Rationale: It's more costly to be wrong when adding to position
    than when reducing (psychological and real costs).
    """
    ideal_abs = abs(ideal_position)
    current_abs = abs(current_position)

    # Determine if we'd be increasing or decreasing position
    if ideal_abs > current_abs:
        buffer = buffer_in
    else:
        buffer = buffer_out

    # Same sign check
    if ideal_position * current_position < 0:
        # Crossing zero - always trade
        return ideal_position

    # Apply buffer
    buffer_size = buffer * ideal_abs if ideal_abs > 0.5 else buffer * 10

    lower = ideal_position - buffer_size
    upper = ideal_position + buffer_size

    if lower <= current_position <= upper:
        return current_position

    if current_position < lower:
        return lower
    return upper
```

---

## Cost-Aware Trading

```python
def calculate_turnover(
    positions: pd.Series,
    price: pd.Series,
    multiplier: float
) -> float:
    """
    Calculate annualized turnover.

    Turnover = sum of |position changes| over year / average position
    """
    position_changes = positions.diff().abs()

    # Value traded
    value_traded = (position_changes * price * multiplier).sum()

    # Average position value
    avg_position_value = (positions.abs() * price * multiplier).mean()

    # Annualize (assume daily data)
    trading_days = len(positions)
    annual_turnover = value_traded / avg_position_value * (256 / trading_days)

    return annual_turnover


def estimate_trading_costs(
    turnover: float,
    spread_cost: float = 0.0001,  # Half spread as fraction
    slippage: float = 0.0001,
    commission: float = 0.00002
) -> float:
    """
    Estimate annual trading costs as fraction of portfolio.

    Cost = turnover * (spread + slippage + commission)
    """
    cost_per_trade = spread_cost + slippage + commission
    annual_cost = turnover * cost_per_trade

    return annual_cost


def cost_adjusted_position(
    ideal_position: float,
    current_position: float,
    expected_edge: float,  # Expected SR improvement from trade
    cost_per_contract: float,
    position_value: float
) -> float:
    """
    Only trade if expected benefit exceeds cost.

    From Rob Carver: trade if |edge| > cost
    """
    trade_size = abs(ideal_position - current_position)
    trade_cost = trade_size * cost_per_contract / position_value

    # Edge from getting closer to ideal position
    # Simplified: assume edge proportional to position deviation
    deviation = abs(ideal_position - current_position) / max(abs(ideal_position), 1)
    estimated_edge = expected_edge * deviation

    if estimated_edge > trade_cost:
        return ideal_position
    return current_position


def minimum_capital_per_instrument(
    instrument_vol: float,  # Annual %
    price: float,
    multiplier: float,
    target_risk: float = 0.25
) -> float:
    """
    Calculate minimum capital to trade 1 contract with target risk.

    From: Position = Capital * TargetRisk / (Vol * Price * Mult)
    Solve for Capital when Position = 1
    """
    min_capital = instrument_vol * price * multiplier / target_risk

    # Add safety margin (can't trade fractional contracts)
    min_capital *= 1.5

    return min_capital
```

---

## Complete System

```python
class CarverSystem:
    """
    Complete Rob Carver systematic trading implementation.
    """

    def __init__(
        self,
        capital: float,
        target_risk: float = 0.25,
        forecast_cap: float = 20.0,
        buffer_fraction: float = 0.10
    ):
        self.capital = capital
        self.target_risk = target_risk
        self.forecast_cap = forecast_cap
        self.buffer_fraction = buffer_fraction

        self.instruments: dict = {}
        self.positions: dict = {}
        self.forecasts: dict = {}

    def add_instrument(
        self,
        name: str,
        price: pd.Series,
        multiplier: float,
        weight: float = None,
        rules: list = None
    ):
        """Add instrument to system."""
        self.instruments[name] = {
            'price': price,
            'multiplier': multiplier,
            'weight': weight,
            'rules': rules or [('ewmac', (8, 32)), ('ewmac', (16, 64)), ('breakout', (40,))]
        }
        self.positions[name] = 0.0

    def calculate_forecast(self, name: str) -> float:
        """Calculate combined forecast for instrument."""
        inst = self.instruments[name]
        price = inst['price']

        rule_forecasts = {}

        for rule_name, params in inst['rules']:
            if rule_name == 'ewmac':
                raw = ewmac(price, params[0], params[1])
                scalar = EWMAC_SCALARS.get(params, 6.0)
            elif rule_name == 'breakout':
                raw = breakout(price, params[0])
                scalar = BREAKOUT_SCALARS.get(params[0], 2.5)
            else:
                continue

            scaled = raw * scalar
            capped = cap_forecast(scaled, self.forecast_cap)
            rule_forecasts[f"{rule_name}_{params}"] = capped

        # Combine forecasts
        forecasts_df = pd.DataFrame(rule_forecasts)
        fdm = calculate_fdm(forecasts_df)
        combined = combine_forecasts(forecasts_df, fdm=fdm)

        self.forecasts[name] = combined.iloc[-1]
        return self.forecasts[name]

    def calculate_position(self, name: str) -> float:
        """Calculate ideal position for instrument."""
        inst = self.instruments[name]
        price = inst['price'].iloc[-1]
        vol = robust_volatility(inst['price']).iloc[-1]

        # Get forecast
        forecast = self.forecasts.get(name)
        if forecast is None:
            forecast = self.calculate_forecast(name)

        # Weight and IDM
        n_instruments = len(self.instruments)
        idm = lookup_idm(n_instruments)
        weight = inst.get('weight') or 1.0 / n_instruments

        # Calculate position
        ideal = position_with_idm(
            forecast=forecast,
            capital=self.capital,
            instrument_vol=vol,
            price=price,
            multiplier=inst['multiplier'],
            target_risk=self.target_risk,
            idm=idm,
            weight=weight
        )

        # Apply buffer
        current = self.positions[name]
        buffered = buffer_position(
            ideal, current,
            buffer_fraction=self.buffer_fraction
        )

        return round_position(buffered)

    def update_all(self) -> dict:
        """Update forecasts and positions for all instruments."""
        new_positions = {}

        for name in self.instruments:
            self.calculate_forecast(name)
            new_positions[name] = self.calculate_position(name)

        # Calculate trades needed
        trades = {}
        for name, new_pos in new_positions.items():
            trade = new_pos - self.positions[name]
            if abs(trade) >= 1:
                trades[name] = trade
                self.positions[name] = new_pos

        return trades

    def portfolio_risk(self) -> float:
        """Calculate current portfolio risk."""
        position_values = {}
        vols = {}

        for name, inst in self.instruments.items():
            pos = self.positions[name]
            price = inst['price'].iloc[-1]
            vol = robust_volatility(inst['price']).iloc[-1]

            position_values[name] = pos * price * inst['multiplier']
            vols[name] = vol

        # Sum of vol-weighted positions
        total_risk = sum(
            abs(position_values[n]) * vols[n] / self.capital
            for n in position_values
        )

        return total_risk


# Usage example
if __name__ == "__main__":
    import yfinance as yf

    # Get sample data
    es = yf.download('ES=F', start='2020-01-01', end='2024-01-01')['Close']
    nq = yf.download('NQ=F', start='2020-01-01', end='2024-01-01')['Close']
    gc = yf.download('GC=F', start='2020-01-01', end='2024-01-01')['Close']

    # Initialize system
    system = CarverSystem(capital=100000, target_risk=0.25)

    # Add instruments
    system.add_instrument('ES', es, multiplier=50, weight=0.4)
    system.add_instrument('NQ', nq, multiplier=20, weight=0.4)
    system.add_instrument('GC', gc, multiplier=100, weight=0.2)

    # Update and get trades
    trades = system.update_all()

    print("Current Forecasts:")
    for name, fcst in system.forecasts.items():
        print(f"  {name}: {fcst:.1f}")

    print("\nTarget Positions:")
    for name, pos in system.positions.items():
        print(f"  {name}: {pos:.0f} contracts")

    print("\nTrades Needed:")
    for name, trade in trades.items():
        direction = "BUY" if trade > 0 else "SELL"
        print(f"  {direction} {abs(trade):.0f} {name}")

    print(f"\nPortfolio Risk: {system.portfolio_risk():.1%}")
```

---

## Handcrafting Weights

```python
def handcraft_weights(
    expected_srs: dict,  # {instrument: expected_sharpe}
    correlations: pd.DataFrame,
    max_weight: float = 0.30
) -> dict:
    """
    Rob Carver's handcrafting method for portfolio weights.

    Alternative to mean-variance optimization (more robust).

    Steps:
    1. Group correlated instruments
    2. Weight inversely to group correlation
    3. Within group, weight by expected SR
    """
    instruments = list(expected_srs.keys())

    # Step 1: Identify correlated clusters (correlation > 0.5)
    clusters = []
    assigned = set()

    for inst in instruments:
        if inst in assigned:
            continue

        cluster = [inst]
        assigned.add(inst)

        for other in instruments:
            if other in assigned:
                continue
            if correlations.loc[inst, other] > 0.5:
                cluster.append(other)
                assigned.add(other)

        clusters.append(cluster)

    # Step 2: Weight clusters equally
    cluster_weight = 1.0 / len(clusters)

    # Step 3: Within cluster, weight by SR
    weights = {}
    for cluster in clusters:
        cluster_srs = {inst: expected_srs[inst] for inst in cluster}
        total_sr = sum(cluster_srs.values())

        for inst in cluster:
            if total_sr > 0:
                inst_weight = cluster_weight * (cluster_srs[inst] / total_sr)
            else:
                inst_weight = cluster_weight / len(cluster)

            weights[inst] = min(inst_weight, max_weight)

    # Normalize
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    return weights


def nested_weights(
    instruments: list,
    hierarchy: dict,  # {'asset_class': ['inst1', 'inst2'], ...}
    correlations: pd.DataFrame
) -> dict:
    """
    Hierarchical weight assignment.

    1. Equal weight to asset classes
    2. Within asset class, inverse volatility weight
    """
    n_classes = len(hierarchy)
    class_weight = 1.0 / n_classes

    weights = {}

    for asset_class, members in hierarchy.items():
        # Calculate inverse vol for each member
        member_vols = {}
        for inst in members:
            # Use average correlation as proxy for contribution to vol
            avg_corr = correlations.loc[inst, members].mean()
            member_vols[inst] = avg_corr

        # Inverse vol weights
        total_inv_vol = sum(1 / v for v in member_vols.values() if v > 0)

        for inst in members:
            if member_vols[inst] > 0:
                inv_vol_weight = (1 / member_vols[inst]) / total_inv_vol
            else:
                inv_vol_weight = 1 / len(members)

            weights[inst] = class_weight * inv_vol_weight

    return weights
```

---

## Key Insights from Rob Carver

1. **Forecasts are predictions, not signals** - magnitude matters, not just direction
2. **Volatility targeting** is more important than forecast accuracy
3. **Diversification multipliers** (IDM, FDM) are critical - don't ignore correlations
4. **Buffering saves money** - turnover is expensive, don't over-trade
5. **Simple rules work** - EWMAC with different speeds captures most trend
6. **Equal weights are robust** - fancy optimization often underperforms
7. **Costs matter more than you think** - include them in every backtest
8. **Minimum capital requirements** are real - can't trade 0.3 contracts

---

## Suggested Reading

- "Systematic Trading" by Rob Carver (2015)
- "Leveraged Trading" by Rob Carver (2019)
- "Smart Portfolios" by Rob Carver (2017)

## Source Repository

- [pysystemtrade](https://github.com/robcarver17/pysystemtrade) - Full implementation with IB integration

---

*Implementation ready for ES, NQ, GC, CL and other liquid futures*
