# Term Structure Trading (Contango/Backwardation)

## Overview

**Source:** Academic research on commodity futures (Erb & Harvey, Gorton & Rouwenhorst)
**Type:** Carry-based systematic strategy
**Key Concept:** Exploiting futures curve shape
**Unique to:** Futures markets only (not applicable to stocks)

Term Structure Trading exploits the predictable roll yield embedded in futures curves. Markets in backwardation tend to have positive roll yield (profitable to hold longs), while contango markets have negative roll yield (profitable to hold shorts or avoid).

---

## Core Concept

### Contango vs Backwardation

```
CONTANGO (Upward Sloping Curve):
- Front month < Back month
- Cost of carry > Convenience yield
- Roll yield is NEGATIVE
- Long positions lose on roll

BACKWARDATION (Downward Sloping Curve):
- Front month > Back month
- Convenience yield > Cost of carry
- Roll yield is POSITIVE
- Long positions gain on roll
```

### Why It Works

```
Economic Rationale:
1. Hedgers' Pressure: Producers/consumers create natural supply/demand
2. Storage Costs: Physical commodities have carrying costs
3. Convenience Yield: Value of holding physical inventory
4. Risk Premium: Speculators demand compensation

Trading Edge:
- Backwardation = Producers hedge by selling futures
- Contango = Consumers hedge by buying futures
- Take the opposite side of hedgers' natural positions
```

### Visual Representation

```
Price
  ^
  |     CONTANGO          BACKWARDATION
  |    ___________            ___
  |   /                          \___
  |  /                               \___
  | /                                    \
  |/____________>              ____________\___>
  Front   Back  Time           Front  Back  Time

Long futures LOSES            Long futures GAINS
on roll to next month         on roll to next month
```

---

## Mathematical Framework

### Roll Yield Calculation

```
Roll Yield = (Front Price - Back Price) / Back Price × (365 / Days to Roll)

Annualized Roll Yield = (F1 / F2 - 1) × (365 / DTE)

Where:
- F1 = Front month price
- F2 = Next month price
- DTE = Days between expirations
```

### Term Structure Slope

```python
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

def calculate_roll_yield(front_price: float,
                         back_price: float,
                         days_to_roll: int) -> float:
    """
    Calculate annualized roll yield

    Parameters:
    -----------
    front_price : Front month contract price
    back_price : Back month contract price
    days_to_roll : Days until front month roll

    Returns:
    --------
    Annualized roll yield (positive = backwardation)
    """
    if back_price == 0:
        return 0

    roll_yield = (front_price / back_price - 1) * (365 / days_to_roll)
    return roll_yield


def term_structure_slope(prices: Dict[str, float],
                         expirations: Dict[str, int]) -> float:
    """
    Calculate overall term structure slope

    Parameters:
    -----------
    prices : Dict of contract month to price
    expirations : Dict of contract month to days until expiration

    Returns:
    --------
    Slope coefficient (negative = backwardation)
    """
    months = sorted(expirations.keys(), key=lambda x: expirations[x])
    x = np.array([expirations[m] for m in months])
    y = np.array([prices[m] for m in months])

    # Linear regression slope
    slope = np.polyfit(x, y, 1)[0]

    # Normalize by front price
    return slope / y[0] * 365  # Annualized


def curve_shape_indicator(contracts: pd.DataFrame) -> pd.Series:
    """
    Calculate curve shape indicator over time

    Parameters:
    -----------
    contracts : DataFrame with columns for each contract month
                Index is date, values are prices

    Returns:
    --------
    Series with curve shape (-1 to 1, negative = backwardation)
    """
    # Front to back ratio
    front = contracts.iloc[:, 0]
    back = contracts.iloc[:, -1]

    # Normalized difference
    shape = (back - front) / front

    # Smooth
    shape_smooth = shape.rolling(5).mean()

    return shape_smooth
```

---

## Implementation

### Basic Term Structure Strategy

```python
def term_structure_signals(front: pd.Series,
                           back: pd.Series,
                           entry_threshold: float = 0.02,
                           exit_threshold: float = 0.005) -> pd.DataFrame:
    """
    Generate signals based on term structure

    Parameters:
    -----------
    front : Front month prices
    back : Back month prices
    entry_threshold : Roll yield threshold to enter
    exit_threshold : Roll yield threshold to exit

    Returns:
    --------
    DataFrame with trading signals
    """
    result = pd.DataFrame(index=front.index)
    result['front'] = front
    result['back'] = back

    # Calculate roll yield (assuming 30 days to roll)
    result['roll_yield'] = (front / back - 1) * 12  # Annualized

    # Signals
    result['signal'] = 0

    # Backwardation → Long (positive roll yield)
    result.loc[result['roll_yield'] > entry_threshold, 'signal'] = 1

    # Contango → Short (negative roll yield)
    result.loc[result['roll_yield'] < -entry_threshold, 'signal'] = -1

    # Hold position until threshold crossed
    result['position'] = result['signal'].replace(0, np.nan).ffill().fillna(0)

    # Exit when near flat
    flat_mask = abs(result['roll_yield']) < exit_threshold
    result.loc[flat_mask, 'position'] = 0

    return result


class TermStructureStrategy:
    """
    Complete term structure trading system

    Features:
    - Multi-contract analysis
    - Roll optimization
    - Carry + momentum combination
    """

    def __init__(self,
                 roll_yield_threshold: float = 0.02,
                 momentum_weight: float = 0.5,
                 lookback_momentum: int = 20,
                 roll_days_before: int = 5):
        """
        Parameters:
        -----------
        roll_yield_threshold : Min annualized roll yield to trade
        momentum_weight : Weight for momentum vs carry
        lookback_momentum : Days for momentum calculation
        roll_days_before : Days before expiration to roll
        """
        self.roll_yield_threshold = roll_yield_threshold
        self.momentum_weight = momentum_weight
        self.lookback_momentum = lookback_momentum
        self.roll_days_before = roll_days_before

    def calculate_carry(self,
                        contracts: pd.DataFrame,
                        days_to_expiry: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate carry (roll yield) for each contract pair

        Parameters:
        -----------
        contracts : Price DataFrame (columns = contract months)
        days_to_expiry : Days to expiration for each contract

        Returns:
        --------
        DataFrame with carry signals
        """
        carry = pd.DataFrame(index=contracts.index)

        # Calculate roll yield between adjacent contracts
        for i in range(len(contracts.columns) - 1):
            front = contracts.iloc[:, i]
            back = contracts.iloc[:, i + 1]
            dte = days_to_expiry.iloc[:, i + 1] - days_to_expiry.iloc[:, i]

            # Annualized roll yield
            carry[f'carry_{i}_{i+1}'] = (front / back - 1) * (365 / dte.replace(0, np.nan))

        # Average carry across curve
        carry['avg_carry'] = carry.mean(axis=1)

        return carry

    def calculate_momentum(self,
                           front: pd.Series) -> pd.Series:
        """
        Calculate momentum signal

        Parameters:
        -----------
        front : Front month prices

        Returns:
        --------
        Momentum signal (-1 to 1)
        """
        returns = front.pct_change(self.lookback_momentum)
        # Normalize to -1 to 1
        momentum = returns / returns.rolling(252).std()
        momentum = np.clip(momentum, -3, 3) / 3

        return momentum

    def generate_signals(self,
                         contracts: pd.DataFrame,
                         days_to_expiry: pd.DataFrame) -> pd.DataFrame:
        """
        Generate combined carry + momentum signals

        Parameters:
        -----------
        contracts : Price DataFrame
        days_to_expiry : Expiration DataFrame

        Returns:
        --------
        DataFrame with signals
        """
        result = pd.DataFrame(index=contracts.index)

        # Carry component
        carry = self.calculate_carry(contracts, days_to_expiry)
        carry_signal = np.sign(carry['avg_carry'])
        carry_signal[abs(carry['avg_carry']) < self.roll_yield_threshold] = 0

        # Momentum component
        momentum = self.calculate_momentum(contracts.iloc[:, 0])
        momentum_signal = np.sign(momentum)

        # Combined signal
        result['carry'] = carry['avg_carry']
        result['carry_signal'] = carry_signal
        result['momentum'] = momentum
        result['momentum_signal'] = momentum_signal

        # Weighted combination
        result['combined_signal'] = (
            (1 - self.momentum_weight) * carry_signal +
            self.momentum_weight * momentum_signal
        )
        result['position'] = np.sign(result['combined_signal'])

        # Only trade when carry and momentum agree (optional)
        agree_mask = carry_signal == momentum_signal
        result['position_filtered'] = result['position'].where(agree_mask, 0)

        return result

    def optimize_roll(self,
                      contracts: pd.DataFrame,
                      days_to_expiry: pd.DataFrame,
                      current_contract: int = 0) -> int:
        """
        Determine optimal contract to hold

        Consider:
        - Roll yield between contracts
        - Liquidity (front contracts)
        - Time to expiration

        Returns:
        --------
        Index of optimal contract to hold
        """
        n_contracts = len(contracts.columns)
        scores = []

        for i in range(n_contracts - 1):
            front_dte = days_to_expiry.iloc[-1, i]
            back_dte = days_to_expiry.iloc[-1, i + 1]

            # Skip if too close to expiration
            if front_dte < self.roll_days_before:
                scores.append(-np.inf)
                continue

            # Roll yield to next contract
            front_price = contracts.iloc[-1, i]
            back_price = contracts.iloc[-1, i + 1]
            roll_yield = (front_price / back_price - 1) * (365 / (back_dte - front_dte))

            # Liquidity penalty for back contracts
            liquidity_penalty = 0.001 * i  # Further out = less liquid

            score = roll_yield - liquidity_penalty
            scores.append(score)

        # Return contract with best score
        if all(s == -np.inf for s in scores):
            return 1  # Default to second contract
        return np.argmax(scores)
```

### Multi-Asset Term Structure Portfolio

```python
def term_structure_portfolio(commodities: Dict[str, pd.DataFrame],
                             roll_yield_threshold: float = 0.02,
                             max_positions: int = 5) -> pd.DataFrame:
    """
    Portfolio strategy across multiple commodities

    Long backwardated, short contango

    Parameters:
    -----------
    commodities : Dict of {name: DataFrame with front/back prices}
    roll_yield_threshold : Min yield to include
    max_positions : Max positions per side

    Returns:
    --------
    DataFrame with portfolio weights
    """
    roll_yields = {}

    for name, df in commodities.items():
        front = df['front']
        back = df['back']
        roll_yields[name] = (front / back - 1) * 12  # Annualized

    yields_df = pd.DataFrame(roll_yields)

    # Rank by roll yield
    ranks = yields_df.rank(axis=1)

    # Long top (highest yield = backwardation)
    longs = (ranks > ranks.shape[1] - max_positions).astype(int)
    longs = longs.where(yields_df > roll_yield_threshold, 0)

    # Short bottom (lowest yield = contango)
    shorts = (ranks <= max_positions).astype(int) * -1
    shorts = shorts.where(yields_df < -roll_yield_threshold, 0)

    # Combined positions
    positions = longs + shorts

    # Equal weight within each side
    long_count = (positions > 0).sum(axis=1).replace(0, 1)
    short_count = (positions < 0).sum(axis=1).replace(0, 1)

    weights = positions.copy()
    for col in weights.columns:
        weights[col] = np.where(
            positions[col] > 0, 1 / long_count,
            np.where(positions[col] < 0, -1 / short_count, 0)
        )

    return weights
```

---

## Adapting for Futures

### Contract Roll Management

```python
def optimal_roll_strategy(front: pd.Series,
                          back: pd.Series,
                          front_dte: pd.Series,
                          roll_window: int = 5,
                          method: str = 'calendar') -> pd.DataFrame:
    """
    Implement optimal rolling strategy

    Methods:
    - calendar: Roll on fixed days before expiration
    - yield: Roll when back contract yield is better
    - volume: Roll when back contract more liquid

    Parameters:
    -----------
    front : Front month prices
    back : Back month prices
    front_dte : Days to front month expiration
    roll_window : Days for calendar roll
    method : Roll method

    Returns:
    --------
    DataFrame with roll signals and adjusted prices
    """
    result = pd.DataFrame(index=front.index)
    result['front'] = front
    result['back'] = back
    result['front_dte'] = front_dte
    result['roll_yield'] = (front / back - 1) * 12

    if method == 'calendar':
        # Roll when DTE < roll_window
        result['should_roll'] = front_dte < roll_window

    elif method == 'yield':
        # Roll when roll yield is unfavorable
        result['should_roll'] = result['roll_yield'] < -0.05  # 5% annualized

    elif method == 'volume':
        # Would need volume data
        result['should_roll'] = front_dte < roll_window

    # Create continuous price series
    result['holding_contract'] = 'front'
    result.loc[result['should_roll'], 'holding_contract'] = 'back'

    result['continuous_price'] = np.where(
        result['holding_contract'] == 'front',
        front, back
    )

    # Calculate roll-adjusted returns
    result['return'] = result['continuous_price'].pct_change()

    # Adjust for roll
    roll_dates = result['should_roll'] & ~result['should_roll'].shift(1).fillna(False)
    result.loc[roll_dates, 'return'] = 0  # Zero return on roll day

    return result


def calendar_spread_trading(contracts: pd.DataFrame,
                            entry_percentile: float = 0.9,
                            exit_percentile: float = 0.5) -> pd.DataFrame:
    """
    Trade calendar spreads based on term structure

    Parameters:
    -----------
    contracts : DataFrame with contract months as columns
    entry_percentile : Historical percentile for entry
    exit_percentile : Historical percentile for exit

    Returns:
    --------
    DataFrame with spread signals
    """
    # Calculate spread (front - back)
    spread = contracts.iloc[:, 0] - contracts.iloc[:, 1]

    # Historical percentile ranks
    lookback = 252
    percentile = spread.rolling(lookback).apply(
        lambda x: (x.iloc[-1] > x).sum() / len(x)
    )

    result = pd.DataFrame(index=contracts.index)
    result['spread'] = spread
    result['percentile'] = percentile
    result['signal'] = 0

    # Long spread (expect narrowing) when wide
    result.loc[percentile > entry_percentile, 'signal'] = 1

    # Short spread (expect widening) when narrow
    result.loc[percentile < 1 - entry_percentile, 'signal'] = -1

    # Exit conditions
    result['position'] = result['signal'].replace(0, np.nan).ffill().fillna(0)

    exit_long = (percentile < exit_percentile) & (result['position'] == 1)
    exit_short = (percentile > 1 - exit_percentile) & (result['position'] == -1)

    result.loc[exit_long | exit_short, 'position'] = 0

    return result
```

---

## Recommended Parameters

### By Commodity Sector

| Sector | Roll Yield Threshold | Momentum Weight | Notes |
|--------|---------------------|-----------------|-------|
| Energy | 5% | 0.3 | High volatility |
| Metals | 3% | 0.5 | Storage costs matter |
| Grains | 4% | 0.4 | Seasonal patterns |
| Softs | 6% | 0.3 | High carry variance |

### By Market Condition

| Condition | Strategy | Position |
|-----------|----------|----------|
| Strong backwardation | Long front | Full size |
| Mild backwardation | Long front | Half size |
| Flat | No position | Cash |
| Mild contango | Short or avoid | Half size |
| Strong contango | Short front | Full size |

---

## Advantages

1. **Unique to futures**: Exploits futures-specific dynamics
2. **Carry income**: Generates returns from roll yield
3. **Diversification**: Different driver than momentum
4. **Systematic**: Clear, measurable signals
5. **Hedger subsidized**: Natural counterparty (hedgers)

## Limitations

1. **Curve shifts**: Unexpected changes in term structure
2. **Roll execution**: Slippage during roll periods
3. **Crowded trade**: Many CTAs use similar strategies
4. **Regime dependent**: Backwardation can flip to contango
5. **Contract availability**: Not all months liquid

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Ignoring roll costs | Overstated returns | Include realistic roll impact |
| Wrong contract | Illiquid back months | Use only liquid contracts |
| Static thresholds | Markets evolve | Adaptive percentile-based |
| Ignoring fundamentals | Curve shape has reasons | Combine with macro view |
| Holding through roll | Forced disadvantageous roll | Plan exit before roll |

---

## References

1. Erb, C. & Harvey, C. (2006) - "The Strategic and Tactical Value of Commodity Futures"

2. Gorton, G. & Rouwenhorst, K.G. (2006) - "Facts and Fantasies About Commodity Futures"

3. Bessembinder, H. (1992) - "Systematic Risk, Hedging Pressure, and Risk Premiums in Futures Markets"

4. paperswithbacktest/awesome-systematic-trading - Research collection
