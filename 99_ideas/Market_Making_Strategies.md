# Market Making Strategies

Spread capture and inventory management techniques from hftbacktest repository, adapted for futures markets.

---

## Core Concept

Market makers provide liquidity by quoting bid and ask prices, profiting from the spread. The challenge: **adverse selection** - informed traders pick you off when you're on the wrong side. Solutions involve dynamic spread adjustment, inventory management, and order book analysis.

---

## Basic Market Making Framework

```python
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum

class Side(Enum):
    BUY = 1
    SELL = -1

@dataclass
class Order:
    order_id: int
    side: Side
    price: float
    quantity: float
    timestamp: pd.Timestamp
    filled: float = 0.0

    @property
    def remaining(self) -> float:
        return self.quantity - self.filled

    @property
    def is_complete(self) -> bool:
        return self.remaining <= 0

@dataclass
class Position:
    quantity: float = 0.0
    avg_price: float = 0.0
    realized_pnl: float = 0.0

    def update(self, side: Side, fill_qty: float, fill_price: float):
        """Update position after fill."""
        if side == Side.BUY:
            # Buying
            if self.quantity >= 0:
                # Adding to long
                total_cost = self.quantity * self.avg_price + fill_qty * fill_price
                self.quantity += fill_qty
                self.avg_price = total_cost / self.quantity if self.quantity > 0 else 0
            else:
                # Covering short
                cover_qty = min(fill_qty, abs(self.quantity))
                self.realized_pnl += cover_qty * (self.avg_price - fill_price)
                self.quantity += fill_qty
                if self.quantity > 0:
                    self.avg_price = fill_price
        else:
            # Selling
            if self.quantity <= 0:
                # Adding to short
                total_cost = abs(self.quantity) * self.avg_price + fill_qty * fill_price
                self.quantity -= fill_qty
                self.avg_price = total_cost / abs(self.quantity) if self.quantity != 0 else 0
            else:
                # Selling long
                sell_qty = min(fill_qty, self.quantity)
                self.realized_pnl += sell_qty * (fill_price - self.avg_price)
                self.quantity -= fill_qty
                if self.quantity < 0:
                    self.avg_price = fill_price

    @property
    def unrealized_pnl(self) -> float:
        """Must be calculated with current mid price."""
        return 0.0  # Placeholder, calculated externally


@dataclass
class MarketState:
    """Current market state from order book."""
    timestamp: pd.Timestamp
    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float
    last_price: float
    last_size: float

    @property
    def mid_price(self) -> float:
        return (self.bid_price + self.ask_price) / 2

    @property
    def spread(self) -> float:
        return self.ask_price - self.bid_price

    @property
    def imbalance(self) -> float:
        """Order book imbalance [-1, 1]."""
        total = self.bid_size + self.ask_size
        if total == 0:
            return 0
        return (self.bid_size - self.ask_size) / total


class BaseMarketMaker:
    """Base class for market making strategies."""

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        base_spread: float = 2.0  # ticks
    ):
        self.tick_size = tick_size
        self.lot_size = lot_size
        self.max_position = max_position
        self.base_spread = base_spread

        self.position = Position()
        self.orders: List[Order] = []
        self.order_id_counter = 0

    def on_market_update(self, state: MarketState) -> List[Order]:
        """Called on each market data update. Returns orders to place."""
        raise NotImplementedError

    def on_fill(self, order: Order, fill_qty: float, fill_price: float):
        """Called when an order is filled."""
        self.position.update(order.side, fill_qty, fill_price)
        order.filled += fill_qty

    def round_price(self, price: float, side: Side) -> float:
        """Round price to tick size."""
        if side == Side.BUY:
            return np.floor(price / self.tick_size) * self.tick_size
        else:
            return np.ceil(price / self.tick_size) * self.tick_size

    def create_order(
        self,
        side: Side,
        price: float,
        quantity: float,
        timestamp: pd.Timestamp
    ) -> Order:
        """Create a new order."""
        self.order_id_counter += 1
        return Order(
            order_id=self.order_id_counter,
            side=side,
            price=self.round_price(price, side),
            quantity=quantity,
            timestamp=timestamp
        )
```

---

## Avellaneda-Stoikov Market Making

```python
class AvellanedaStoikov(BaseMarketMaker):
    """
    Avellaneda-Stoikov optimal market making.

    Key parameters:
    - gamma: risk aversion (higher = tighter quotes when inventory builds)
    - sigma: volatility estimate
    - k: order arrival rate parameter

    The model solves for optimal bid/ask that maximize expected utility
    while accounting for inventory risk.
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        gamma: float = 0.1,        # Risk aversion
        sigma: float = 0.01,       # Volatility
        k: float = 1.5,            # Order intensity
        T: float = 1.0,            # Time horizon (days)
        dt: float = 1/252/390      # Time step (1 minute in trading days)
    ):
        super().__init__(tick_size, lot_size, max_position)
        self.gamma = gamma
        self.sigma = sigma
        self.k = k
        self.T = T
        self.dt = dt
        self.t = 0  # Current time

    def reservation_price(self, mid: float, inventory: float, time_remaining: float) -> float:
        """
        Calculate reservation price (indifference price).
        r = s - q * gamma * sigma^2 * (T - t)

        Where:
        - s: mid price
        - q: inventory
        - gamma: risk aversion
        - sigma: volatility
        - T-t: time remaining
        """
        return mid - inventory * self.gamma * (self.sigma ** 2) * time_remaining

    def optimal_spread(self, time_remaining: float) -> float:
        """
        Calculate optimal spread.
        delta = gamma * sigma^2 * (T-t) + (2/gamma) * ln(1 + gamma/k)
        """
        term1 = self.gamma * (self.sigma ** 2) * time_remaining
        term2 = (2 / self.gamma) * np.log(1 + self.gamma / self.k)
        return term1 + term2

    def on_market_update(self, state: MarketState) -> List[Order]:
        """Generate quotes based on A-S model."""
        self.t += self.dt
        time_remaining = max(0.001, self.T - self.t)

        # Reset time if day ends
        if self.t >= self.T:
            self.t = 0

        inventory = self.position.quantity
        mid = state.mid_price

        # Calculate reservation price
        r = self.reservation_price(mid, inventory, time_remaining)

        # Calculate optimal spread
        spread = self.optimal_spread(time_remaining)
        half_spread = spread / 2

        # Quote prices
        bid_price = r - half_spread
        ask_price = r + half_spread

        # Adjust for inventory limits
        orders = []

        # Bid order (only if not at max long)
        if inventory < self.max_position:
            bid_qty = min(self.lot_size, self.max_position - inventory)
            orders.append(self.create_order(
                Side.BUY, bid_price, bid_qty, state.timestamp
            ))

        # Ask order (only if not at max short)
        if inventory > -self.max_position:
            ask_qty = min(self.lot_size, self.max_position + inventory)
            orders.append(self.create_order(
                Side.SELL, ask_price, ask_qty, state.timestamp
            ))

        return orders


class AdaptiveAvellanedaStoikov(AvellanedaStoikov):
    """
    Adaptive version that estimates volatility and adjusts parameters.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.returns_buffer: List[float] = []
        self.last_mid = None
        self.volatility_window = 100

    def update_volatility(self, mid: float):
        """Update volatility estimate from recent returns."""
        if self.last_mid is not None and self.last_mid > 0:
            ret = np.log(mid / self.last_mid)
            self.returns_buffer.append(ret)

            # Keep only recent returns
            if len(self.returns_buffer) > self.volatility_window:
                self.returns_buffer.pop(0)

            # Update sigma if we have enough data
            if len(self.returns_buffer) >= 20:
                self.sigma = np.std(self.returns_buffer) * np.sqrt(252 * 390)

        self.last_mid = mid

    def on_market_update(self, state: MarketState) -> List[Order]:
        self.update_volatility(state.mid_price)
        return super().on_market_update(state)
```

---

## Inventory-Skewed Market Making

```python
class InventorySkewedMM(BaseMarketMaker):
    """
    Market making with inventory-based quote skewing.

    When long: make bid less aggressive, ask more aggressive (encourage sells)
    When short: opposite

    Simple but effective approach used by many HFT firms.
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        base_spread: float = 2.0,
        skew_factor: float = 0.5  # How much to skew per unit inventory
    ):
        super().__init__(tick_size, lot_size, max_position, base_spread)
        self.skew_factor = skew_factor

    def calculate_skew(self, inventory: float) -> float:
        """
        Calculate price skew based on inventory.
        Positive inventory -> positive skew (raise both quotes)
        Negative inventory -> negative skew (lower both quotes)
        """
        # Normalize inventory to [-1, 1]
        normalized_inv = inventory / self.max_position
        return normalized_inv * self.skew_factor * self.base_spread * self.tick_size

    def on_market_update(self, state: MarketState) -> List[Order]:
        inventory = self.position.quantity
        mid = state.mid_price

        # Base spread
        half_spread = self.base_spread * self.tick_size / 2

        # Calculate skew
        skew = self.calculate_skew(inventory)

        # Skewed quotes
        # When long (positive skew): bid is lower than normal, ask is normal
        # This makes us less likely to buy more, more likely to sell
        bid_price = mid - half_spread - skew
        ask_price = mid + half_spread - skew

        orders = []

        # Only quote bid if room to go long
        if inventory < self.max_position:
            bid_qty = min(self.lot_size, self.max_position - inventory)
            orders.append(self.create_order(
                Side.BUY, bid_price, bid_qty, state.timestamp
            ))

        # Only quote ask if room to go short
        if inventory > -self.max_position:
            ask_qty = min(self.lot_size, self.max_position + inventory)
            orders.append(self.create_order(
                Side.SELL, ask_price, ask_qty, state.timestamp
            ))

        return orders


class TargetInventoryMM(BaseMarketMaker):
    """
    Market making with target inventory.

    Useful when you have a view or want to accumulate/distribute.
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        base_spread: float = 2.0,
        target_inventory: float = 0.0,
        urgency: float = 0.1
    ):
        super().__init__(tick_size, lot_size, max_position, base_spread)
        self.target_inventory = target_inventory
        self.urgency = urgency

    def on_market_update(self, state: MarketState) -> List[Order]:
        inventory = self.position.quantity
        mid = state.mid_price

        # Distance from target
        inv_diff = self.target_inventory - inventory

        # Base spread
        half_spread = self.base_spread * self.tick_size / 2

        # Adjust spread based on distance from target
        # If below target, tighten bid (want to buy)
        # If above target, tighten ask (want to sell)
        bid_adjust = self.urgency * max(0, inv_diff) * self.tick_size
        ask_adjust = self.urgency * max(0, -inv_diff) * self.tick_size

        bid_price = mid - half_spread + bid_adjust
        ask_price = mid + half_spread - ask_adjust

        orders = []

        if inventory < self.max_position:
            bid_qty = min(self.lot_size, self.max_position - inventory)
            orders.append(self.create_order(
                Side.BUY, bid_price, bid_qty, state.timestamp
            ))

        if inventory > -self.max_position:
            ask_qty = min(self.lot_size, self.max_position + inventory)
            orders.append(self.create_order(
                Side.SELL, ask_price, ask_qty, state.timestamp
            ))

        return orders
```

---

## Order Book Based Market Making

```python
@dataclass
class OrderBook:
    """Order book representation."""
    bids: List[Tuple[float, float]]  # [(price, size), ...] sorted desc
    asks: List[Tuple[float, float]]  # [(price, size), ...] sorted asc
    timestamp: pd.Timestamp

    @property
    def best_bid(self) -> Tuple[float, float]:
        return self.bids[0] if self.bids else (0, 0)

    @property
    def best_ask(self) -> Tuple[float, float]:
        return self.asks[0] if self.asks else (0, 0)

    @property
    def mid_price(self) -> float:
        bb, ba = self.best_bid[0], self.best_ask[0]
        return (bb + ba) / 2 if bb > 0 and ba > 0 else 0

    @property
    def spread(self) -> float:
        return self.best_ask[0] - self.best_bid[0]

    def volume_at_level(self, side: str, levels: int = 5) -> float:
        """Total volume in first n levels."""
        if side == 'bid':
            return sum(size for _, size in self.bids[:levels])
        else:
            return sum(size for _, size in self.asks[:levels])

    def vwap(self, side: str, target_qty: float) -> float:
        """VWAP to fill target quantity."""
        book = self.asks if side == 'buy' else self.bids
        filled = 0
        cost = 0

        for price, size in book:
            fill_qty = min(size, target_qty - filled)
            cost += fill_qty * price
            filled += fill_qty

            if filled >= target_qty:
                break

        return cost / filled if filled > 0 else 0


class OrderBookMM(BaseMarketMaker):
    """
    Market making using order book information.

    Uses:
    - Microprice for fair value
    - Book imbalance for direction
    - Depth for spread sizing
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        base_spread: float = 2.0,
        imbalance_weight: float = 0.5,
        depth_levels: int = 5
    ):
        super().__init__(tick_size, lot_size, max_position, base_spread)
        self.imbalance_weight = imbalance_weight
        self.depth_levels = depth_levels

    def microprice(self, book: OrderBook) -> float:
        """
        Microprice: volume-weighted mid price.
        Better estimate of fair value than simple mid.
        """
        bb_price, bb_size = book.best_bid
        ba_price, ba_size = book.best_ask

        total_size = bb_size + ba_size
        if total_size == 0:
            return book.mid_price

        return (bb_price * ba_size + ba_price * bb_size) / total_size

    def book_imbalance(self, book: OrderBook) -> float:
        """
        Order book imbalance at multiple levels.
        Positive = more bids = price likely to go up
        """
        bid_vol = book.volume_at_level('bid', self.depth_levels)
        ask_vol = book.volume_at_level('ask', self.depth_levels)

        total = bid_vol + ask_vol
        if total == 0:
            return 0
        return (bid_vol - ask_vol) / total

    def spread_from_depth(self, book: OrderBook) -> float:
        """
        Adjust spread based on order book depth.
        Thin books = wider spreads (more risk)
        """
        bid_depth = book.volume_at_level('bid', self.depth_levels)
        ask_depth = book.volume_at_level('ask', self.depth_levels)
        avg_depth = (bid_depth + ask_depth) / 2

        # Wider spread when depth is low
        depth_factor = 1.0 / (1.0 + avg_depth / 100)
        return self.base_spread * (1 + depth_factor)

    def on_book_update(self, book: OrderBook) -> List[Order]:
        """Generate quotes from order book."""
        inventory = self.position.quantity

        # Fair value from microprice
        fair = self.microprice(book)

        # Imbalance signal
        imbalance = self.book_imbalance(book)

        # Adjust fair value for imbalance
        # If imbalance is positive (more bids), raise our fair value
        fair_adjusted = fair + imbalance * self.imbalance_weight * self.tick_size

        # Dynamic spread
        spread = self.spread_from_depth(book)
        half_spread = spread * self.tick_size / 2

        # Inventory skew
        inv_skew = (inventory / self.max_position) * self.tick_size

        # Final quotes
        bid_price = fair_adjusted - half_spread - inv_skew
        ask_price = fair_adjusted + half_spread - inv_skew

        orders = []

        if inventory < self.max_position:
            orders.append(self.create_order(
                Side.BUY, bid_price, self.lot_size, book.timestamp
            ))

        if inventory > -self.max_position:
            orders.append(self.create_order(
                Side.SELL, ask_price, self.lot_size, book.timestamp
            ))

        return orders
```

---

## Queue Position Management

```python
class QueueAwareMM(BaseMarketMaker):
    """
    Market making with queue position awareness.

    Key insight: Early queue position is valuable.
    Don't cancel orders unnecessarily - lose queue position.
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        base_spread: float = 2.0,
        cancel_threshold: float = 3.0  # Ticks away before canceling
    ):
        super().__init__(tick_size, lot_size, max_position, base_spread)
        self.cancel_threshold = cancel_threshold
        self.active_orders: dict = {}  # order_id -> Order

    def should_cancel(self, order: Order, new_price: float) -> bool:
        """
        Decide if order should be canceled.
        Only cancel if significantly away from desired price.
        """
        price_diff = abs(order.price - new_price) / self.tick_size
        return price_diff > self.cancel_threshold

    def on_market_update(self, state: MarketState) -> Tuple[List[Order], List[int]]:
        """
        Returns (new_orders, cancel_order_ids)
        """
        inventory = self.position.quantity
        mid = state.mid_price

        half_spread = self.base_spread * self.tick_size / 2
        inv_skew = (inventory / self.max_position) * self.tick_size

        desired_bid = mid - half_spread - inv_skew
        desired_ask = mid + half_spread - inv_skew

        new_orders = []
        cancels = []

        # Check existing orders
        for order_id, order in list(self.active_orders.items()):
            if order.side == Side.BUY:
                if self.should_cancel(order, desired_bid):
                    cancels.append(order_id)
                    del self.active_orders[order_id]
            else:
                if self.should_cancel(order, desired_ask):
                    cancels.append(order_id)
                    del self.active_orders[order_id]

        # Place new orders if needed
        has_bid = any(o.side == Side.BUY for o in self.active_orders.values())
        has_ask = any(o.side == Side.SELL for o in self.active_orders.values())

        if not has_bid and inventory < self.max_position:
            order = self.create_order(
                Side.BUY, desired_bid, self.lot_size, state.timestamp
            )
            new_orders.append(order)
            self.active_orders[order.order_id] = order

        if not has_ask and inventory > -self.max_position:
            order = self.create_order(
                Side.SELL, desired_ask, self.lot_size, state.timestamp
            )
            new_orders.append(order)
            self.active_orders[order.order_id] = order

        return new_orders, cancels


class LayeredMM(BaseMarketMaker):
    """
    Multi-level market making with layered quotes.

    Places orders at multiple price levels to capture
    different fill probabilities.
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        lot_size: float = 1.0,
        max_position: float = 10.0,
        levels: int = 3,
        level_spacing: float = 1.0,  # Ticks between levels
        size_scaling: str = 'linear'  # 'linear', 'exponential', 'flat'
    ):
        super().__init__(tick_size, lot_size, max_position)
        self.levels = levels
        self.level_spacing = level_spacing
        self.size_scaling = size_scaling

    def level_sizes(self, total_qty: float) -> List[float]:
        """Calculate size for each level."""
        if self.size_scaling == 'flat':
            return [total_qty / self.levels] * self.levels
        elif self.size_scaling == 'linear':
            # More size at better prices
            weights = list(range(self.levels, 0, -1))
            total_weight = sum(weights)
            return [w / total_weight * total_qty for w in weights]
        else:  # exponential
            weights = [2 ** (self.levels - i - 1) for i in range(self.levels)]
            total_weight = sum(weights)
            return [w / total_weight * total_qty for w in weights]

    def on_market_update(self, state: MarketState) -> List[Order]:
        inventory = self.position.quantity
        mid = state.mid_price

        orders = []

        # Calculate available size for each side
        bid_total = min(self.lot_size * self.levels, self.max_position - inventory)
        ask_total = min(self.lot_size * self.levels, self.max_position + inventory)

        bid_sizes = self.level_sizes(bid_total) if bid_total > 0 else []
        ask_sizes = self.level_sizes(ask_total) if ask_total > 0 else []

        # Place bid levels
        for i, size in enumerate(bid_sizes):
            if size > 0:
                price = mid - (i + 1) * self.level_spacing * self.tick_size
                orders.append(self.create_order(
                    Side.BUY, price, size, state.timestamp
                ))

        # Place ask levels
        for i, size in enumerate(ask_sizes):
            if size > 0:
                price = mid + (i + 1) * self.level_spacing * self.tick_size
                orders.append(self.create_order(
                    Side.SELL, price, size, state.timestamp
                ))

        return orders
```

---

## Adverse Selection Protection

```python
class AdverseSelectionFilter:
    """
    Detect and respond to adverse selection.

    Adverse selection = informed traders picking off your quotes.
    Signals: consistent fills on one side, fills right before moves.
    """

    def __init__(
        self,
        lookback: int = 20,
        imbalance_threshold: float = 0.7
    ):
        self.lookback = lookback
        self.imbalance_threshold = imbalance_threshold
        self.fill_history: List[Tuple[Side, float, float, pd.Timestamp]] = []

    def record_fill(self, side: Side, price: float, qty: float, timestamp: pd.Timestamp):
        """Record a fill for analysis."""
        self.fill_history.append((side, price, qty, timestamp))
        if len(self.fill_history) > self.lookback:
            self.fill_history.pop(0)

    def fill_imbalance(self) -> float:
        """
        Calculate fill imbalance.
        Positive = more buys filled = we're being adversely selected on bids.
        """
        if len(self.fill_history) < 5:
            return 0

        buy_vol = sum(qty for side, _, qty, _ in self.fill_history if side == Side.BUY)
        sell_vol = sum(qty for side, _, qty, _ in self.fill_history if side == Side.SELL)

        total = buy_vol + sell_vol
        if total == 0:
            return 0
        return (buy_vol - sell_vol) / total

    def is_adverse_selection(self) -> bool:
        """Detect potential adverse selection."""
        return abs(self.fill_imbalance()) > self.imbalance_threshold

    def adjustment_factor(self) -> Tuple[float, float]:
        """
        Return (bid_adjustment, ask_adjustment) in ticks.
        Widen the side that's getting picked off.
        """
        imbalance = self.fill_imbalance()

        if imbalance > self.imbalance_threshold:
            # Being picked off on bids - widen bid
            return (abs(imbalance), 0)
        elif imbalance < -self.imbalance_threshold:
            # Being picked off on asks - widen ask
            return (0, abs(imbalance))
        else:
            return (0, 0)


class ProtectedMM(InventorySkewedMM):
    """
    Market making with adverse selection protection.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.as_filter = AdverseSelectionFilter()

    def on_fill(self, order: Order, fill_qty: float, fill_price: float):
        super().on_fill(order, fill_qty, fill_price)
        self.as_filter.record_fill(
            order.side, fill_price, fill_qty, order.timestamp
        )

    def on_market_update(self, state: MarketState) -> List[Order]:
        # Get base quotes
        orders = super().on_market_update(state)

        # Apply adverse selection adjustment
        bid_adj, ask_adj = self.as_filter.adjustment_factor()

        for order in orders:
            if order.side == Side.BUY:
                order.price -= bid_adj * self.tick_size
            else:
                order.price += ask_adj * self.tick_size

        return orders
```

---

## Complete Simulation Framework

```python
class MarketMakingSimulator:
    """
    Simulate market making with realistic execution.
    """

    def __init__(
        self,
        strategy: BaseMarketMaker,
        latency_ms: float = 1.0,
        fill_probability: float = 0.3
    ):
        self.strategy = strategy
        self.latency_ms = latency_ms
        self.fill_probability = fill_probability
        self.trades: List[dict] = []
        self.equity_curve: List[float] = []

    def simulate(self, book_data: List[OrderBook]) -> pd.DataFrame:
        """
        Run simulation on historical book data.
        """
        pending_orders: List[Order] = []

        for book in book_data:
            # Check for fills on pending orders
            for order in pending_orders[:]:
                filled = self._check_fill(order, book)
                if filled:
                    self.strategy.on_fill(order, order.quantity, order.price)
                    self.trades.append({
                        'timestamp': book.timestamp,
                        'side': order.side.name,
                        'price': order.price,
                        'quantity': order.quantity
                    })
                    pending_orders.remove(order)

            # Get new orders from strategy
            if hasattr(self.strategy, 'on_book_update'):
                new_orders = self.strategy.on_book_update(book)
            else:
                state = MarketState(
                    timestamp=book.timestamp,
                    bid_price=book.best_bid[0],
                    ask_price=book.best_ask[0],
                    bid_size=book.best_bid[1],
                    ask_size=book.best_ask[1],
                    last_price=book.mid_price,
                    last_size=0
                )
                new_orders = self.strategy.on_market_update(state)

            # Add new orders (with latency delay)
            pending_orders.extend(new_orders)

            # Track equity
            pos = self.strategy.position
            unrealized = pos.quantity * (book.mid_price - pos.avg_price) if pos.quantity != 0 else 0
            equity = pos.realized_pnl + unrealized
            self.equity_curve.append({
                'timestamp': book.timestamp,
                'equity': equity,
                'position': pos.quantity,
                'realized_pnl': pos.realized_pnl,
                'unrealized_pnl': unrealized
            })

        return pd.DataFrame(self.equity_curve)

    def _check_fill(self, order: Order, book: OrderBook) -> bool:
        """Check if order would be filled at current book."""
        if order.side == Side.BUY:
            # Buy order fills at ask
            if order.price >= book.best_ask[0]:
                return True
            # Passive fill (queue simulation)
            if order.price == book.best_bid[0]:
                return np.random.random() < self.fill_probability
        else:
            # Sell order fills at bid
            if order.price <= book.best_bid[0]:
                return True
            # Passive fill
            if order.price == book.best_ask[0]:
                return np.random.random() < self.fill_probability
        return False

    def calculate_metrics(self) -> dict:
        """Calculate performance metrics."""
        df = pd.DataFrame(self.equity_curve)

        if len(df) == 0:
            return {}

        returns = df['equity'].diff().dropna()

        return {
            'total_pnl': df['equity'].iloc[-1],
            'sharpe': returns.mean() / returns.std() * np.sqrt(252 * 390) if returns.std() > 0 else 0,
            'max_drawdown': (df['equity'].cummax() - df['equity']).max(),
            'total_trades': len(self.trades),
            'avg_position': df['position'].abs().mean(),
            'max_position': df['position'].abs().max(),
            'win_rate': (returns > 0).mean(),
            'avg_trade_pnl': df['realized_pnl'].diff().mean()
        }


# Usage example
if __name__ == "__main__":
    # Create strategy
    strategy = AvellanedaStoikov(
        tick_size=0.25,
        lot_size=1,
        max_position=5,
        gamma=0.1,
        sigma=0.02
    )

    # Simulate with synthetic data
    np.random.seed(42)
    n_ticks = 10000
    price = 100.0
    books = []

    for i in range(n_ticks):
        price += np.random.randn() * 0.01

        # Synthetic order book
        book = OrderBook(
            bids=[(price - 0.25 * (j + 1), np.random.randint(10, 50))
                  for j in range(5)],
            asks=[(price + 0.25 * (j + 1), np.random.randint(10, 50))
                  for j in range(5)],
            timestamp=pd.Timestamp.now() + pd.Timedelta(seconds=i)
        )
        books.append(book)

    # Run simulation
    sim = MarketMakingSimulator(strategy)
    results = sim.simulate(books)
    metrics = sim.calculate_metrics()

    print("\nMarket Making Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
```

---

## Futures-Specific Adaptations

```python
class FuturesMarketMaker(AvellanedaStoikov):
    """
    Market making adapted for futures.

    Considerations:
    - Contract expiry
    - Roll costs
    - Margin requirements
    - Settlement times
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        tick_value: float = 12.50,  # Dollar value per tick (ES)
        lot_size: float = 1.0,
        max_position: float = 10.0,
        margin_per_contract: float = 15000,
        max_margin: float = 100000,
        **kwargs
    ):
        super().__init__(tick_size, lot_size, max_position, **kwargs)
        self.tick_value = tick_value
        self.margin_per_contract = margin_per_contract
        self.max_margin = max_margin

    def margin_check(self, new_position: float) -> bool:
        """Check if position would exceed margin limits."""
        required_margin = abs(new_position) * self.margin_per_contract
        return required_margin <= self.max_margin

    def on_market_update(self, state: MarketState) -> List[Order]:
        orders = super().on_market_update(state)

        # Filter orders by margin constraints
        filtered = []
        current_pos = self.position.quantity

        for order in orders:
            new_pos = current_pos + (order.quantity if order.side == Side.BUY else -order.quantity)
            if self.margin_check(new_pos):
                filtered.append(order)

        return filtered

    def calculate_pnl(self, fill_price: float, exit_price: float, qty: float) -> float:
        """Calculate P&L in dollars."""
        ticks = (exit_price - fill_price) / self.tick_size
        return ticks * self.tick_value * qty
```

---

## Key Insights

1. **Avellaneda-Stoikov** provides theoretical optimal quotes but needs calibration
2. **Inventory skewing** is simple and effective - use it
3. **Queue position is valuable** - don't cancel orders unnecessarily
4. **Adverse selection** is real - detect and adjust
5. **Spread is your edge** - price it based on volatility and inventory risk
6. **Microprice > Mid price** for fair value estimation
7. **Multi-level quoting** captures different fill probabilities
8. **Latency matters** even for slower market making

---

## Source Repositories

- [hftbacktest](https://github.com/nkaz001/hftbacktest) - HFT backtesting with order book simulation
- [example-hftish](https://github.com/alpacahq/example-hftish) - Alpaca's order book imbalance example

---

*Implementation ready for ES, MES, NQ, MNQ futures market making*
