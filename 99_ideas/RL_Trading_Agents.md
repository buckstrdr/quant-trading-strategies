# Reinforcement Learning Trading Agents

## Overview

**Source:** FinRL, Stable-Baselines3, OpenAI Gym
**Type:** Deep Reinforcement Learning for automated trading
**Key Algorithms:** PPO, DQN, DDPG, SAC, A2C, TD3
**Adaptation:** Futures position management and execution

RL trading agents learn optimal trading policies through trial and error. Unlike supervised learning, RL doesn't need labeled data - it learns from rewards (profits/losses) in a simulated environment.

---

## Core Concept

### Why RL for Trading?

```
Traditional ML:
- Predicts price direction
- Separate models for entry, exit, sizing
- Doesn't optimize for actual P&L

Reinforcement Learning:
- Directly optimizes trading P&L
- Learns entry, exit, and sizing together
- Adapts to transaction costs, slippage
- Handles sequential decision making
```

### RL Framework for Trading

```
Agent: The trading algorithm
Environment: The market (prices, positions, P&L)
State: Current market features + position
Action: Buy, Sell, Hold (or continuous sizing)
Reward: Trading P&L (minus costs)

Goal: Learn policy π(state) → action that maximizes cumulative reward
```

---

## Implementation

### Trading Environment (Gym-Compatible)

```python
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any

class TradingEnv(gym.Env):
    """
    Trading environment for RL agents

    Compatible with Stable-Baselines3
    """

    def __init__(self,
                 df: pd.DataFrame,
                 initial_balance: float = 100000,
                 transaction_cost: float = 0.001,
                 max_position: int = 10,
                 window_size: int = 20,
                 reward_scaling: float = 1e-4):
        """
        Parameters:
        -----------
        df : OHLCV DataFrame with features
        initial_balance : Starting capital
        transaction_cost : Cost per trade (fraction)
        max_position : Maximum contracts/shares
        window_size : Lookback for state
        reward_scaling : Scale rewards for stability
        """
        super().__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        self.window_size = window_size
        self.reward_scaling = reward_scaling

        # Feature columns (exclude OHLCV)
        self.feature_cols = [c for c in df.columns
                           if c not in ['open', 'high', 'low', 'close', 'volume']]
        self.n_features = len(self.feature_cols) + 5  # +5 for OHLCV

        # Action space: -1 (sell), 0 (hold), 1 (buy)
        # Or continuous: position target
        self.action_space = spaces.Discrete(3)  # Discrete version

        # State space: features + position + balance + unrealized P&L
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(window_size * self.n_features + 3,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state"""
        super().reset(seed=seed)

        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.total_trades = 0
        self.total_profit = 0

        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        """Get current state observation"""
        # Price and feature history
        start = self.current_step - self.window_size
        end = self.current_step

        # Normalize prices relative to current
        current_price = self.df['close'].iloc[self.current_step]

        obs = []
        for i in range(start, end):
            row = []
            row.append(self.df['open'].iloc[i] / current_price - 1)
            row.append(self.df['high'].iloc[i] / current_price - 1)
            row.append(self.df['low'].iloc[i] / current_price - 1)
            row.append(self.df['close'].iloc[i] / current_price - 1)
            row.append(np.log1p(self.df['volume'].iloc[i]))

            for col in self.feature_cols:
                row.append(self.df[col].iloc[i])

            obs.extend(row)

        # Add position info
        obs.append(self.position / self.max_position)
        obs.append(self.balance / self.initial_balance - 1)

        # Unrealized P&L
        if self.position != 0:
            unrealized = self.position * (current_price - self.entry_price)
            obs.append(unrealized / self.initial_balance)
        else:
            obs.append(0)

        return np.array(obs, dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute action and return new state, reward

        Action mapping:
        0 = Sell/Short
        1 = Hold
        2 = Buy/Long
        """
        current_price = self.df['close'].iloc[self.current_step]
        prev_portfolio_value = self._portfolio_value()

        # Execute action
        if action == 0:  # Sell
            self._execute_trade(-1, current_price)
        elif action == 2:  # Buy
            self._execute_trade(1, current_price)
        # action == 1 is hold

        # Move to next step
        self.current_step += 1

        # Calculate reward
        new_portfolio_value = self._portfolio_value()
        reward = (new_portfolio_value - prev_portfolio_value) * self.reward_scaling

        # Check if done
        terminated = self.current_step >= len(self.df) - 1
        truncated = False

        # Info
        info = {
            'portfolio_value': new_portfolio_value,
            'position': self.position,
            'total_trades': self.total_trades,
            'total_profit': self.total_profit
        }

        return self._get_observation(), reward, terminated, truncated, info

    def _execute_trade(self, direction: int, price: float):
        """Execute a trade"""
        # Determine new position
        if direction == 1:  # Buy
            new_position = min(self.position + 1, self.max_position)
        else:  # Sell
            new_position = max(self.position - 1, -self.max_position)

        # Calculate position change
        position_change = new_position - self.position

        if position_change != 0:
            # Transaction cost
            cost = abs(position_change) * price * self.transaction_cost
            self.balance -= cost

            # Update position
            if self.position == 0:
                self.entry_price = price
            elif new_position == 0:
                # Closing position
                pnl = self.position * (price - self.entry_price)
                self.total_profit += pnl
                self.balance += pnl
                self.entry_price = 0

            self.position = new_position
            self.total_trades += 1

    def _portfolio_value(self) -> float:
        """Calculate total portfolio value"""
        current_price = self.df['close'].iloc[self.current_step]
        unrealized = self.position * (current_price - self.entry_price) if self.position != 0 else 0
        return self.balance + unrealized


class ContinuousTradingEnv(TradingEnv):
    """
    Continuous action space version

    Agent outputs target position directly
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Continuous action: target position as fraction of max
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Action is target position fraction"""
        current_price = self.df['close'].iloc[self.current_step]
        prev_portfolio_value = self._portfolio_value()

        # Convert action to target position
        target_position = int(action[0] * self.max_position)
        target_position = np.clip(target_position, -self.max_position, self.max_position)

        # Execute trades to reach target
        position_change = target_position - self.position

        if position_change != 0:
            cost = abs(position_change) * current_price * self.transaction_cost
            self.balance -= cost

            if self.position == 0:
                self.entry_price = current_price
            elif target_position == 0:
                pnl = self.position * (current_price - self.entry_price)
                self.total_profit += pnl
                self.balance += pnl
                self.entry_price = 0
            elif np.sign(target_position) != np.sign(self.position):
                # Reversing position
                pnl = self.position * (current_price - self.entry_price)
                self.total_profit += pnl
                self.balance += pnl
                self.entry_price = current_price

            self.position = target_position
            self.total_trades += 1

        self.current_step += 1

        new_portfolio_value = self._portfolio_value()
        reward = (new_portfolio_value - prev_portfolio_value) * self.reward_scaling

        terminated = self.current_step >= len(self.df) - 1

        info = {
            'portfolio_value': new_portfolio_value,
            'position': self.position,
            'total_trades': self.total_trades
        }

        return self._get_observation(), reward, terminated, False, info
```

### Training RL Agents

```python
from stable_baselines3 import PPO, A2C, DQN, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

def train_ppo_agent(df: pd.DataFrame,
                    total_timesteps: int = 100000,
                    learning_rate: float = 3e-4,
                    n_steps: int = 2048,
                    batch_size: int = 64,
                    n_epochs: int = 10,
                    gamma: float = 0.99) -> PPO:
    """
    Train PPO agent for trading

    PPO is stable and works well for trading

    Parameters:
    -----------
    df : Feature DataFrame
    total_timesteps : Training steps
    learning_rate : Adam learning rate
    n_steps : Steps per update
    batch_size : Minibatch size
    n_epochs : Epochs per update
    gamma : Discount factor

    Returns:
    --------
    Trained PPO model
    """
    # Create environment
    env = DummyVecEnv([lambda: TradingEnv(df)])

    # Create model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        verbose=1,
        tensorboard_log="./ppo_trading_logs/"
    )

    # Train
    model.learn(total_timesteps=total_timesteps)

    return model


def train_dqn_agent(df: pd.DataFrame,
                    total_timesteps: int = 100000,
                    learning_rate: float = 1e-4,
                    buffer_size: int = 100000,
                    exploration_fraction: float = 0.1,
                    exploration_final_eps: float = 0.02) -> DQN:
    """
    Train DQN agent for trading

    Good for discrete action spaces
    """
    env = DummyVecEnv([lambda: TradingEnv(df)])

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        exploration_fraction=exploration_fraction,
        exploration_final_eps=exploration_final_eps,
        verbose=1
    )

    model.learn(total_timesteps=total_timesteps)

    return model


def train_sac_agent(df: pd.DataFrame,
                    total_timesteps: int = 100000,
                    learning_rate: float = 3e-4,
                    buffer_size: int = 100000,
                    batch_size: int = 256) -> SAC:
    """
    Train SAC agent for continuous action space

    SAC is good for continuous position sizing
    """
    env = DummyVecEnv([lambda: ContinuousTradingEnv(df)])

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        verbose=1
    )

    model.learn(total_timesteps=total_timesteps)

    return model
```

### Custom Policy Networks

```python
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class LSTMExtractor(BaseFeaturesExtractor):
    """
    LSTM feature extractor for time series

    Better for capturing temporal patterns
    """

    def __init__(self,
                 observation_space: spaces.Box,
                 features_dim: int = 64,
                 lstm_hidden: int = 128,
                 lstm_layers: int = 2):
        super().__init__(observation_space, features_dim)

        n_input = observation_space.shape[0]

        self.lstm = nn.LSTM(
            input_size=n_input,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True
        )

        self.linear = nn.Linear(lstm_hidden, features_dim)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Reshape for LSTM (batch, seq, features)
        x = observations.unsqueeze(1)
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]  # Last hidden state
        x = self.linear(x)
        return x


class AttentionExtractor(BaseFeaturesExtractor):
    """
    Self-attention feature extractor

    Captures important time steps
    """

    def __init__(self,
                 observation_space: spaces.Box,
                 features_dim: int = 64,
                 n_heads: int = 4):
        super().__init__(observation_space, features_dim)

        n_input = observation_space.shape[0]

        self.attention = nn.MultiheadAttention(
            embed_dim=n_input,
            num_heads=n_heads,
            batch_first=True
        )

        self.linear = nn.Sequential(
            nn.Linear(n_input, 128),
            nn.ReLU(),
            nn.Linear(128, features_dim)
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = observations.unsqueeze(1)
        attn_out, _ = self.attention(x, x, x)
        x = attn_out.squeeze(1)
        x = self.linear(x)
        return x
```

---

## Reward Engineering

### Advanced Reward Functions

```python
def sharpe_reward(returns: np.ndarray,
                  risk_free: float = 0.0,
                  window: int = 20) -> float:
    """
    Sharpe ratio based reward

    Encourages risk-adjusted returns
    """
    if len(returns) < window:
        return 0

    recent_returns = returns[-window:]
    mean_return = np.mean(recent_returns)
    std_return = np.std(recent_returns) + 1e-8

    sharpe = (mean_return - risk_free) / std_return
    return sharpe


def sortino_reward(returns: np.ndarray,
                   target: float = 0.0,
                   window: int = 20) -> float:
    """
    Sortino ratio reward

    Only penalizes downside volatility
    """
    if len(returns) < window:
        return 0

    recent_returns = returns[-window:]
    mean_return = np.mean(recent_returns)

    downside = recent_returns[recent_returns < target]
    downside_std = np.std(downside) + 1e-8 if len(downside) > 0 else 1e-8

    sortino = (mean_return - target) / downside_std
    return sortino


def risk_adjusted_reward(pnl: float,
                         position: int,
                         max_position: int,
                         drawdown: float,
                         max_drawdown_penalty: float = 0.5) -> float:
    """
    Composite reward with risk penalties

    Parameters:
    -----------
    pnl : Period P&L
    position : Current position
    max_position : Maximum allowed position
    drawdown : Current drawdown from peak
    max_drawdown_penalty : Penalty weight for drawdown
    """
    # Base reward: P&L
    reward = pnl

    # Position concentration penalty
    position_ratio = abs(position) / max_position
    concentration_penalty = 0.1 * position_ratio ** 2
    reward -= concentration_penalty

    # Drawdown penalty
    if drawdown < -0.05:  # More than 5% drawdown
        dd_penalty = max_drawdown_penalty * abs(drawdown)
        reward -= dd_penalty

    return reward
```

---

## Adapting for Futures

### Futures RL Environment

```python
class FuturesTradingEnv(TradingEnv):
    """
    RL environment adapted for futures

    Additional features:
    - Contract rolling
    - Margin requirements
    - Overnight positions
    """

    def __init__(self,
                 df: pd.DataFrame,
                 contract_size: float = 50.0,
                 margin_requirement: float = 0.1,
                 overnight_cost: float = 0.0001,
                 **kwargs):
        """
        Parameters:
        -----------
        contract_size : Dollar value per point
        margin_requirement : Initial margin as fraction
        overnight_cost : Cost to hold overnight
        """
        super().__init__(df, **kwargs)

        self.contract_size = contract_size
        self.margin_requirement = margin_requirement
        self.overnight_cost = overnight_cost

    def _execute_trade(self, direction: int, price: float):
        """Execute futures trade with margin"""
        if direction == 1:
            new_position = min(self.position + 1, self.max_position)
        else:
            new_position = max(self.position - 1, -self.max_position)

        position_change = new_position - self.position

        if position_change != 0:
            # Check margin
            required_margin = abs(new_position) * price * self.contract_size * self.margin_requirement

            if required_margin > self.balance:
                return  # Can't afford position

            # Transaction cost (per contract)
            cost = abs(position_change) * self.transaction_cost * price * self.contract_size
            self.balance -= cost

            # P&L on existing position
            if self.position != 0 and new_position == 0:
                pnl = self.position * (price - self.entry_price) * self.contract_size
                self.balance += pnl
                self.total_profit += pnl
                self.entry_price = 0
            elif self.position == 0:
                self.entry_price = price

            self.position = new_position
            self.total_trades += 1

    def _portfolio_value(self) -> float:
        """Portfolio value for futures"""
        current_price = self.df['close'].iloc[self.current_step]

        if self.position != 0:
            unrealized = self.position * (current_price - self.entry_price) * self.contract_size
        else:
            unrealized = 0

        return self.balance + unrealized

    def _apply_overnight_cost(self):
        """Apply cost for holding positions overnight"""
        if self.position != 0:
            cost = abs(self.position) * self.overnight_cost * self.balance
            self.balance -= cost
```

---

## Recommended Parameters

### Algorithm Selection

| Algorithm | Action Space | Pros | Cons |
|-----------|-------------|------|------|
| PPO | Discrete/Continuous | Stable, reliable | Slower convergence |
| DQN | Discrete | Simple, effective | Can't do continuous |
| SAC | Continuous | Sample efficient | More complex |
| A2C | Discrete/Continuous | Fast | High variance |
| TD3 | Continuous | Addresses overestimation | Requires tuning |

### Hyperparameters

| Parameter | PPO | DQN | SAC |
|-----------|-----|-----|-----|
| Learning Rate | 3e-4 | 1e-4 | 3e-4 |
| Batch Size | 64 | 32 | 256 |
| Buffer Size | N/A | 100k | 100k |
| Gamma | 0.99 | 0.99 | 0.99 |
| Training Steps | 100k-1M | 100k-500k | 100k-500k |

### State Features

Include these in state:
- Price returns (normalized)
- Technical indicators (RSI, MACD, etc.)
- Volume (log-transformed)
- Current position
- Unrealized P&L
- Time features (hour, day of week)

---

## Advantages

1. **End-to-end optimization**: Learns complete trading policy
2. **Adapts to costs**: Learns to minimize transaction costs
3. **Position sizing**: Learns optimal sizing
4. **No labels needed**: Learns from rewards
5. **Handles sequential decisions**: Natural fit for trading

## Limitations

1. **Sample efficiency**: Needs lots of data
2. **Overfitting**: Can overfit to training period
3. **Reward hacking**: May find unintended shortcuts
4. **Non-stationary**: Markets change
5. **Compute intensive**: Training is slow

---

## Common Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Wrong reward | Agent optimizes wrong objective | Reward = actual P&L minus costs |
| Look-ahead bias | Uses future info in state | Careful feature engineering |
| No transaction costs | Unrealistic results | Include realistic costs |
| Overfitting | Great backtest, poor live | Use proper train/val/test split |
| Bad normalization | Unstable training | Normalize all features |

---

## References

1. FinRL - github.com/AI4Finance-Foundation/FinRL

2. Stable-Baselines3 documentation

3. Schulman, J. et al. (2017) - "Proximal Policy Optimization Algorithms"

4. Mnih, V. et al. (2015) - "Human-level control through deep reinforcement learning"

5. Haarnoja, T. et al. (2018) - "Soft Actor-Critic"
