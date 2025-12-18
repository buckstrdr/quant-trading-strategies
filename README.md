# Quant Trading Strategies

A curated collection of quantitative trading strategies, indicators, and techniques with full Python implementations.

## Overview

This repository contains detailed documentation and working code for 30+ trading concepts, extracted from academic research, open-source projects, and proven systematic trading frameworks.

## Contents

### Systematic Trading Frameworks

| Document | Description |
|----------|-------------|
| [Rob Carver Systematic Trading](99_ideas/Rob_Carver_Systematic_Trading.md) | Complete pysystemtrade framework - forecasts, position sizing, IDM/FDM |
| [Intraday Systematic Trading](99_ideas/Intraday_Systematic_Trading.md) | Carver's framework adapted for minute bars, session management |

### Machine Learning for Trading

| Document | Description |
|----------|-------------|
| [Triple Barrier Method](99_ideas/Triple_Barrier_Method.md) | Lopez de Prado's labeling for ML |
| [Meta Labeling](99_ideas/Meta_Labeling.md) | Two-stage ML: direction + bet sizing |
| [Fractional Differentiation](99_ideas/Fractional_Differentiation.md) | Stationarity while preserving memory |
| [CUSUM Filters](99_ideas/CUSUM_Filters.md) | Event-driven sampling |
| [Structural Breaks](99_ideas/Structural_Breaks.md) | Regime change detection |
| [Purged Cross Validation](99_ideas/Purged_Cross_Validation.md) | Leak-free ML backtesting |
| [Feature Importance](99_ideas/Feature_Importance.md) | MDA, MDI, SFI methods |
| [Entropy Features](99_ideas/Entropy_Features.md) | Market microstructure signals |
| [Walkforward Analysis](99_ideas/Walkforward_Analysis.md) | Proper ML backtesting methodology |
| [Volatility Forecasting ML](99_ideas/Volatility_Forecasting_ML.md) | LSTM-GARCH hybrid models |
| [RL Trading Agents](99_ideas/RL_Trading_Agents.md) | PPO, DQN, SAC for trading |

### Market Microstructure

| Document | Description |
|----------|-------------|
| [Order Flow Imbalance](99_ideas/Order_Flow_Imbalance.md) | OFI, microprice, book imbalance |
| [Market Making Strategies](99_ideas/Market_Making_Strategies.md) | Avellaneda-Stoikov, inventory management |

### Technical Indicators & Timing

| Document | Description |
|----------|-------------|
| [RSRS Timing Indicator](99_ideas/RSRS_Timing_Indicator.md) | Resistance Support Relative Strength |
| [HHT Model Timing](99_ideas/HHT_Model_Timing.md) | Hilbert-Huang Transform |
| [Wavelet Analysis](99_ideas/Wavelet_Analysis_Timing.md) | Multi-resolution signal decomposition |
| [QRS Timing Signal](99_ideas/QRS_Timing_Signal.md) | Quantile-based regime switching |
| [ICU Moving Average](99_ideas/ICU_Moving_Average.md) | Improved adaptive MA |
| [Time Varying Sharpe](99_ideas/Time_Varying_Sharpe.md) | Dynamic risk-adjusted returns |
| [Intraday Momentum](99_ideas/Intraday_Momentum.md) | Session-based momentum patterns |
| [Diffusion Indicator](99_ideas/Diffusion_Indicator.md) | Breadth-based market timing |
| [Higher Moment Timing](99_ideas/Higher_Moment_Timing.md) | Skewness and kurtosis signals |
| [VIX Construction](99_ideas/VIX_Construction.md) | Volatility index calculation |
| [Heikin Ashi](99_ideas/Heikin_Ashi.md) | Noise-filtered candlesticks |

### Trading Strategies

| Document | Description |
|----------|-------------|
| [Dual Thrust](99_ideas/Dual_Thrust.md) | Range breakout strategy |
| [Pair Trading](99_ideas/Pair_Trading.md) | Cointegration-based stat arb |
| [Term Structure Trading](99_ideas/Term_Structure_Trading.md) | Futures carry and roll yield |

### Factor & Alternative Data

| Document | Description |
|----------|-------------|
| [Smart Money Factor](99_ideas/Smart_Money_Factor.md) | Institutional flow indicators |
| [Volume Price Resonance](99_ideas/Volume_Price_Resonance.md) | Volume-weighted momentum |

### Reference

| Document | Description |
|----------|-------------|
| [GitHub Quant Resources](99_ideas/GitHub_Quant_Resources.md) | Curated list of quant repos |

## Usage

Each document contains:
- Conceptual explanation
- Complete Python implementation
- Usage examples
- Key insights and adaptations for futures

Most implementations are designed for futures markets (ES, NQ, CL, GC) but can be adapted for other instruments.

## Requirements

```bash
pip install numpy pandas scipy scikit-learn torch arch statsmodels
```

Optional for specific strategies:
```bash
pip install stable-baselines3 gymnasium optuna yfinance
```

## Sources

Implementations extracted and adapted from:
- [pysystemtrade](https://github.com/robcarver17/pysystemtrade) - Rob Carver
- [mlfinlab](https://github.com/hudson-and-thames/mlfinlab) - Lopez de Prado
- [FinRL](https://github.com/AI4Finance-Foundation/FinRL) - RL agents
- [hftbacktest](https://github.com/nkaz001/hftbacktest) - Market microstructure
- [PyBroker](https://github.com/edtechre/pybroker) - ML backtesting
- [Qlib](https://github.com/microsoft/qlib) - Microsoft quant platform
- [QuantsPlaybook](https://github.com/hugo2046/QuantsPlaybook) - Chinese quant strategies

## License

Educational use. See individual source repositories for their licenses.

---

*Last updated: December 2024*
