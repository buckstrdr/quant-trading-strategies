# GitHub Quant Trading Resources

A curated collection of valuable open-source quantitative trading repositories.

---

## Backtesting Frameworks

### Production-Ready

| Repository | Stars | Description |
|------------|-------|-------------|
| [pysystemtrade](https://github.com/robcarver17/pysystemtrade) | 2.5k+ | Rob Carver's systematic futures trading system. Full automation with Interactive Brokers. Based on his book "Systematic Trading". |
| [Backtesting.py](https://github.com/kernc/backtesting.py) | 5k+ | Lightweight, fast Python backtesting. Works with any OHLC data. |
| [vectorbt](https://github.com/polakowo/vectorbt) | 4k+ | Blazing fast backtesting with NumPy/Numba. Test 10,000+ strategies in seconds. |
| [PyBroker](https://github.com/edtechre/pybroker) | 2k+ | ML-focused backtesting with walkforward analysis. Numba-accelerated. |
| [Zipline](https://github.com/quantopian/zipline) | 17k+ | Quantopian's backtester. Event-driven, Pythonic API. |
| [backtrader](https://github.com/mementum/backtrader) | 13k+ | Feature-rich backtesting library. Large community. |

### High-Frequency Trading

| Repository | Stars | Description |
|------------|-------|-------------|
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | 3.3k+ | HFT backtesting with order book simulation. Accounts for queue position, latency. Full tick data. |
| [LEAN](https://github.com/QuantConnect/Lean) | 9k+ | QuantConnect's algo trading engine. Supports stocks, futures, options, forex, crypto. |

---

## Machine Learning for Trading

### Comprehensive Platforms

| Repository | Stars | Description |
|------------|-------|-------------|
| [Qlib](https://github.com/microsoft/qlib) | 15k+ | Microsoft's AI-oriented quant platform. LSTM, GRU, Transformer, LightGBM, XGBoost, TabNet. Supports RL. |
| [machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) | 13k+ | Code for Stefan Jansen's book. Covers everything: linear models to deep RL. |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | 10k+ | Deep RL for trading. DQN, DDPG, PPO, SAC, A2C, TD3. Stock, crypto, HFT, portfolio allocation. |

### Deep Learning Models

| Repository | Description |
|------------|-------------|
| [awesome-deep-trading](https://github.com/cbailes/awesome-deep-trading) | Curated list of ML trading resources |
| [LSTM_GARCH](https://github.com/tlemenestrel/LSTM_GARCH) | Hybrid LSTM-GARCH volatility forecasting |
| [DeepLOB](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books) | CNN for limit order book prediction |

### Reinforcement Learning

| Repository | Description |
|------------|-------------|
| [FinRL-DeepSeek](https://github.com/benstaf/FinRL_DeepSeek) | LLM-infused risk-sensitive RL trading |
| [DeepRL-trade](https://github.com/ebrahimpichka/DeepRL-trade) | PPO and DQN trading agents |
| [PrimoGPT](https://github.com/ivebotunac/PrimoGPT) | NLP + Deep RL trading system |

---

## Strategy Collections

### Multi-Strategy Repos

| Repository | Stars | Strategies |
|------------|-------|------------|
| [je-suis-tm/quant-trading](https://github.com/je-suis-tm/quant-trading) | 8.7k | 17 strategies: Dual Thrust, Pair Trading, London Breakout, Heikin-Ashi, MACD, RSI, Bollinger, VIX Calculator, Monte Carlo |
| [awesome-systematic-trading](https://github.com/wangzhe3224/awesome-systematic-trading) | 3k+ | Curated list of systematic trading resources |
| [paperswithbacktest](https://github.com/paperswithbacktest/awesome-systematic-trading) | 1k+ | Academic strategies with backtests |
| [best-of-algorithmic-trading](https://github.com/merovinh/best-of-algorithmic-trading) | 500+ | Ranked list of algo trading tools |

### Factor Investing

| Repository | Description |
|------------|-------------|
| [Algorithmic-Trading-In-Python](https://github.com/cengizozel/Algorithmic-Trading-In-Python) | Momentum, Value, Quality factor strategies |
| [Quantitative-Momentum-Strategy](https://github.com/ayush0801/Quantitaive-Momentum-Strategy) | HQM Score momentum with 80-20 principle |

---

## Market Microstructure

### Order Flow & LOB

| Repository | Stars | Description |
|------------|-------|-------------|
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | 3.3k | Order book imbalance, market making examples |
| [OrderImbalance](https://github.com/shaileshkakkar/OrderImbalance) | 100+ | Order imbalance for futures (China, India) |
| [example-hftish](https://github.com/alpacahq/example-hftish) | 500+ | Alpaca's order book imbalance algorithm |
| [crobat](https://github.com/orderbooktools/crobat) | 200+ | LOB recording for microstructure research |
| [Orderflow](https://github.com/AndreaFerrante/Orderflow) | 100+ | Tick data reshaping for order flow analysis |

### Market Impact

| Repository | Description |
|------------|-------------|
| [Market-Impact-Model](https://github.com/shubhamcodez/Market-Impact-Model) | Predicting price impact from order flow |
| [MTH9879-Market-Microstructure](https://github.com/gjimzhou/MTH9879-Market-Microstructure-Models) | Baruch MFE microstructure coursework |

---

## Volatility & Risk

### Volatility Forecasting

| Repository | Description |
|------------|-------------|
| [bitcoin_volatility_forecasting](https://github.com/chibui191/bitcoin_volatility_forecasting) | GARCH + LSTM for realized volatility |
| [LSTM_GARCH](https://github.com/tlemenestrel/LSTM_GARCH) | Hybrid model for vol forecasting |
| [arch](https://github.com/bashtage/arch) | ARCH/GARCH models in Python |

### Risk Management

| Repository | Description |
|------------|-------------|
| [pyfolio](https://github.com/quantopian/pyfolio) | Portfolio and risk analytics |
| [empyrical](https://github.com/quantopian/empyrical) | Common financial risk metrics |

---

## Data & Infrastructure

### Data Sources

| Repository | Description |
|------------|-------------|
| [yfinance](https://github.com/ranaroussi/yfinance) | Yahoo Finance data downloader |
| [ccxt](https://github.com/ccxt/ccxt) | 100+ crypto exchange APIs |
| [polygon-io](https://github.com/polygon-io) | Stock/options/forex data |

### Portfolio Analytics

| Repository | Stars | Description |
|------------|-------|-------------|
| [QuantLib](https://github.com/lballabio/QuantLib) | 6.6k | Quantitative finance C++ library |
| [ffn](https://github.com/pmorissette/ffn) | 2k+ | Financial functions for Python |
| [Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib) | 3k+ | Portfolio optimization library |

---

## Specialized Topics

### Options

| Repository | Description |
|------------|-------------|
| [QuantLib-Python](https://github.com/lballabio/QuantLib-SWIG) | Options pricing, Greeks |
| [vollib](https://github.com/vollib/vollib) | Options pricing (Black-Scholes, etc.) |
| [py_vollib](https://github.com/vollib/py_vollib) | Implied volatility calculations |

### Crypto

| Repository | Description |
|------------|-------------|
| [freqtrade](https://github.com/freqtrade/freqtrade) | Crypto trading bot framework |
| [Hummingbot](https://github.com/hummingbot/hummingbot) | Market making bot |
| [jesse](https://github.com/jesse-ai/jesse) | Crypto algo trading framework |

### NLP/Alternative Data

| Repository | Description |
|------------|-------------|
| [FinBERT](https://github.com/ProsusAI/finBERT) | Financial sentiment analysis |
| [SEC-Edgar](https://github.com/sec-edgar/sec-edgar) | SEC filings downloader |

---

## Educational

### Courses & Books

| Repository | Description |
|------------|-------------|
| [machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) | Stefan Jansen's ML trading book |
| [algorithmic-trading-python](https://github.com/nickmccullum/algorithmic-trading-python) | freeCodeCamp course code |
| [financial-machine-learning](https://github.com/firmai/financial-machine-learning) | Curated ML finance resources |

### Papers & Research

| Repository | Description |
|------------|-------------|
| [awesome-quant](https://github.com/wilsonfreitas/awesome-quant) | Curated quant resources |
| [awesome-ai-in-finance](https://github.com/georgezouq/awesome-ai-in-finance) | AI finance papers/code |

---

## Key Takeaways for Futures Trading

### Most Relevant Repos

1. **[pysystemtrade](https://github.com/robcarver17/pysystemtrade)** - Purpose-built for futures, IB integration
2. **[hftbacktest](https://github.com/nkaz001/hftbacktest)** - Order book simulation, HFT
3. **[Qlib](https://github.com/microsoft/qlib)** - State-of-the-art ML models
4. **[FinRL](https://github.com/AI4Finance-Foundation/FinRL)** - RL agents for trading
5. **[vectorbt](https://github.com/polakowo/vectorbt)** - Fast strategy optimization
6. **[je-suis-tm/quant-trading](https://github.com/je-suis-tm/quant-trading)** - Ready-to-use strategies

### Techniques to Implement

From these repos, consider implementing:

1. **Order Flow Imbalance** (hftbacktest) - Microstructure alpha
2. **LSTM Volatility Forecasting** - Better vol estimates
3. **PPO/DQN Trading Agents** (FinRL) - RL-based execution
4. **HQM Momentum Scoring** - Quality momentum
5. **Walkforward ML** (PyBroker) - Proper ML backtesting
6. **Market Making with LOB** (hftbacktest) - Spread capture

---

## Installation Quick Reference

```bash
# Backtesting
pip install backtesting vectorbt pybroker

# ML
pip install qlib torch tensorflow scikit-learn

# RL
pip install stable-baselines3 gym finrl

# Data
pip install yfinance ccxt pandas-datareader

# Risk/Analytics
pip install pyfolio empyrical ffn riskfolio-lib

# Volatility
pip install arch
```

---

*Last updated: December 2024*
