# Stock Index Predictor

A production-ready Streamlit application that predicts monthly log returns for four major U.S. stock indices using a **Conditional LSTM** neural network, and manages a virtual portfolio through three configurable trading strategies.

Built as a direct extension of my undergraduate thesis on deep learning for stock market prediction.

---

## Overview

The model predicts whether each index will rise or fall next month, and by how much. Based on those signals, one of three trading strategies allocates capital across the indices. Portfolio state, trade history, and performance metrics persist across sessions.

**Indices:** DJA · GSPC · IXIC · NYA
**Forecasting horizon:** Monthly
**Prediction target:** Next month's log return

---

## Architecture

### Conditional LSTM

A multi-index LSTM that learns shared market dynamics across all four indices simultaneously. Each index is assigned a learnable embedding vector that initialises both the hidden state and cell state of the LSTM — conditioning the model's behaviour per index without requiring separate models.

```
Index ID ──► Embedding ──► Linear projection ──► (h₀, c₀)
Features ──► LSTM ──► FC(1) ──► Predicted log return
```

### Features (18 total)

Engineered from monthly OHLCV data resampled from daily Yahoo Finance prices:

| Feature | Description |
|---|---|
| Open, High, Low, Close, Adjusted_close, Volume | Raw monthly OHLCV |
| Log_Returns | Single-period monthly log return |
| Log_Returns_2 / 4 / 6 | Multi-period log returns|
| Volatility | 3-month rolling std of log returns |
| RSI_6 | RSI with period 6|
| SMA\_2 / 6 / 12 | Simple moving averages |
| EMA\_2 / 6 | Exponential moving averages |
| MA\_Crossover | Binary signal: SMA\_2 > SMA\_6 |

### Training splits

| Split | Period |
|---|---|
| Training | Jan 2006 → Nov 2019 |
| Validation | Dec 2019 → Aug 2022 |

The `StandardScaler` is fitted on training data only and reused for all subsequent inference — no data leakage.

---

## Model Hyperparameters

The model hyperparameters are **not included in this repository**.

Arriving at the final configuration required extensive experimentation, iterative tuning, and significant compute time as part of a formal academic research process. Sharing them publicly would undermine the research effort behind this work.

If you are a researcher, collaborator, or are genuinely interested in replicating the results, feel free to reach out directly via **[LinkedIn](https://www.linkedin.com/in/jason-marinopoulos)** or open a GitHub issue. I am happy to discuss the methodology and share details in the right context.


**To allow the app to run out of the box, a set of placeholder hyperparameters has been provided in config.example.py. These values will allow the model to train and the full application to function, but they are not the values used in the thesis and will not reproduce the original results. They are intentionally different. Copy the file to get started:**

```
copy config.example.py model_config.py
```

---

## Trading Strategies

All three strategies use the same signal: buy indices predicted to have a **positive log return** next month, reduce or exit positions in those predicted negative.

| Strategy | Sell logic | Cash deployed | Character |
|---|---|---|---|
| **Full Rebalancing** | Liquidate 100% of everything | 100% | Most aggressive |
| **Fixed Percentage** | Exit only predicted losers | 50% of cash | Most conservative |
| **Hybrid** | Sell 50% of predicted losers | 75% of cash | Balanced |

- Transaction fee: **0.1%** per trade (applied on both buys and sells)
- Whole shares only — no fractional purchases
- Starting capital: **$100,000**

---

## Application Pages

| Page | Description |
|---|---|
| **Dashboard** | Portfolio value over time, current positions, key metrics |
| **Train Model** | Downloads data, engineers features, trains and saves the model |
| **Predict & Trade** | Live predictions, next-month portfolio projection with tax estimate, trade execution |
| **Performance** | Sharpe ratio, Sortino ratio, max drawdown, full trade log with CSV export |

---

## Project Structure

```
stock_app/
├── app.py                # Streamlit application (4 pages)
├── features.py           # Feature engineering
├── model.py              # ConditionalLSTM definition, training, save/load utilities
├── train.py              # Full training pipeline
├── inference.py          # Live prediction using yfinance data
├── strategy.py           # Three trading strategies + next-month portfolio projection
├── portfolio_state.py    # JSON-based portfolio persistence between sessions
├── config.example.py     # Hyperparameter template — copy to model_config.py
├── requirements.txt
├── .gitignore
├── models/               # Auto-created after training (not tracked by git)
│   ├── conditional_lstm.pt
│   ├── scalers.pkl
│   └── meta.pkl
└── portfolio/            # Auto-created on first trade (not tracked by git)
    ├── state.json
    └── history.json
```

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/JasonMar1/stock-index-predictor-app.git
cd stock-index-predictor

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your hyperparameter config
copy config.example.py model_config.py

# 5. Run the app
streamlit run app.py
```

---

## Usage

### Step 1 — Train the model
Go to **Train Model** → click **Train Model**.

Downloads historical data for all four indices via `yfinance`, engineers all features, and trains the Conditional LSTM. Takes approximately 2–5 minutes on CPU. Saves weights, scaler, and metadata to `models/`.

### Step 2 — Predict and trade
Go to **Predict & Trade**:
1. Choose a strategy
2. Click **Run Prediction** — fetches live data and generates next-month signals for all four indices
3. Review the prediction cards (signal, predicted % move, data cutoff, target month)
4. Review the next-month portfolio projection including gross gain, tax estimate, and net gain
5. Click **Execute Trades** — applies the strategy and persists the updated portfolio

### Step 3 — Monitor performance
Go to **Performance** to track portfolio value over time, annualised return, Sharpe ratio, Sortino ratio, max drawdown, and download the full trade log as CSV.

---

## Disclaimer

This application is for **academic and research purposes only**. It was developed as part of my academic thesis and should not be interpreted as financial advice. Historical performance does not guarantee future investment results.