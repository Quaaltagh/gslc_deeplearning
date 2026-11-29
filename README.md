# Hyperliquid (HYPE) Next-Day Return Forecasting with LSTM

An applied deep learning project that uses an LSTM network to forecast the next-day price of the Hyperliquid token (HYPE), evaluated honestly against naive baselines.

> **Disclaimer:** This is an educational project. Nothing here is investment advice.

**Notebook:** [`hype_lstm_returns.ipynb`](hype_lstm_returns.ipynb) · **Run in Colab:** [open notebook](PASTE_YOUR_COLAB_LINK_HERE)

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Recurrent neural networks (RNNs) are designed for sequential data, where the order of observations matters. Their gated variant, the **Long Short-Term Memory (LSTM)** network, keeps a cell state that is updated through input, forget and output gates. This lets it retain useful information over many time steps and mitigates the vanishing-gradient problem of plain RNNs.

Financial time series such as cryptocurrency prices are a natural testbed for LSTMs: they are sequential, noisy and heavily studied. They are also close to a random walk, so a model can easily look accurate on a price chart without having learned anything useful. This project therefore focuses on **rigorous evaluation**: a chronological split, no data leakage, multiple random seeds, and comparison against a naive baseline.

**Project goals**
- Apply an LSTM to a real-world forecasting problem (Hyperliquid's HYPE token).
- Test whether technical indicators improve the forecast over basic features.
- Report results honestly, including when the model does not beat the baseline.

## 2. Case Description

**Problem.** Predict the **next-day log return** of HYPE from the previous **30 days** of market data, then convert it to a next-day closing price:

```
price_t = price_(t-1) * exp(predicted_return_t)
```

**Task type:** time-series regression (one-step-ahead forecast).

**Why predict returns instead of prices?** Price levels are non-stationary. In an earlier experiment on Bitcoin, an LSTM trained on scaled price levels reached a test RMSE of about 9,310 USD versus about 1,830 USD for the naive baseline. Test prices had moved outside the range seen in training, and a scaled-price model cannot extrapolate. Log returns are roughly stationary, so the project was redesigned around them.

**Experiments.** Two LSTM variants with identical architecture and training setup, each trained with 5 random seeds:

| Variant | Input features |
|---|---|
| **LSTM basic** | LogReturn, VolChange (2 features) |
| **LSTM technical** | LogReturn, VolChange, C_MA7, C_MA30, RSI14, MACD, MACD_signal, BB_pctB, BB_width, Volatility7 (10 features) |

**Baseline.** Naive (price persistence): predicts a return of 0, i.e. tomorrow's price equals today's price.

## 3. Data Description

| Item | Description |
|---|---|
| Source | Yahoo Finance, downloaded with the `yfinance` library |
| Ticker | `HYPE32196-USD` |
| Frequency | Daily |
| Raw columns used | Close, Volume |
| Raw size | 730 rows, from 2024-11-29 (HYPE launch) to 2026-11-29 |
| After feature engineering | 701 rows (the first 29 days are lost to rolling-window warm-up) |

**Features.** All features use only data up to the day they describe, and all are ratios or percentages, so they are stationary.

| Feature | Meaning |
|---|---|
| LogReturn | Daily log return |
| VolChange | Change in log(1 + volume) |
| C_MA7, C_MA30 | Distance of close to the 7- and 30-day moving average (%) |
| RSI14 | 14-day Relative Strength Index, scaled to 0-1 |
| MACD, MACD_signal | MACD line and signal line, normalized by price |
| BB_pctB, BB_width | Position within the Bollinger Bands and band width |
| Volatility7 | 7-day rolling standard deviation of log return |

**Split and preprocessing**
- **Chronological split** (no shuffling): 70% train, 15% validation, 15% test, giving 490 / 105 / 106 days. The test period starts in mid-August 2026 and ends on 2026-11-29.
- **Windowing:** each sample uses the features of the 30 previous days to predict the log return of the next day (460 training, 105 validation and 106 test samples).
- **Scaling:** `StandardScaler` fitted on the training period only; the target return is divided by the training standard deviation.

**Data notes**
- HYPE has only about two years of history, so the test set is small (about 100 days) and metrics are noisy.
- Crypto trades 24/7, so the last row from Yahoo is the current, still-incomplete day. It is kept as-is in this version.
- Train and test periods fall in different market regimes: train prices range from about 10 to 59 USD, while test prices range from about 57 to 97 USD.

![HYPE close with train/val/test boundaries](images/close_and_split.png)

## 4. Performance Analysis

**Metrics**
- **RMSE / MAE (USD)** and **MAPE (%)** on the reconstructed next-day price.
- **R² on return (out-of-sample):** 0 means no better than predicting a zero return; negative means worse.
- **Directional accuracy (%):** share of days where the up/down direction is predicted correctly. It is compared with the majority-class rate (the share of up days in the test set: **55.7%**), not with 50%.

**Results on the test set** (mean over 5 seeds, standard deviation in parentheses)

| Model | RMSE ($) | MAE ($) | MAPE (%) | R² (return) | Dir. Acc. (%) |
|---|---|---|---|---|---|
| Naive (return = 0) | 3.027 | 2.234 | 2.837 | 0.000 | n/a |
| LSTM basic | 3.032 (0.003) | 2.232 (0.004) | 2.834 (0.005) | -0.003 (0.003) | 53.2 (2.2) |
| LSTM technical | 3.042 (0.007) | 2.243 (0.009) | 2.851 (0.010) | -0.013 (0.007) | 51.5 (3.6) |

![Forecast vs actual](images/forecast_vs_actual.png)

![Predicted vs actual return](images/return_scatter.png)

**Analysis**
1. **The LSTM does not beat the naive baseline.** RMSE is 3.027 for the baseline versus 3.032 (basic) and 3.042 (technical). R² on return is at or below zero, meaning the model is no better than predicting "no change".
2. **Direction is not predicted either.** Directional accuracy (53.2% and 51.5%) is below the 55.7% majority-class rate, and the standard deviation across seeds (2.2 and 3.6 points) is of the same size as the gaps between models.
3. **The forecast chart is misleading on its own.** The predicted price line almost overlaps the naive line and lags the actual price by one day. The return scatter plot shows predictions in a flat band close to zero, i.e. the model collapses toward predicting the mean.
4. **Technical indicators did not help.** The technical variant is slightly worse on most metrics and has higher variance across seeds. Several indicators (moving averages, Bollinger Bands, MACD) are derived from the same close price, so they add little new information.
5. **A tiny MAE edge is not evidence.** LSTM basic has a slightly lower MAE and MAPE than the baseline (2.232 vs 2.234), but the difference is smaller than the standard deviation across seeds, so it should not be read as an improvement.

**Conclusion.** The LSTM can be used to forecast HYPE's next-day closing price from the previous 30 days, but on the test data its error is not smaller than that of the baseline that simply reuses the previous day's price. The model therefore shows no accuracy improvement and cannot be relied on to forecast HYPE. This is consistent with daily crypto returns being close to a random walk.

**Limitations**
- Short history (about 2 years) and a small test set (about 100 days).
- Train and test periods come from different market regimes.
- A single asset, a single chronological split and a one-day horizon.
- Only price- and volume-derived features; no news, sentiment or on-chain data.

**Possible improvements:** more data and more assets, walk-forward validation, comparison with GRU or SimpleRNN, and forecasting **volatility** instead of direction, which is usually easier to learn because of volatility clustering.

## 5. Coding

### Repository structure
```
.
├── README.md
├── hype_lstm_returns.ipynb      # full notebook (data, features, training, evaluation)
├── requirements.txt
└── images/
    ├── close_and_split.png
    ├── forecast_vs_actual.png
    └── return_scatter.png
```

### How to run
1. Open the notebook in Google Colab (link at the top) or locally with Jupyter.
2. Run all cells. The first cell installs `yfinance`; TensorFlow, scikit-learn, pandas and matplotlib are preinstalled in Colab.
3. Training 5 seeds for both variants takes a few minutes on CPU.

Local installation:
```bash
pip install yfinance numpy pandas matplotlib scikit-learn tensorflow
```

### Key code

**Data download**
```python
raw = yf.download("HYPE32196-USD", start="2024-11-01", progress=False, auto_adjust=True)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)
raw = raw[["Close", "Volume"]].dropna()
```

**Stationary features (excerpt)**
```python
c, v = raw["Close"], raw["Volume"]
f = pd.DataFrame(index=raw.index)
f["LogReturn"] = np.log(c / c.shift(1))
f["VolChange"] = np.log1p(v).diff()
f["C_MA7"]  = c / c.rolling(7).mean() - 1
f["C_MA30"] = c / c.rolling(30).mean() - 1
# RSI14, MACD, MACD_signal, BB_pctB, BB_width and Volatility7 are computed the same way
data = pd.concat([c.rename("Close"), f], axis=1).dropna()
```

**Windowing (30 days of features to predict the next day's return)**
```python
def make_windows(F, start, end):
    X, y, idx = [], [], []
    for i in range(max(start, WINDOW), end):
        X.append(F[i-WINDOW:i]); y.append(ret[i]); idx.append(i)
    return np.array(X), np.array(y), np.array(idx)
```

**Model**
```python
def build_model(n_features):
    m = models.Sequential([
        layers.Input(shape=(WINDOW, n_features)),
        layers.LSTM(32, return_sequences=True), layers.Dropout(0.3),
        layers.LSTM(16), layers.Dropout(0.3),
        layers.Dense(8, activation="relu"), layers.Dense(1),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(5e-4), loss="mse")
    return m
```

**Training**
```python
es = callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
model.fit(Xtr, ytr / y_std, validation_data=(Xva, yva / y_std),
          epochs=100, batch_size=32, callbacks=[es], verbose=0)
```

**Price reconstruction and baseline**
```python
pred_price = prev_close * np.exp(pred_ret)   # LSTM forecast
naive_price = prev_close                      # baseline: return = 0
```

### Hyperparameters

| Setting | Value |
|---|---|
| Window | 30 days |
| Architecture | LSTM(32) → Dropout(0.3) → LSTM(16) → Dropout(0.3) → Dense(8, ReLU) → Dense(1) |
| Optimizer / loss | Adam (learning rate 5e-4) / MSE |
| Batch size | 32 |
| Early stopping | patience 15 on validation loss, best weights restored (training stopped after 16-24 epochs) |
| Seeds | 0, 1, 2, 3, 4 |

### Data source
Yahoo Finance, ticker `HYPE32196-USD`, accessed through the [`yfinance`](https://github.com/ranaroussi/yfinance) library.
