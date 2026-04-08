import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import time
import os

# Data Fetching

def fetch_ohlcv(symbol="BTCUSDT", interval="1d",
                start_date="2020-01-01", end_date="2024-01-01"):
    """Pulls daily candles from Binance spot API with pagination."""
    url   = "https://api.binance.com/api/v3/klines"
    start = int(datetime.strptime(start_date, "%Y-%m-%d")
                .replace(tzinfo=timezone.utc).timestamp() * 1000)
    end   = int(datetime.strptime(end_date, "%Y-%m-%d")
                .replace(tzinfo=timezone.utc).timestamp() * 1000)

    rows, cursor = [], start
    while cursor < end:
        resp = requests.get(url, params={
            "symbol": symbol, "interval": interval,
            "startTime": cursor, "endTime": end, "limit": 1000
        }, timeout=10)
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + 1
        time.sleep(0.2)

    df = pd.DataFrame(rows, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qvol","trades","tb_base","tb_quote","ignore"
    ])
    df["date"]   = pd.to_datetime(df["open_time"], unit="ms")
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)

    return df[["date","open","high","low","close","volume"]].reset_index(drop=True)

def load_or_fetch(symbol="BTCUSDT", start_date="2020-01-01",
                  end_date="2024-01-01", cache_dir="data/"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{symbol}_daily.csv")

    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        df = fetch_ohlcv(symbol, "1d", start_date, end_date)
        df.to_csv(path, index=False)

    return df

# Feature Engineering

def add_features(df, vol_window=10, rsi_period=14):
    df = df.copy()

    df["returns"]      = df["close"].pct_change()
    df["log_ret"]      = np.log(df["close"]).diff()
    df["realised_vol"] = df["log_ret"].rolling(vol_window).std()
    df["range_norm"]   = (df["high"] - df["low"]) / df["close"]
    df["vol_change"]   = df["volume"].pct_change().rolling(5).mean()

    # ATR
    hl   = df["high"] - df["low"]
    hc   = (df["high"] - df["close"].shift(1)).abs()
    lc   = (df["low"]  - df["close"].shift(1)).abs()
    df["atr"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()

    # RSI
    delta      = df["close"].diff()
    gain       = delta.clip(lower=0).rolling(rsi_period).mean()
    loss       = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs         = gain / loss.replace(0, np.nan)
    df["rsi"]  = 100 - (100 / (1 + rs))

    for w in [20, 50, 100, 200]:
        df[f"ma{w}"] = df["close"].rolling(w).mean()

    return df.dropna().reset_index(drop=True)

# Performance Metrics

def compute_metrics(equity: pd.Series, returns: pd.Series,
                    periods_per_year=365) -> dict:
    # Convert to numpy arrays for faster matrix math
    eq  = equity.dropna().values
    ret = returns.dropna().values

    total_ret   = (eq[-1] / eq[0] - 1) * 100
    ann_ret     = ((eq[-1] / eq[0]) ** (periods_per_year / len(ret)) - 1) * 100
    sharpe      = ret.mean() / ret.std() * np.sqrt(periods_per_year) if ret.std() > 0 else 0
    
    downside    = ret[ret < 0]
    sortino     = ret.mean() / downside.std() * np.sqrt(periods_per_year) if len(downside) > 1 else 0
    
    roll_max    = np.maximum.accumulate(eq)
    drawdowns   = (eq - roll_max) / roll_max
    max_dd      = drawdowns.min() * 100
    calmar      = ann_ret / abs(max_dd) if max_dd != 0 else 0
    vol         = ret.std() * np.sqrt(periods_per_year) * 100

    return {
        "total_return_pct":   round(total_ret, 2),
        "ann_return_pct":     round(ann_ret, 2),
        "sharpe":             round(sharpe, 3),
        "sortino":            round(sortino, 3),
        "calmar":             round(calmar, 3),
        "max_drawdown_pct":   round(max_dd, 2),
        "ann_volatility_pct": round(vol, 2),
    }

def print_metrics(metrics: dict, label=""):
    label_str = f" [{label}]" if label else ""
    print(f"\nPerformance{label_str}")
    print("-" * 40)
    for k, v in metrics.items():
        print(f"{k:<20}: {v}")