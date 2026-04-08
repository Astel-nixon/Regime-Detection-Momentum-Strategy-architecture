import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Fetch Binance daily klines
def get_prices(symbol="BTCUSDT", interval="1d", limit=1000):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(url, params=params)
    
    df = pd.DataFrame(r.json(), columns=[
        "open_time","open","high","low","close","volume",
        "close_time","quote_vol","trades","taker_base","taker_quote","ignore"
    ])
    df["date"]  = pd.to_datetime(df["open_time"], unit="ms")
    
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    return df[["date", "open", "high", "low", "close", "volume"]].copy()

# Generate MA crossover signal
def add_signals(df, fast=50, slow=200):
    df = df.copy()
    df["ma_fast"] = df["close"].rolling(fast).mean()
    df["ma_slow"] = df["close"].rolling(slow).mean()

    # 1 = long, 0 = flat
    df["signal"] = 0
    df.loc[df["close"] > df["ma_fast"], "signal"] = 1
    df.loc[df["ma_fast"] < df["ma_slow"], "signal"] = 0

    # Shift signal to avoid lookahead bias
    df["signal"] = df["signal"].shift(1)
    return df

# Vectorized backtest
def backtest(df, capital=100000):
    df = df.copy().dropna()
    df["returns"] = df["close"].pct_change()
    
    # Strategy returns = signal * market returns
    df["strat_returns"] = df["signal"] * df["returns"]

    # Deduct 10bps transaction cost on position changes
    df["trade"] = df["signal"].diff().abs()
    df["strat_returns"] -= (df["trade"] * 0.001)

    df["equity"] = capital * (1 + df["strat_returns"]).cumprod()
    df["bah"]    = capital * (1 + df["returns"]).cumprod() 
    return df

def print_metrics(df):
    eq = df["equity"].dropna()
    ret = df["strat_returns"].dropna()

    total_ret = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
    sharpe    = (ret.mean() / ret.std()) * np.sqrt(365)
    max_dd    = ((eq - eq.cummax()) / eq.cummax()).min() * 100

    print(f"Total Return: {total_ret:.1f}%")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd:.1f}%")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    df = get_prices()
    df = add_signals(df)
    df = backtest(df)
    
    print_metrics(df)
    df.to_csv("data/btc_daily.csv", index=False)