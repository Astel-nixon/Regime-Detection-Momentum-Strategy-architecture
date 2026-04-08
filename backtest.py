import os
import warnings
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from utils import load_or_fetch, add_features, compute_metrics, print_metrics

warnings.filterwarnings("ignore")

CFG = {
    "symbol": "BTCUSDT",
    "capital": 100_000,
    "fee": 0.001,
    "target_vol": 0.05,
    "atr_multiplier": 2.0,
    "rsi_min": 40,
    "rsi_max": 75
}

def detect_regimes(df, n_components=2):
    features = df[["log_ret", "realised_vol", "range_norm"]].values
    X = StandardScaler().fit_transform(features)
    
    hmm = GaussianHMM(n_components=n_components, covariance_type="full", random_state=42)
    df["regime"] = hmm.fit_predict(X)
    
    regime_vols = df.groupby("regime")["realised_vol"].mean()
    trending_regime = regime_vols.idxmin()
    return df, trending_regime

def generate_signals(df, trending_regime):
    df["mom_signal"] = np.where((df["close"] > df["ma50"]) & (df["ma50"] > df["ma200"]), 1, 0)
    df["regime_ok"]  = np.where(df["regime"] == trending_regime, 1, 0)
    df["rsi_ok"]     = np.where((df["rsi"] > CFG["rsi_min"]) & (df["rsi"] < CFG["rsi_max"]), 1, 0)
    
    df["signal"] = df["mom_signal"] * df["regime_ok"] * df["rsi_ok"]
    df["signal"] = df["signal"].shift(1).fillna(0)
    return df

def run_backtest(df):
    capital = CFG["capital"]
    fee = CFG["fee"]
    
    equity = []
    trades = []
    
    in_position = False
    entry_price = 0.0
    position_size = 0.0
    highest_price = 0.0
    stop_loss = 0.0
    
    for i, row in df.iterrows():
        # 1. Check Stops (if in position)
        if in_position:
            highest_price = max(highest_price, row["high"])
            # Trail the stop up, but never down
            new_stop = highest_price - (row["atr"] * CFG["atr_multiplier"])
            stop_loss = max(stop_loss, new_stop)
            
            if row["low"] <= stop_loss:
                # Stop hit
                exit_price = stop_loss
                pnl = (exit_price - entry_price) / entry_price
                capital = capital * (1 + (pnl * position_size)) * (1 - fee)
                
                trades.append({"date": row["date"], "type": "stop", "pnl": pnl})
                in_position = False
                
        # 2. Check Entries (if flat)
        if not in_position and row["signal"] == 1:
            in_position = True
            entry_price = row["close"]
            highest_price = entry_price
            stop_loss = entry_price - (row["atr"] * CFG["atr_multiplier"])
            
            # Inverse Volatility Sizing
            current_vol = max(row["realised_vol"], 0.001) # prevent div by zero
            position_size = min(CFG["target_vol"] / current_vol, 1.0) # max 1x leverage
            
            capital *= (1 - fee) # Entry fee
            
        # 3. Mark to Market
        current_value = capital
        if in_position:
            unrealized_pnl = (row["close"] - entry_price) / entry_price
            current_value = capital * (1 + (unrealized_pnl * position_size))
            
        equity.append(current_value)
        
    df["equity"] = equity
    return df, pd.DataFrame(trades)

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    
    df = load_or_fetch(CFG["symbol"])
    df = add_features(df)
    
    df, trending_regime = detect_regimes(df)
    df = generate_signals(df, trending_regime)
    
    df, trades_df = run_backtest(df)
    
    df["returns"] = df["equity"].pct_change()
    metrics = compute_metrics(df["equity"], df["returns"])
    
    print_metrics(metrics, label=CFG["symbol"])