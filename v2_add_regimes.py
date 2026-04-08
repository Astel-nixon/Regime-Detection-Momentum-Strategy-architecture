import pandas as pd
import numpy as np
import warnings
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

def build_features(df, vol_window=10):
    df = df.copy()
    df["returns"]      = df["close"].pct_change()
    df["log_ret"]      = np.log(df["close"]).diff()
    df["realised_vol"] = df["log_ret"].rolling(vol_window).std()
    df["range_norm"]   = (df["high"] - df["low"]) / df["close"]
    
    return df.dropna().reset_index(drop=True)

def fit_hmm(df, n_components=2):
    features = df[["log_ret", "realised_vol", "range_norm"]].values
    
    # Standardize features before fitting
    X = StandardScaler().fit_transform(features)
    
    model = GaussianHMM(
        n_components=n_components,
        covariance_type="full",
        n_iter=100,
        random_state=42
    )
    model.fit(X)
    
    regimes = model.predict(X)
    return regimes

def add_signals_v2(df, trending_regime, fast=50, slow=200):
    df = df.copy()
    df["ma_fast"] = df["close"].rolling(fast).mean()
    df["ma_slow"] = df["close"].rolling(slow).mean()

    # Base momentum
    df["mom_signal"] = 0
    df.loc[df["close"] > df["ma_fast"], "mom_signal"] = 1
    df.loc[df["ma_fast"] < df["ma_slow"], "mom_signal"] = 0

    # Regime filter (boolean converted to int 0/1)
    df["regime_filter"] = (df["regime"] == trending_regime).astype(int)

    # Combined signal
    df["signal"] = df["mom_signal"] * df["regime_filter"]
    df["signal"] = df["signal"].shift(1)

    return df

def backtest_v2(df, capital=100_000, fee=0.001):
    df = df.copy().dropna()
    df["strat_returns"] = df["signal"] * df["returns"]
    
    df["trade"] = df["signal"].diff().abs()
    df["strat_returns"] -= (df["trade"] * fee)

    df["equity"] = capital * (1 + df["strat_returns"]).cumprod()
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/btc_daily.csv", parse_dates=["date"])
    
    df = build_features(df)
    df["regime"] = fit_hmm(df, n_components=2)
    
    # Identify the trending regime heuristically (lowest realized vol)
    regime_vols = df.groupby("regime")["realised_vol"].mean()
    trending_regime = regime_vols.idxmin()
    
    df = add_signals_v2(df, trending_regime)
    df = backtest_v2(df)
    
    sharpe = (df["strat_returns"].mean() / df["strat_returns"].std()) * np.sqrt(365)
    print(f"v2 Sharpe Ratio: {sharpe:.2f}")
    df.to_csv("data/btc_with_regimes.csv", index=False)