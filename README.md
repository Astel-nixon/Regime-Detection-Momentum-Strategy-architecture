# Market Regime Detection via Hidden Markov Models

## Thesis
Simple moving average crossover strategies suffer from severe whipsaw drawdowns during non-trending (ranging/choppy) markets. This project aims to filter a naive dual-MA momentum signal by using an unsupervised machine learning model to probabilistically determine the current market regime. 

## Methodology
The pipeline consists of three sequential components:

1. **Feature Engineering:** Log returns, 10-day rolling realised volatility, and normalised daily ranges are calculated to capture price dynamics.
2. **Regime Classification:** A Gaussian Hidden Markov Model (HMM) fits the standardized features. The model isolates two unobserved states. The state exhibiting the lowest mean realised volatility is classified as the "Trending" regime.
3. **Execution Logic:** - Base Signal: Long when Close > MA50 and MA50 > MA200.
   - Filter 1: RSI must be between 40 and 75 (avoids buying exact tops).
   - Filter 2: HMM must classify the current day as "Trending".

## Risk Management (Path-Dependent)
The final backtest engine (`backtest.py`) steps away from pure Pandas vectorization to implement an event-driven loop capable of path-dependent risk controls:
- **Inverse Volatility Sizing:** Position size scales dynamically based on `target_vol / current_realised_vol` to maintain a constant risk profile.
- **Trailing Stop:** A dynamic Average True Range (ATR) stop-loss ratchets upward to protect open profits, forcing an exit if breached.

## Local Replication
1. Install dependencies: `pip install -r requirements.txt`
2. Run data fetch and baseline momentum strategy: `python v1_simple_momentum.py`
3. Generate regime classifications: `python v2_add_regimes.py`
4. Run the full path-dependent simulation: `python backtest.py`

*(Note: Ensure HMM features are scaled prior to fitting to prevent variance magnitude bias).*