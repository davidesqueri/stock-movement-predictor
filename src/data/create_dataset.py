import re
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# Central output directory for all generated CSV datasets: <repo_root>/dataset/
DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"

# Feature columns used as model inputs (X).
# Defined once here so single-ticker and multi-ticker builders stay in sync.
FEATURE_COLS = [
    "log_return_1d", "return_5d", "lag_1d", "lag_2d", "lag_3d", "lag_4d",
    "sma_10_ratio", "sma_50_ratio", "volatility_10d",
    "high_low_pct", "volume_ratio", "rsi_14",
]


def is_valid_ticker(ticker: str) -> bool:
    """Check if a ticker has a valid format and returns recent market data."""
    if not ticker or not re.fullmatch(r"[A-Z0-9.\-^=]{1,12}", ticker):
        return False
    try:
        recent = yf.Ticker(ticker).history(period="5d")
        return not recent.empty
    except Exception:  # noqa: BLE001
        return False


def build_stock_dataset(ticker: str, start: str = "2020-01-01", horizon: int = 5):
    # 1. Download split/dividend-adjusted OHLCV data
    df = yf.download(ticker, start=start, interval="1d", auto_adjust=True, progress=False)
    # yfinance declares its return type as DataFrame | None
    if df is None or df.empty:
        raise ValueError(f"No historical data found for '{ticker}' starting from {start}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 2. Feature Engineering (inputs X)
    close_ratio_1d = df["Close"] / df["Close"].shift(1)
    df["log_return_1d"] = np.log(close_ratio_1d.where(close_ratio_1d > 0))
    df["return_5d"] = df["Close"].pct_change(5)
    df["lag_1d"] = df["log_return_1d"].shift(1)
    df["lag_2d"] = df["log_return_1d"].shift(2)
    df["lag_3d"] = df["log_return_1d"].shift(3)
    df["lag_4d"] = df["log_return_1d"].shift(4)

    df["sma_10_ratio"] = df["Close"] / df["Close"].rolling(10).mean()
    df["sma_50_ratio"] = df["Close"] / df["Close"].rolling(50).mean()

    df["volatility_10d"] = df["log_return_1d"].rolling(10).std()
    df["high_low_pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # 3. Target Variables (y)
    df["target_return"] = df["Close"].shift(-horizon) / df["Close"] - 1
    df["target_up"] = (df["target_return"] > 0).astype(int)

    # 4. Drop NaNs/infs and verify enough rows remain
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if df.empty:
        raise ValueError(
            f"Not enough historical data for '{ticker}' to compute 50-day indicators."
        )

    # 5. Split Features / Target chronologically (80/20)
    X = df[FEATURE_COLS]
    y = df["target_up"]

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    return df, X_train, X_test, y_train, y_test


def main():
    while True:
        ticker = input("Enter a stock ticker (e.g., NVDA, AAPL, BTC-USD) or 'q' to quit: ").strip().upper()

        if ticker == "Q":
            print("Exiting.")
            return

        print(f"Checking '{ticker}'...")
        if not is_valid_ticker(ticker):
            print(f"'{ticker}' is not a valid or active ticker. Please try again.\n")
            continue

        try:
            df, X_train, X_test, _y_train, _y_test = build_stock_dataset(
                ticker, start="2020-01-01", horizon=5
            )

            # Create the 'dataset' folder at the repo root if it doesn't exist yet
            DATASET_DIR.mkdir(parents=True, exist_ok=True)

            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", ticker).lower()
            filepath = DATASET_DIR / f"{safe_name}_training_dataset.csv"
            df.to_csv(filepath)

            print(f"Valid ticker! Saved {len(df)} rows to '{filepath}'.")
            print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
            break
        except ValueError as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
