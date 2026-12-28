import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# Ensure the project root is on sys.path so this script can be run from anywhere
# (e.g. `python3 src/data/create_mixed_dataset.py` OR `cd src/data && python3 create_mixed_dataset.py`)
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.create_dataset import DATASET_DIR, FEATURE_COLS, build_stock_dataset

# Market & volatility regime features computed once from SPY and ^VIX and merged by Date.
MARKET_FEATURE_COLS = [
    "spy_return_5d",
    "spy_sma_50_ratio",
    "relative_return_5d",
    "vix_level",
    "vix_change_5d",
]

# Full feature list for the multi-ticker dataset (single-stock + market regime).
MIXED_FEATURE_COLS = FEATURE_COLS + MARKET_FEATURE_COLS

# Curated pool of 100 large-cap, liquid S&P 500 stocks spread across major sectors
# (Tech, Finance, Healthcare, Consumer, Energy, Industrials, Utilities, Materials, Telecom).
# Using a curated list avoids scraping fragility (e.g., Wikipedia HTML changes / 403s)
# while ensuring sector diversity and reliable Yahoo Finance history since 2020.
LARGE_CAP_TICKERS = [
    # Technology (20)
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AVGO", "ORCL", "CRM", "AMD", "ADBE",
    "INTC", "CSCO", "QCOM", "TXN", "IBM", "NOW", "INTU", "AMAT", "MU", "LRCX",
    # Financials (20)
    "JPM", "BAC", "WFC", "GS", "MS", "V", "MA", "BLK", "AXP", "C",
    "SCHW", "CB", "SPGI", "PGR", "ICE", "CME", "USB", "PNC", "TFC", "COF",
    # Healthcare (20)
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "AMGN",
    "BMY", "GILD", "ISRG", "SYK", "MDT", "CI", "CVS", "ELV", "REGN", "VRTX",
    # Consumer Discretionary & Staples (20)
    "AMZN", "TSLA", "HD", "MCD", "NKE", "COST", "WMT", "PG", "KO", "PEP",
    "LOW", "SBUX", "TGT", "BKNG", "TJX", "PM", "MO", "CL", "MDLZ", "KMB",
    # Energy, Industrials, Utilities, Materials & Telecom (20)
    "XOM", "CVX", "CAT", "HON", "UPS", "BA", "GE", "LMT", "DIS", "NFLX",
    "COP", "SLB", "EOG", "DE", "UNP", "RTX", "NEE", "LIN", "VZ", "T",
]


def _download_close_series(ticker: str, start: str) -> pd.Series:
    """Download adjusted daily Close series for a market index/ETF with normalized tz-naive Date index."""
    df = yf.download(ticker, start=start, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"No historical market data found for '{ticker}' starting from {start}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].copy()
    idx = pd.to_datetime(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    close.index.name = "Date"
    return close


def _build_market_features(start: str) -> pd.DataFrame:
    """Compute daily market/volatility regime features from SPY and ^VIX."""
    spy_close = _download_close_series("SPY", start=start)
    vix_close = _download_close_series("^VIX", start=start)

    market_df = pd.DataFrame(index=spy_close.index)
    market_df["spy_return_5d"] = spy_close.pct_change(5)
    market_df["spy_sma_50_ratio"] = spy_close / spy_close.rolling(50).mean()

    vix_df = pd.DataFrame(index=vix_close.index)
    vix_df["vix_level"] = vix_close
    vix_df["vix_change_5d"] = vix_close.pct_change(5)

    market_df = market_df.join(vix_df, how="inner")
    market_df = market_df.replace([np.inf, -np.inf], np.nan).dropna().reset_index()
    return market_df


def build_mixed_dataset(
    num_tickers: int,
    start: str = "2020-01-01",
    horizon: int = 5,
    train_ratio: float = 0.8,
    target_col: str = "target_up",
    seed: int | None = 42,
    save: bool = True,
    output_dir: Path = DATASET_DIR,
):
    """
    Build a combined, chronologically ordered dataset from `num_tickers` random
    large-cap stocks, split 80/20 by *date* (not by row count), and optionally
    save it as a CSV inside `dataset/`.

    Parameters
    ----------
    num_tickers : int
        How many distinct tickers to randomly sample from LARGE_CAP_TICKERS.
    start : str
        First date to download from Yahoo Finance (YYYY-MM-DD).
    horizon : int
        How many trading days ahead the target predicts (default: 5).
    train_ratio : float
        Fraction of unique dates to put in the training set (default: 0.8 = 80%).
    target_col : str
        Which target column to return as y ("target_up" for 0/1 classification,
        or "target_return" for continuous regression).
    seed : int | None
        Random seed for reproducibility. Keep an int (e.g. 42) while experimenting
        so you get the same tickers each run; pass None for a fresh random draw.
    save : bool
        If True (default), writes the combined dataset to `output_dir`.
    output_dir : Path
        Directory where the CSV file will be saved (defaults to `<repo_root>/dataset/`).

    Returns
    -------
    combined_df : pd.DataFrame
        All tickers stacked and sorted by Date, with `ticker` and `split`
        ("train" / "test") columns. All rows from the last 20% of dates are
        guaranteed to be at the bottom of the DataFrame.
    X_train, X_test : pd.DataFrame
        Feature matrices for training and testing.
    y_train, y_test : pd.Series
        Target vectors for training and testing.
    """
    # --- 1. Validate inputs ---
    if num_tickers < 1:
        raise ValueError("num_tickers must be at least 1.")
    if num_tickers > len(LARGE_CAP_TICKERS):
        raise ValueError(
            f"Requested {num_tickers} tickers, but pool only has {len(LARGE_CAP_TICKERS)}."
        )
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be strictly between 0 and 1 (e.g. 0.8).")

    # --- 2. Randomly sample distinct tickers ---
    # Using a local Random(seed) instance avoids mutating Python's global RNG state.
    rng = random.Random(seed)
    chosen_tickers = rng.sample(LARGE_CAP_TICKERS, k=num_tickers)

    # --- 3. Compute features & targets PER TICKER first ---
    # CRITICAL ML RULE: Never concatenate raw prices before computing rolling
    # indicators or .shift()! Otherwise the end of stock A would bleed into the
    # start of stock B. We reuse build_stock_dataset() so every stock's features
    # and 5-day future targets are computed in complete isolation.
    per_ticker_dfs: list[pd.DataFrame] = []
    for ticker in chosen_tickers:
        try:
            df_t, _, _, _, _ = build_stock_dataset(ticker, start=start, horizon=horizon)
            # Tag each row with which stock it came from (useful for debugging/analysis,
            # though NOT included in FEATURE_COLS so the model stays ticker-agnostic).
            df_t["ticker"] = ticker
            per_ticker_dfs.append(df_t)
        except Exception as exc:  # noqa: BLE001
            # Skip any ticker that fails to download so one bad network call
            # doesn't crash the whole dataset build.
            print(f"Skipping '{ticker}': {exc}")

    if not per_ticker_dfs:
        raise ValueError("Failed to download data for any of the selected tickers.")

    # --- 4. Stack all tickers, merge market/VIX regime features, and sort chronologically ---
    # Moving Date from the index to a normal column makes sorting and slicing
    # across multiple tickers (which share the same Dates) clean and unambiguous.
    combined_df = pd.concat(per_ticker_dfs).reset_index()
    dates = pd.to_datetime(combined_df["Date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    combined_df["Date"] = dates.dt.normalize()

    # Merge SPY & ^VIX regime features by trading Date (computed once, no leakage).
    market_df = _build_market_features(start=start)
    combined_df = combined_df.merge(market_df, on="Date", how="inner")
    combined_df["relative_return_5d"] = combined_df["return_5d"] - combined_df["spy_return_5d"]
    combined_df = combined_df.replace([np.inf, -np.inf], np.nan).dropna(subset=MIXED_FEATURE_COLS)
    if combined_df.empty:
        raise ValueError("No rows left after merging stock data with SPY/^VIX market features.")

    # Sort primarily by Date (oldest -> newest), then by ticker for deterministic order.
    # Because it is sorted by Date, the first 80% of time is at the top and the
    # last 20% of time is automatically at the bottom of the DataFrame.
    combined_df = combined_df.sort_values(["Date", "ticker"]).reset_index(drop=True)

    # --- 5. Split 80/20 by UNIQUE DATE (not by row index!) ---
    # Why by date? If we sliced at row `int(len(df) * 0.8)`, we could cut right
    # through the middle of a single trading day, putting half the stocks from
    # that day in train and half in test (data leakage across correlated stocks).
    unique_dates = combined_df["Date"].sort_values().unique()
    split_date_idx = int(len(unique_dates) * train_ratio)

    # The first date that belongs to the test set (start of the last 20% of time).
    test_start_date = unique_dates[split_date_idx]

    # EMBARGO GAP (leakage protection for multi-day horizons):
    # A row on day `t` has a label computed from day `t + horizon` (t + 5).
    # If a training row is within `horizon` trading days of `test_start_date`,
    # its label peeks into prices inside the test window. Dropping those
    # `horizon` boundary days from training prevents that overlap.
    train_cutoff_idx = max(0, split_date_idx - horizon)
    train_end_date = unique_dates[train_cutoff_idx]

    # Keep only rows strictly before `train_end_date` (train) or >= `test_start_date` (test).
    train_mask = combined_df["Date"] < train_end_date
    test_mask = combined_df["Date"] >= test_start_date

    # Tag each row so anyone loading the saved CSV knows the exact split.
    combined_df["split"] = np.where(train_mask, "train", np.where(test_mask, "test", "embargo"))

    # Drop the tiny 5-day embargo band so the final table contains only clean
    # "train" rows (top) followed by "test" rows (bottom, last 20% of time).
    combined_df = combined_df[combined_df["split"] != "embargo"].reset_index(drop=True)

    # --- 6. Save to CSV in <repo_root>/dataset/ ---
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / f"mixed_{len(per_ticker_dfs)}tickers_training_dataset.csv"
        combined_df.to_csv(filepath, index=False)
        print(f"Saved {len(combined_df)} rows ({len(per_ticker_dfs)} tickers) to '{filepath}'.")

    # --- 7. Extract X (features) and y (target) for train and test ---
    train_df = combined_df[combined_df["split"] == "train"]
    test_df = combined_df[combined_df["split"] == "test"]

    X_train = train_df[MIXED_FEATURE_COLS]
    X_test = test_df[MIXED_FEATURE_COLS]
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    return combined_df, X_train, X_test, y_train, y_test


def main():
    max_n = len(LARGE_CAP_TICKERS)
    raw = input(f"How many random large-cap tickers (1-{max_n})? [default: 20]: ").strip()
    num_tickers = int(raw) if raw else 20

    df, X_train, X_test, y_train, y_test = build_mixed_dataset(num_tickers=num_tickers)

    train_dates = df.loc[df["split"] == "train", "Date"]
    test_dates = df.loc[df["split"] == "test", "Date"]
    print(f"Train rows: {len(X_train)} ({train_dates.min().date()} -> {train_dates.max().date()})")
    print(f"Test  rows: {len(X_test)} ({test_dates.min().date()} -> {test_dates.max().date()})")
    print(f"Train 'up' ratio: {y_train.mean():.1%} | Test 'up' ratio: {y_test.mean():.1%}")


if __name__ == "__main__":
    main()
