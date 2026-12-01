"""
Builds the datasets R_train and R_test used by main.py.

  1. downloads daily closing prices of some S&P 500 stocks from Yahoo Finance
  2. simple pre-processing of the prices
  3. simple returns  r_t = P_t / P_{t-1} - 1
  4. chronological split into a training and a test set
  5. saves R_train.csv and R_test.csv in the folder data/, sibling of the folder
     containing this file (created if missing)

Requirements: pandas, yfinance  (pip install yfinance)

Usage:
    python download_data.py
    python main.py
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

# Large caps from different sectors, all listed for the whole period
TICKERS = ["AAPL", "MSFT", "AMZN", "JPM", "JNJ", "XOM", "PG", "KO", "CAT", "NEE"]
START = "2016-01-01"
END = "2026-01-01"  # exclusive, as in yfinance
TEST_SIZE = 0.2  # last 20% of the observations go to the test set
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_prices(tickers, start, end, adjusted=True):
    """Daily closing prices from Yahoo Finance, one column per ticker.

    With adjusted=True the closes are adjusted for splits and dividends, so that the
    returns computed from them are total returns (no artificial jumps on split days).
    """
    data = yf.download(
        tickers, start=start, end=end, auto_adjust=adjusted, progress=False
    )
    if data is None or data.empty:
        raise RuntimeError(
            "no data downloaded: check the tickers, the dates and the connection"
        )
    prices = data["Close"]
    if isinstance(prices, pd.Series):  # older yfinance, single ticker
        prices = prices.to_frame(name=tickers[0])
    return prices[[t for t in tickers if t in prices.columns]]


def preprocess_prices(prices, max_missing=0.05, ffill_limit=5):
    """Simple cleaning of the price matrix (dates x tickers):

    - dates sorted, duplicated dates removed
    - non-positive prices treated as missing
    - tickers with more than max_missing of missing prices dropped
      (e.g. failed downloads or stocks listed after the start date)
    - short gaps (at most ffill_limit consecutive days) filled with the last price
    - remaining incomplete dates dropped, so every asset has a price on every date
    """
    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.where(prices > 0)
    prices = prices.dropna(how="all")

    share_missing = prices.isna().mean()
    dropped = share_missing[share_missing > max_missing].index.tolist()
    if dropped:
        print(
            f"Dropped tickers (more than {max_missing:.0%} missing prices): {dropped}"
        )
    prices = prices.drop(columns=dropped)

    prices = prices.ffill(limit=ffill_limit)
    n_before = len(prices)
    prices = prices.dropna()
    if len(prices) < n_before:
        print(f"Dropped {n_before - len(prices)} dates with missing prices")
    return prices


def compute_returns(prices):
    """Simple returns r_t = P_t / P_{t-1} - 1 (one observation fewer than the prices)."""
    returns = (prices / prices.shift(1) - 1).iloc[1:]
    extreme = (returns.abs() > 0.5).sum()
    if extreme.any():
        print(
            "Warning: daily returns above 50% in absolute value (possible data errors):\n"
            + extreme[extreme > 0].to_string()
        )
    return returns


def train_test_split(returns, test_size=0.2, split_date=None):
    """Chronological split: the first observations form the training set, the last ones
    the test set. If split_date is given, the test set starts on that date; otherwise
    it contains the last test_size share of the observations.
    """
    if split_date is not None:
        is_test = returns.index >= pd.Timestamp(split_date)
        return returns[~is_test], returns[is_test]
    n_test = int(round(len(returns) * test_size))
    return returns.iloc[:-n_test], returns.iloc[-n_test:]


def build_datasets(
    tickers=TICKERS,
    start=START,
    end=END,
    test_size=TEST_SIZE,
    split_date=None,
    out_dir=DATA_DIR,
):
    """Download, clean, compute returns, split and save R_train.csv and R_test.csv."""
    prices = preprocess_prices(download_prices(tickers, start, end))
    returns = compute_returns(prices)
    R_train, R_test = train_test_split(returns, test_size, split_date)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    R_train.to_csv(out_dir / "R_train.csv", index_label="date")
    R_test.to_csv(out_dir / "R_test.csv", index_label="date")

    print(f"Assets ({returns.shape[1]}): {list(returns.columns)}")
    print(
        f"R_train: {len(R_train)} days, {R_train.index[0]:%Y-%m-%d} to {R_train.index[-1]:%Y-%m-%d}"
    )
    print(
        f"R_test:  {len(R_test)} days, {R_test.index[0]:%Y-%m-%d} to {R_test.index[-1]:%Y-%m-%d}"
    )
    print(f"Saved to {out_dir / 'R_train.csv'} and {out_dir / 'R_test.csv'}")
    return R_train, R_test


if __name__ == "__main__":
    build_datasets()
