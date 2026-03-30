import yfinance as yf
import os
import pandas as pd


def fetch_data(ticker: str, period: str = "5y", interval: str = "1d", save: bool = True) -> pd.DataFrame:
    """Download historical stock data using yfinance.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL").
        period: Data period (default "5y").
        interval: Data interval (default "1d").
        save: Whether to cache the CSV in data/raw.

    Returns:
        DataFrame with columns Open, High, Low, Close, Volume.
    """
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df.reset_index(inplace=True)
    if save:
        raw_dir = os.path.join(os.path.dirname(__file__), "raw")
        os.makedirs(raw_dir, exist_ok=True)
        csv_path = os.path.join(raw_dir, f"{ticker}.csv")
        df.to_csv(csv_path, index=False)
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch stock data")
    parser.add_argument("--ticker", type=str, required=True, help="Ticker symbol")
    args = parser.parse_args()
    fetch_data(args.ticker)
