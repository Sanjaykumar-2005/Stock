import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "raw")
PROCESSED_DATA_DIR = os.path.join(os.path.dirname(__file__), "processed")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

WINDOW_SIZE = 60  # configurable

def load_raw_data(ticker: str) -> pd.DataFrame:
    """Load cached CSV for the given ticker.
    Returns a DataFrame with columns Open, High, Low, Close, Volume.
    """
    csv_path = os.path.join(RAW_DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Raw data for {ticker} not found. Run fetch_data first.")
    # Read CSV, skip rows where Date is missing (e.g., the second row with ticker names)
    df = pd.read_csv(csv_path, parse_dates=["Date"], skip_blank_lines=True)
    # Drop rows with NaT in Date (e.g., rows where Date column is empty)
    df = df.dropna(subset=["Date"]).reset_index(drop=True)
    return df

def preprocess_data(df: pd.DataFrame) -> tuple:
    """Preprocess the dataframe:
    - forward‑fill missing values
    - scale features to [0, 1]
    - create sliding windows (X) and next‑day Close as target (y)
    Returns X, y, scaler.
    """
    df_filled = df.fillna(method="ffill")
    feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(df_filled[feature_cols])
    # Save scaler for later inverse transform
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    X, y = [], []
    for i in range(WINDOW_SIZE, len(scaled_features)):
        X.append(scaled_features[i - WINDOW_SIZE:i])
        y.append(scaled_features[i, feature_cols.index("Close")])
    X = np.array(X)
    y = np.array(y)
    return X, y, scaler

def train_test_split(X, y, test_ratio=0.2):
    split_idx = int(len(X) * (1 - test_ratio))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, X_test, y_train, y_test

def save_processed_data(ticker: str, X, y):
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DATA_DIR, f"{ticker}_X.npy"), X)
    np.save(os.path.join(PROCESSED_DATA_DIR, f"{ticker}_y.npy"), y)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess raw stock data")
    parser.add_argument("--ticker", required=True, help="Ticker symbol")
    args = parser.parse_args()
    df = load_raw_data(args.ticker)
    X, y, scaler = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    save_processed_data(args.ticker, X_train, y_train)
    save_processed_data(args.ticker, X_test, y_test)
    print("Preprocessing complete. Scaler saved at", SCALER_PATH)
