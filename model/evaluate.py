import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import joblib
from tensorflow.keras.models import load_model

from data.preprocess import load_raw_data, preprocess_data, train_test_split

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "model", "stock_lstm.h5")
SCALER_PATH = os.path.join(BASE_DIR, "data", "scaler.pkl")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

def evaluate(ticker: str):
    # Load model and scaler
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train first.")
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Load and preprocess data
    df = load_raw_data(ticker)
    X, y, _ = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # Predict on test set
    y_pred_scaled = model.predict(X_test)
    # Inverse transform only the Close column
    # scaler expects full feature vector; we reconstruct
    feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    close_idx = feature_cols.index("Close")
    # Create dummy arrays to inverse transform
    dummy = np.zeros((y_pred_scaled.shape[0], len(feature_cols)))
    dummy[:, close_idx] = y_pred_scaled.squeeze()
    y_pred = scaler.inverse_transform(dummy)[:, close_idx]

    dummy_true = np.zeros((y_test.shape[0], len(feature_cols)))
    dummy_true[:, close_idx] = y_test
    y_true = scaler.inverse_transform(dummy_true)[:, close_idx]

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"RMSE on test set: {rmse:.4f}")

    # Plot actual vs predicted
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(y_true, label='Actual Close')
    plt.plot(y_pred, label='Predicted Close')
    plt.title(f'{ticker} - Actual vs Predicted Close Prices')
    plt.xlabel('Time Step')
    plt.ylabel('Price')
    plt.legend()
    plot_path = os.path.join(FIGURES_DIR, f'{ticker}_prediction.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Prediction plot saved to {plot_path}")
    return rmse, plot_path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate LSTM model for a ticker")
    parser.add_argument("--ticker", required=True, help="Ticker symbol")
    args = parser.parse_args()
    evaluate(args.ticker)
