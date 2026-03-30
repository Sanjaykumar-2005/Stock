import os
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

from model.lstm_model import build_lstm
from data.preprocess import load_raw_data, preprocess_data, train_test_split, save_processed_data

# Configurable hyper‑parameters
EPOCHS = 50
BATCH_SIZE = 32
UNITS = 64
DROPOUT = 0.2
LSTM_LAYERS = 2
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "stock_lstm.h5")
LOSS_PLOT_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "loss.png")

def train(ticker: str):
    # Load and preprocess data
    df = load_raw_data(ticker)
    X, y, scaler = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    # Save processed splits for later evaluation
    save_processed_data(ticker + "_train", X_train, y_train)
    save_processed_data(ticker + "_test", X_test, y_test)

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_lstm(input_shape, units=UNITS, dropout=DROPOUT, layers=LSTM_LAYERS)

    checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_loss', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=10, verbose=1)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
        verbose=2
    )

    # Plot loss
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    os.makedirs(os.path.dirname(LOSS_PLOT_PATH), exist_ok=True)
    plt.savefig(LOSS_PLOT_PATH)
    plt.close()
    print(f"Training complete. Model saved to {MODEL_SAVE_PATH}")
    print(f"Loss plot saved to {LOSS_PLOT_PATH}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train LSTM model for a ticker")
    parser.add_argument("--ticker", required=True, help="Ticker symbol")
    args = parser.parse_args()
    train(args.ticker)
