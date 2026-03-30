import os
import joblib
from tensorflow.keras.models import load_model

# Paths relative to this file
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "model", "stock_lstm.h5")
SCALER_PATH = os.path.join(BASE_DIR, "data", "scaler.pkl")

def load_trained_model():
    """Load the saved Keras model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Train the model first.")
    return load_model(MODEL_PATH)

def load_scaler():
    """Load the MinMaxScaler used during preprocessing."""
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}. Preprocess the data first.")
    return joblib.load(SCALER_PATH)
