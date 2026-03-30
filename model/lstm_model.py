import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense


def build_lstm(input_shape, units=50, dropout=0.2, layers=2):
    """Build a multi‑layer LSTM model.

    Args:
        input_shape: Tuple (timesteps, features).
        units: Number of LSTM units per layer.
        dropout: Dropout rate between layers.
        layers: Number of LSTM layers (at least 1).
    Returns:
        Compiled Keras model.
    """
    model = Sequential()
    # First LSTM layer needs input shape
    model.add(LSTM(units, return_sequences=(layers > 1), input_shape=input_shape))
    model.add(Dropout(dropout))
    # Additional LSTM layers (if any)
    for i in range(1, layers - 1):
        model.add(LSTM(units, return_sequences=True))
        model.add(Dropout(dropout))
    if layers > 1:
        # Final LSTM layer without return_sequences
        model.add(LSTM(units))
        model.add(Dropout(dropout))
    # Output dense layer for regression
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model
