# Stock Price Prediction System

## Overview
This repository provides an **end‑to‑end** stock price prediction pipeline using an LSTM neural network. It includes:
- Data collection via **yfinance**
- Preprocessing (missing‑value handling, scaling, sliding‑window creation)
- Multi‑layer LSTM model built with **TensorFlow/Keras**
- Training script with loss‑plot generation
- Evaluation script (RMSE and actual vs. predicted plot)
- A **Flask** API exposing a `/predict` endpoint that returns the next‑day closing price for a given ticker
- (Optional) placeholder for a React dashboard

The project follows a clean modular structure:
```
stock/                     # project root
│
├─ data/                    # data acquisition & preprocessing
│   ├─ fetch_data.py        # download data using yfinance
│   ├─ preprocess.py        # cleaning, scaling, sequence creation
│   └─ utils.py (optional) # helper functions
│
├─ model/                   # model definition & training
│   ├─ lstm_model.py        # Keras model architecture
│   ├─ train.py             # training script (loss plot)
│   ├─ evaluate.py          # RMSE calculation & prediction plot
│   └─ save_load.py         # model persistence helpers
│
├─ api/                     # Flask backend
│   ├─ app.py               # API routes
│   └─ config.py            # paths & defaults
│
├─ frontend/                # optional React dashboard (generated with create‑react‑app)
│   └─ ...
│
├─ requirements.txt         # Python dependencies
├─ README.md                # **this** file
├─ .gitignore               # ignored files
└─ figures/                 # generated plots (loss, predictions)
```

---

## Prerequisites
- **Python 3.9+** (tested on 3.11)
- **Git** (for version control)
- **Node.js & npm** (only if you decide to build the optional React frontend)
- Windows OS (the commands below use PowerShell/Command Prompt syntax)

---

## Setup Instructions
1. **Clone the repository** (or copy the folder you already have).
   ```bash
   git clone <repo-url> stock
   cd stock
   ```
2. **Create a virtual environment** and activate it:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate   # PowerShell: .\venv\Scripts\Activate.ps1
   ```
3. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Fetch historical data** (example ticker: AAPL):
   ```bash
   python data/fetch_data.py --ticker AAPL
   ```
   The CSV will be saved to `data/raw/AAPL.csv`.
5. **Preprocess the data**:
   ```bash
   python data/preprocess.py --ticker AAPL
   ```
   This creates scaled NumPy arrays in `data/processed/` and stores a `scaler.pkl` for inverse transforms.
6. **Train the LSTM model**:
   ```bash
   python model/train.py --ticker AAPL
   ```
   - Model saved as `model/stock_lstm.h5`
   - Training‑loss plot saved as `figures/loss.png`
7. **Evaluate the model** (produces RMSE and a prediction plot):
   ```bash
   python model/evaluate.py --ticker AAPL
   ```
   Output includes the RMSE value and a file `figures/AAPL_prediction.png`.
8. **Run the Flask API**:
   ```bash
   python -m api.app
   ```
   The service starts on `http://0.0.0.0:5000`.
   - **Predict endpoint**: `GET /predict?ticker=AAPL`
   - **Plot endpoint** (after evaluation): `GET /plot/AAPL`
9. **(Optional) Start the React dashboard**
   ```bash
   cd frontend
   npm install
   npm start
   ```
   The UI will call the Flask API and display the predicted price and chart.

---

## Usage Examples
### Curl request
```bash
curl "http://localhost:5000/predict?ticker=MSFT"
```
Expected JSON response:
```json
{ "ticker": "MSFT", "predicted_close": 312.45 }
```
### Plot retrieval
```bash
curl -O http://localhost:5000/plot/MSFT
```
The downloaded PNG shows actual vs. predicted closing prices for the test set.

---

## Customisation
- **Window size** – edit `WINDOW_SIZE` in `data/preprocess.py` (default 60 days).
- **Model hyper‑parameters** – modify constants in `model/train.py` (epochs, batch size, LSTM units, dropout, layers).
- **Backend framework** – you can replace Flask with FastAPI by adjusting `api/app.py` and `api/config.py`.
- **Prediction horizon** – to forecast more than one day ahead, change the target selection in `preprocess.py` and adjust the evaluation script accordingly.

---

## License
This project is provided under the **MIT License** – feel free to use, modify, and distribute.

---

## Acknowledgements
- **yfinance** – for easy access to Yahoo Finance data.
- **TensorFlow/Keras** – for deep‑learning utilities.
- **Flask** – lightweight web framework.
- **Matplotlib** – plotting library.

---

*Happy coding and good luck with your stock‑price predictions!*
