"""
model_loader.py  -  load a trained model together with the scaler it was trained with.

The old app fitted a new MinMaxScaler on whatever window was on screen and then
fed those numbers to the model. That is the bug: the model learned on one scale
and was being asked to predict on another. This helper loads the exact min/max
that were used during training (saved next to each model as <TICKER>_scaler.json)
and never refits anything.

Drop this file next to app_Stock.py, in the same folder as models/.

Example for app_Stock.py
------------------------
    import streamlit as st
    from model_loader import load_ticker_model, predict_next_close, load_report

    @st.cache_resource(show_spinner=False)
    def get_model(ticker):
        return load_ticker_model(ticker)

    model, dmin, dmax, meta = get_model(ticker)          # None if not trained yet
    if model is not None:
        pred_price, pred_return = predict_next_close(model, dmin, dmax, close_prices)
        st.metric("Next close (model)", "%.2f EGP" % pred_price)
        st.caption("Tomorrow = today (baseline): %.2f EGP" % close_prices[-1])
        report = load_report()
        row = report.get(ticker)
        if row:
            st.caption("Test window MAPE: model %.2f%% vs tomorrow=today %.2f%%"
                       % (row["model_mape"], row["baseline_mape"]))
"""

import json
import os

import numpy as np

DEFAULT_DIR = "models"


def _paths(ticker, models_dir=DEFAULT_DIR):
    ticker = str(ticker).strip().upper()
    return (
        os.path.join(models_dir, "%s_return.keras" % ticker),
        os.path.join(models_dir, "%s_scaler.json" % ticker),
    )


def load_ticker_model(ticker, models_dir=DEFAULT_DIR):
    """Return (model, data_min, data_max, meta) or None when the ticker has no model.

    meta is the scaler json: seq, data_min, data_max, trained_through, sample counts.
    """
    model_path, scaler_path = _paths(ticker, models_dir)
    if not os.path.exists(model_path):
        return None
    if not os.path.exists(scaler_path) and os.path.exists(scaler_path + ".txt"):
        # WhatsApp delivery sometimes leaves the file as <name>.json.txt
        scaler_path = scaler_path + ".txt"
    if not os.path.exists(scaler_path):
        return None

    import keras  # imported here so the rest of the app works without tensorflow

    model = keras.models.load_model(model_path, compile=False)
    with open(scaler_path) as fh:
        meta = json.load(fh)
    return model, float(meta["data_min"]), float(meta["data_max"]), meta


def predict_next_close(model, data_min, data_max, closes, seq=None):
    """Predict the next close from the last `seq` closes.

    closes: 1-D array of closing prices, oldest first. At least seq + 1 values.
    Returns (predicted_price, predicted_return).
    """
    closes = np.asarray(closes, dtype=float).ravel()
    if seq is None:
        seq = int(model.input_shape[1])
    if len(closes) < seq + 1:
        raise ValueError("need at least %d closes, got %d" % (seq + 1, len(closes)))

    returns = np.diff(closes) / closes[:-1]
    window = returns[-seq:]
    scaled = (window - data_min) / (data_max - data_min)
    predicted_scaled = float(model.predict(scaled.reshape(1, seq, 1), verbose=0)[0, 0])
    predicted_return = predicted_scaled * (data_max - data_min) + data_min
    return closes[-1] * (1.0 + predicted_return), predicted_return


def load_report(models_dir=DEFAULT_DIR):
    """Per-ticker test-window scores written by train_returns.py, keyed by ticker."""
    path = os.path.join(models_dir, "model_report.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            rows = json.load(fh)
    except Exception:
        return {}
    return {row["ticker"]: row for row in rows}


if __name__ == "__main__":
    # quick self-check: python model_loader.py ETEL.CA
    import sys

    ticker = sys.argv[1] if len(sys.argv) > 1 else "ETEL.CA"
    loaded = load_ticker_model(ticker)
    if loaded is None:
        print("no model for %s in %s/" % (ticker, DEFAULT_DIR))
        raise SystemExit(1)
    model, dmin, dmax, meta = loaded
    print("loaded %s: params %d, trained through %s, seq %s"
          % (ticker, model.count_params(), meta["trained_through"], meta["seq"]))
    print("scaler min %.5f max %.5f" % (dmin, dmax))
    fake = np.linspace(10.0, 12.0, int(meta["seq"]) + 5)
    price, ret = predict_next_close(model, dmin, dmax, fake, meta["seq"])
    print("smoke prediction on a fake series: %.3f EGP (return %.5f)" % (price, ret))
