#!/usr/bin/env python3
"""
train_returns.py  -  corrected LSTM training for the five EGX tickers.

What is different from the old notebook (stock analysis.ipynb):

1. The target is the daily RETURN, not the price level.
   Predicting a return means the model cannot "cheat" by copying yesterday's
   price, and one model design works for a 7 EGP stock and an 80 EGP stock.
2. The series is split chronologically FIRST, then the scaler is fitted on the
   training window only. The test window is never seen while scaling.
3. The scaler min/max are saved next to each model, so the app reuses exactly
   the same scale instead of fitting a new one on every run.
4. One model per ticker (five models), not one model for all of them.
5. Smaller network with tanh, early stopping and ReduceLROnPlateau,
   shuffle=False (a time series must not be shuffled).
6. Saved with no optimizer state, so the file is small.
7. The test window is scored against the "tomorrow = today" baseline, in MAPE %
   and in EGP, so you can see at a glance whether the model is worth anything.

Run:
    python train_returns.py                  # all five tickers
    python train_returns.py --tickers ETEL.CA COMI.CA
    python train_returns.py --epochs 12 --csv cached_prices.csv

Data: uses cached_prices.csv (or data_cache/<TICKER>.csv) if present,
otherwise downloads from Yahoo with yfinance.
Output: models/<TICKER>_return.keras, models/<TICKER>_scaler.json,
        models/model_report.csv
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

TICKERS = ["ETEL.CA", "COMI.CA", "HRHO.CA", "AMOC.CA", "CCAP.CA"]
SEQ = 60          # 60 past days per sample
TEST_FRAC = 0.20  # last 20% of the samples is the test window
VAL_FRAC = 0.15   # last 15% of the training part is used for early stopping
OUT_DIR = "models"


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def prices_from_cache(ticker, csv_path):
    """Read one ticker's close prices from a tidy CSV or a per-ticker CSV."""
    candidates = []
    if csv_path:
        candidates.append((csv_path, "tidy"))
    candidates.append((os.path.join("data_cache", ticker + ".csv"), "single"))

    for path, kind in candidates:
        if not path or not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        df.columns = [str(c).strip().lower() for c in df.columns]
        date_col = "date" if "date" in df.columns else ("datetime" if "datetime" in df.columns else None)
        close_col = "close" if "close" in df.columns else None
        if date_col is None or close_col is None:
            continue
        if kind == "tidy":
            if "ticker" not in df.columns:
                continue
            df = df[df["ticker"].astype(str).str.upper() == ticker.upper()]
        if df.empty:
            continue
        df = df[[date_col, close_col]].copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_localize(None)
        df = df.dropna().sort_values(date_col)
        if len(df) < SEQ + 100:
            continue
        return df[close_col].to_numpy(dtype=float), df[date_col].to_numpy(), "cache: " + path
    return None, None, ""


def prices_from_yahoo(ticker, start, end):
    try:
        import yfinance as yf
    except Exception as exc:  # pragma: no cover
        return None, None, "yfinance not installed: %s" % exc
    try:
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    except Exception as exc:
        return None, None, "yfinance error: %s" % exc
    if raw is None or len(raw) == 0:
        return None, None, "yfinance returned no rows"
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    if "Close" not in raw.columns:
        return None, None, "no Close column"
    close = raw["Close"].to_numpy(dtype=float)
    dates = pd.to_datetime(raw.index).tz_localize(None).to_numpy()
    return close, dates, "yahoo"


def load_prices(ticker, csv_path, start, end):
    close, dates, src = prices_from_cache(ticker, csv_path)
    if close is None:
        close, dates, src = prices_from_yahoo(ticker, start, end)
    return close, dates, src


# --------------------------------------------------------------------------
# samples
# --------------------------------------------------------------------------
def build_samples(close):
    """Return X (windows of past returns), y (next-day return),
    base_close (the price the prediction starts from) and actual_close."""
    returns = np.diff(close) / close[:-1]   # returns[i] = close[i+1]/close[i] - 1
    X, y, base, actual = [], [], [], []
    for i in range(SEQ, len(returns)):
        X.append(returns[i - SEQ:i])
        y.append(returns[i])
        base.append(close[i])        # last known price before the target day
        actual.append(close[i + 1])  # the target day's close
    return np.asarray(X), np.asarray(y), np.asarray(base), np.asarray(actual)


def fit_scaler(x_train):
    dmin = float(np.min(x_train))
    dmax = float(np.max(x_train))
    if dmax <= dmin:
        dmax = dmin + 1e-8
    return dmin, dmax


def scale(x, dmin, dmax):
    return (x - dmin) / (dmax - dmin)


def unscale(x, dmin, dmax):
    return x * (dmax - dmin) + dmin


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def build_model(seq):
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(seq, 1)),
        layers.LSTM(32, activation="tanh", return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32, activation="tanh"),
        layers.Dropout(0.2),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def save_without_optimizer(model, path):
    """Keras 3 keeps the Adam state in the .keras file; drop it.
    Rebuilding the model from its config and copying the weights gives a file
    with weights only (about a quarter of the size)."""
    import keras

    clone = keras.models.model_from_json(model.to_json())
    clone.set_weights(model.get_weights())
    clone.save(path)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def score(pred_price, actual_price, base_price):
    mape = float(np.mean(np.abs(pred_price - actual_price) / actual_price) * 100.0)
    rmse = float(np.sqrt(np.mean((pred_price - actual_price) ** 2)))
    base_mape = float(np.mean(np.abs(base_price - actual_price) / actual_price) * 100.0)
    base_rmse = float(np.sqrt(np.mean((base_price - actual_price) ** 2)))
    return mape, rmse, base_mape, base_rmse


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def run_ticker(ticker, csv_path, epochs, start, end, batch_size, verbose):
    import keras

    close, dates, src = load_prices(ticker, csv_path, start, end)
    if close is None:
        print("%-9s skipped: %s" % (ticker, src))
        return None

    X, y, base, actual = build_samples(close)
    if len(X) < 300:
        print("%-9s skipped: only %d samples" % (ticker, len(X)))
        return None

    split = int(len(X) * (1.0 - TEST_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]
    base_te, actual_te = base[split:], actual[split:]

    # scaler fitted on the training window only
    dmin, dmax = fit_scaler(X_tr)
    X_tr_s = scale(X_tr, dmin, dmax).reshape(-1, SEQ, 1)
    X_te_s = scale(X_te, dmin, dmax).reshape(-1, SEQ, 1)
    y_tr_s = scale(y_tr, dmin, dmax)
    y_te_s = scale(y_te, dmin, dmax)

    model = build_model(SEQ)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, min_delta=1e-5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]
    history = model.fit(
        X_tr_s, y_tr_s,
        validation_split=VAL_FRAC,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=verbose,
        callbacks=callbacks,
    )

    pred_return = unscale(model.predict(X_te_s, verbose=0).ravel(), dmin, dmax)
    pred_price = base_te * (1.0 + pred_return)

    mape, rmse, base_mape, base_rmse = score(pred_price, actual_te, base_te)
    direction = float(np.mean(np.sign(pred_return) == np.sign(y_te)) * 100.0)

    os.makedirs(OUT_DIR, exist_ok=True)
    model_path = os.path.join(OUT_DIR, "%s_return.keras" % ticker)
    save_without_optimizer(model, model_path)
    scaler_path = os.path.join(OUT_DIR, "%s_scaler.json" % ticker)
    with open(scaler_path, "w") as fh:
        json.dump({
            "ticker": ticker,
            "feature": "daily_return",
            "seq": SEQ,
            "data_min": dmin,
            "data_max": dmax,
            "trained_through": str(pd.Timestamp(dates[-1]).date()),
            "train_samples": int(split),
            "test_samples": int(len(X_te)),
        }, fh, indent=2)

    result = {
        "ticker": ticker,
        "source": src,
        "rows": int(len(close)),
        "first_date": str(pd.Timestamp(dates[0]).date()),
        "last_date": str(pd.Timestamp(dates[-1]).date()),
        "train_samples": int(split),
        "test_samples": int(len(X_te)),
        "epochs_run": int(len(history.history["loss"])),
        "params": int(model.count_params()),
        "model_mape": mape,
        "baseline_mape": base_mape,
        "model_rmse_egp": rmse,
        "baseline_rmse_egp": base_rmse,
        "direction_acc": direction,
        "beats_baseline": bool(mape < base_mape),
        "file_kb": round(os.path.getsize(model_path) / 1024.0, 1),
    }
    return result


def main():
    ap = argparse.ArgumentParser(description="Corrected LSTM training (returns, per ticker)")
    ap.add_argument("--tickers", nargs="+", default=TICKERS)
    ap.add_argument("--csv", default="cached_prices.csv", help="tidy cache file (ticker,date,...,close)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    end = args.end or str(datetime.now().date())

    results = []
    for ticker in args.tickers:
        print("\n=== %s ===" % ticker)
        res = run_ticker(ticker, args.csv, args.epochs, args.start, end,
                         args.batch_size, 0 if args.quiet else 2)
        if res:
            results.append(res)
            print("  rows %(rows)d (%(first_date)s -> %(last_date)s)  train %(train_samples)d  test %(test_samples)d" % res)
            print("  epochs run %(epochs_run)d  params %(params)d  file %(file_kb)s KB" % res)
            print("  model    MAPE %(model_mape).2f%%   RMSE %(model_rmse_egp).3f EGP" % res)
            print("  tomorrow=today MAPE %(baseline_mape).2f%%   RMSE %(baseline_rmse_egp).3f EGP" % res)
            print("  direction accuracy %(direction_acc).1f%%   %(verdict)s" % dict(
                res, verdict="MODEL BEATS BASELINE" if res["beats_baseline"] else "MODEL DOES NOT BEAT BASELINE"))

    if not results:
        print("\nNothing trained. Check the data file / tickers.")
        return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "model_report.csv")
    json_path = os.path.join(OUT_DIR, "model_report.json")
    merged = {}
    if os.path.exists(json_path):
        try:
            for row in json.load(open(json_path)):
                merged[row["ticker"]] = row
        except Exception:
            merged = {}
    for row in results:
        merged[row["ticker"]] = row
    ordered = [merged[t] for t in TICKERS if t in merged] + \
              [v for k, v in merged.items() if k not in TICKERS]
    pd.DataFrame(ordered).to_csv(report_path, index=False)
    with open(json_path, "w") as fh:
        json.dump(ordered, fh, indent=2)
    results = ordered

    print("\n================ SUMMARY ================")
    print("%-9s %8s %8s %10s %10s %6s" % ("ticker", "model%", "base%", "modelEGP", "baseEGP", "dir%"))
    for r in results:
        print("%-9s %8.2f %8.2f %10.3f %10.3f %6.1f" % (
            r["ticker"], r["model_mape"], r["baseline_mape"],
            r["model_rmse_egp"], r["baseline_rmse_egp"], r["direction_acc"]))
    wins = [r["ticker"] for r in results if r["beats_baseline"]]
    print("\nModels that beat tomorrow=today: %s" % (", ".join(wins) if wins else "none"))
    print("Files written to %s/ (model + scaler json per ticker, %s)" % (OUT_DIR, report_path))
    print("In the app, load the model with the saved scaler json. Never refit the scaler there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
