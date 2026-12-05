"""Stock trend prediction — corrected build for Streamlit Community Cloud.

Same app, same sections, same data window as the original app_Stock.py.
Fixes: works without matplotlib/seaborn, downloads data once (cached),
survives a failed download or a rate limit instead of showing a blank page,
and the LSTM model is optional so the page still works if it cannot load.

Files needed next to this script on the branch:
  - my_model1.keras
  - requirements.txt   (see the copy delivered with this fix)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

START_DATE = "2000-01-01"
END_DATE = "2024-12-22"
TIME_STEP = 60
DEFAULT_TICKER = "ETEL.CA"
EXAMPLE_TICKERS = ["ETEL.CA", "AMOC.CA", "HRHO.CA", "COMI.CA", "CCAP.CA"]

try:
    MODEL_PATH = Path(__file__).resolve().with_name("my_model1.keras")
except NameError:  # pragma: no cover
    MODEL_PATH = Path("my_model1.keras")

st.set_page_config(page_title="Stock trend prediction", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# Data and model (each cached, so a rerun does not download or load again)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker: str, start: str, end: str) -> tuple[pd.DataFrame, str]:
    """Daily prices for one ticker. Returns (frame, error message)."""
    try:
        data = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=True,
            threads=False,
        )
    except Exception as exc:  # network, rate limit, bad ticker
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"[:200]

    if data is None or data.empty:
        return pd.DataFrame(), "empty"

    # Newer yfinance returns two-level columns; keep the price level only.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.dropna(how="all")
    return data, ""


@st.cache_resource(show_spinner=False)
def load_price_model(path: str) -> tuple[object, str]:
    """Load the LSTM once. Returns (model, error); model is None on failure."""
    try:
        from keras.models import load_model

        return load_model(path), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"[:200]


def price_chart(frame: pd.DataFrame, title: str, y_title: str, traces: list[dict]) -> go.Figure:
    figure = go.Figure()
    for trace in traces:
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=trace["y"],
                name=trace["name"],
                mode="lines",
                line={"width": 1.8},
            )
        )
    figure.update_layout(
        title=title,
        yaxis_title=y_title,
        height=420,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        legend={"orientation": "h", "y": -0.15},
        hovermode="x unified",
    )
    return figure


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("📈 Stock trend prediction")
st.caption(f"Daily prices from Yahoo Finance, {START_DATE} to {END_DATE}.")
st.caption(f"البيانات من ياهو فاينانس، من {START_DATE} إلى {END_DATE}.")

ticker = st.text_input(
    f"Enter stock ticker — اكتب كود السهم (أمثلة: {', '.join(EXAMPLE_TICKERS)})",
    DEFAULT_TICKER,
)
ticker = (ticker or "").strip().upper()

if not ticker:
    st.info("اكتب كود السهم الأول. · Enter a ticker to start.")
    st.stop()

with st.spinner("بنجيب بيانات السهم… · Downloading prices…"):
    data, data_error = load_prices(ticker, START_DATE, END_DATE)

if data.empty:
    st.error(
        f"مش قادر أجيب بيانات للسهم **{ticker}** دلوقتي. "
        "اتأكد إن كود السهم صح (مثال: ETEL.CA)، ولو الكود صح جرّب تاني بعد دقيقة "
        "لأن ياهو أحيانًا بيوقف الطلبات المتكررة.\n\n"
        f"Could not download prices for **{ticker}**. Check the ticker symbol and try "
        f"again in a minute — Yahoo Finance rate-limits repeated requests.\n\n"
        f"`{data_error or 'no rows returned'}`"
    )
    st.stop()

st.subheader(f"Data from {START_DATE[:4]} to {END_DATE[:4]}")
st.dataframe(data.describe(), use_container_width=True)
st.caption(f"{len(data):,} trading days · {data.index.min().date()} → {data.index.max().date()}")

close = data["Close"]

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
st.subheader("Closing price VS Time Chart")
st.plotly_chart(
    price_chart(data, f"{ticker} closing price", "Closing price", [{"y": close, "name": "Close"}]),
    use_container_width=True,
)

st.subheader("Moving Average")
st.plotly_chart(
    price_chart(
        data,
        f"{ticker} moving averages",
        "Moving average",
        [
            {"y": close.rolling(20).mean(), "name": "MA 20"},
            {"y": close.rolling(50).mean(), "name": "MA 50"},
            {"y": close.rolling(100).mean(), "name": "MA 100"},
            {"y": close, "name": "Close"},
        ],
    ),
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------
st.subheader("Daily Return")
last_year = data.loc[data.index >= "2023-01-01"]
if last_year.empty:
    st.write("No data in 2023 to compute a daily return for this ticker.")
else:
    daily_return = last_year["Close"].pct_change().mean()
    st.write(
        f"The average daily return for the {ticker} stock in 2023 is: "
        f"{daily_return * 100:.2f}%"
    )

log_returns = np.log(close / close.shift(1)).dropna()

st.subheader("Log Returns")
st.plotly_chart(
    price_chart(
        log_returns.to_frame("Log Returns"),
        f"{ticker} log returns",
        "Log return",
        [{"y": log_returns, "name": "Log returns"}],
    ),
    use_container_width=True,
)

st.subheader("Log Returns Distribution")
histogram = go.Figure(
    go.Histogram(x=log_returns, nbinsx=50, name="Log returns", marker_color="#7b4dff")
)
histogram.update_layout(
    height=420,
    xaxis_title="Log return",
    yaxis_title="Frequency",
    margin={"l": 10, "r": 10, "t": 20, "b": 10},
)
st.plotly_chart(histogram, use_container_width=True)

# ---------------------------------------------------------------------------
# LSTM prediction (optional: the rest of the page works without it)
# ---------------------------------------------------------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_close = scaler.fit_transform(close.to_numpy().reshape(-1, 1))

windows = [
    scaled_close[i : i + TIME_STEP, 0]
    for i in range(len(scaled_close) - TIME_STEP - 1)
]
targets = np.array(
    [scaled_close[i + TIME_STEP, 0] for i in range(len(scaled_close) - TIME_STEP - 1)]
)
X = np.reshape(np.array(windows), (len(windows), TIME_STEP, 1))
y = targets
split = int(len(X) * 0.8)

st.subheader("Model Prediction Error")
model, model_error = load_price_model(str(MODEL_PATH))

if model is None or len(X) < 100:
    st.info(
        "موديل التوقع مش متاح دلوقتي، وباقي التحليل فوق شغال عادي. "
        "تأكد إن ملف my_model1.keras موجود جنب ملف التطبيق.\n\n"
        "The prediction model is not available right now; the analysis above still works. "
        f"Make sure my_model1.keras sits next to the app file.\n\n`{model_error or 'not enough history'}`"
    )
else:
    with st.spinner("الموديل بيتوقع… · Running the model…"):
        predicted_scaled = model.predict(X[split:], verbose=0)

    rmse = float(np.sqrt(mean_squared_error(predicted_scaled, y[split:])))
    st.write(
        f"Root Mean Squared Error percentage for the Prediction Model is {rmse * 100:.2f}%"
    )
    st.caption(
        "The error is measured on the scaled close price (0-1), same as the original app."
    )

    predicted_price = scaler.inverse_transform(predicted_scaled)
    actual_price = scaler.inverse_transform(y[split:].reshape(-1, 1))

    st.subheader("Prediction Vs Actual price")
    comparison = go.Figure()
    comparison.add_trace(
        go.Scatter(y=actual_price.ravel(), name=f"{ticker} actual", mode="lines")
    )
    comparison.add_trace(
        go.Scatter(y=predicted_price.ravel(), name=f"{ticker} predicted", mode="lines")
    )
    comparison.update_layout(
        height=440,
        xaxis_title="Time",
        yaxis_title="Stock price",
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        legend={"orientation": "h", "y": -0.15},
    )
    st.plotly_chart(comparison, use_container_width=True)

# ---------------------------------------------------------------------------
# Risk summary
# ---------------------------------------------------------------------------
st.subheader("Risk and return")
clean = data.dropna()
mean_return = float(clean["Close"].pct_change().mean())
risk = float(clean["Close"].pct_change().std())
st.write(
    f"Average daily return **{mean_return * 100:.3f}%**, daily volatility "
    f"(standard deviation) **{risk * 100:.3f}%** for {ticker}."
)
st.caption(
    "The original app drew this as a one-point scatter chart; the numbers say the same thing "
    "and read better on a phone."
)
