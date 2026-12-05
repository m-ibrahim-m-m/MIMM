"""Stock trend prediction — corrected build for Streamlit Community Cloud.

Same app, same sections, same data window as the original app_Stock.py.

Data path (in order):
  1. yfinance, twice, with a short pause between attempts.
  2. Yahoo's own chart endpoint, in case yfinance is throttled.
  3. A CSV committed under data_cache/<TICKER>.csv, used only when both live
     attempts fail. The page says clearly that it is showing saved data and
     which date that data ends.

Saved prices are read from either layout, whichever is present:
  - data_cache/<TICKER>.csv   (one file per symbol), or
  - cached_prices.csv         (one tidy file: ticker,date,open,high,low,close,volume)

Files needed next to this script on the branch:
  - models/  (one <TICKER>_return.keras + <TICKER>_scaler.json per ticker)
    next to this script. model_loader.py is no longer needed: the loader is
    inside this file now, so nothing else has to match.
  - requirements.txt
  - one of the two saved-price layouts above
"""

import json
import time
import urllib.request
from datetime import datetime, timezone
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
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:  # pragma: no cover
    BASE_DIR = Path(".")

MODEL_PATH = BASE_DIR / "my_model1.keras"
DATA_DIR = BASE_DIR / "data_cache"
SINGLE_CACHE_FILE = BASE_DIR / "cached_prices.csv"

st.set_page_config(page_title="Stock trend prediction", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# Data: live first, committed CSV as the last resort
# ---------------------------------------------------------------------------
def _clean_columns(data: pd.DataFrame) -> pd.DataFrame:
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna(how="all")


def _from_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    data = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    return _clean_columns(data)


def _from_chart_api(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Yahoo's chart endpoint directly, no yfinance layer."""
    period1 = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    period2 = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={period1}&period2={period2}&interval=1d"
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode())
    result = payload["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(
        "Africa/Cairo"
    )
    frame = pd.DataFrame(
        {
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": quote["volume"],
        },
        index=pd.DatetimeIndex(index.date, name="Date"),
    )
    return frame.dropna(subset=["Close"])


@st.cache_data(show_spinner=False)
def cached_tickers() -> list[str]:
    """Symbols that have saved prices, from either layout."""
    found: set[str] = set()
    if DATA_DIR.is_dir():
        found |= {path.stem.upper() for path in DATA_DIR.glob("*.csv")}
    if SINGLE_CACHE_FILE.is_file():
        try:
            tidy = pd.read_csv(SINGLE_CACHE_FILE, usecols=["ticker"])
            found |= set(tidy["ticker"].astype(str).str.upper().unique())
        except Exception:
            pass
    return sorted(found)


def _from_cache(ticker: str) -> pd.DataFrame:
    """Saved prices for one symbol: per-symbol CSV first, then the tidy file."""
    path = DATA_DIR / f"{ticker}.csv"
    if path.is_file():
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        if not frame.empty:
            return frame.dropna(how="all")

    if SINGLE_CACHE_FILE.is_file():
        try:
            tidy = pd.read_csv(SINGLE_CACHE_FILE)
            tidy = tidy[tidy["ticker"].astype(str).str.upper() == ticker]
            if tidy.empty:
                return pd.DataFrame()
            tidy = tidy.drop(columns=["ticker"])
            tidy["date"] = pd.to_datetime(tidy["date"])
            tidy = tidy.set_index("date").sort_index()
            tidy.columns = [str(column).capitalize() for column in tidy.columns]
            return tidy.dropna(how="all")
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker: str, start: str, end: str) -> dict:
    """Try live twice, then Yahoo directly, then the committed CSV."""
    problems: list[str] = []

    for attempt in (1, 2):
        try:
            data = _from_yfinance(ticker, start, end)
            if not data.empty:
                return {"frame": data, "source": "live", "problems": []}
            problems.append(f"yfinance attempt {attempt}: no rows")
        except Exception as exc:
            problems.append(f"yfinance attempt {attempt}: {type(exc).__name__}: {str(exc)[:120]}")
        if attempt == 1:
            time.sleep(2)

    try:
        data = _from_chart_api(ticker, start, end)
        if not data.empty:
            return {"frame": data, "source": "live", "problems": problems}
        problems.append("chart api: no rows")
    except Exception as exc:
        problems.append(f"chart api: {type(exc).__name__}: {str(exc)[:120]}")

    cached = _from_cache(ticker)
    if not cached.empty:
        return {
            "frame": cached,
            "source": "cache",
            "problems": problems,
            "cached_until": cached.index.max().date(),
        }

    return {"frame": pd.DataFrame(), "source": "none", "problems": problems}


@st.cache_resource(show_spinner=False)
def load_price_model(path: str) -> tuple[object, str]:
    """Load the LSTM once. Returns (model, error); model is None on failure."""
    try:
        from keras.models import load_model

        return load_model(path), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"[:200]


def price_chart(title: str, y_title: str, traces: list[dict]) -> go.Figure:
    figure = go.Figure()
    for trace in traces:
        figure.add_trace(
            go.Scatter(
                x=trace.get("x"),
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

if "ticker_input" not in st.session_state:
    st.session_state.ticker_input = DEFAULT_TICKER


def pick_ticker(value: str) -> None:
    st.session_state.ticker_input = value


ticker = st.text_input(
    f"Enter stock ticker — اكتب كود السهم (أمثلة: {', '.join(EXAMPLE_TICKERS)})",
    key="ticker_input",
)
ticker = (ticker or "").strip().upper()

if not ticker:
    st.info("اكتب كود السهم الأول. · Enter a ticker to start.")
    st.stop()

with st.spinner("بنجيب بيانات السهم… · Loading prices…"):
    result = load_prices(ticker, START_DATE, END_DATE)

data = result["frame"]
source = result["source"]

if source == "none":
    st.error(
        f"مش قادر أجيب بيانات للسهم **{ticker}** دلوقتي، ومفيش نسخة محفوظة لكود السهم ده. "
        "اتأكد من كود السهم، أو جرّب تاني بعد شوية.\n\n"
        f"Could not load prices for **{ticker}** right now, and there is no saved copy for "
        "that symbol. Check the symbol, or try again in a while."
    )
    saved = cached_tickers()
    if saved:
        st.write("أكواد ليها بيانات محفوظة تقدر تجربها · Symbols with saved data:")
        for symbol in saved:
            st.button(symbol, key=f"pick-{symbol}", on_click=pick_ticker, args=(symbol,))
    with st.expander("Technical details · تفاصيل تقنية"):
        for problem in result["problems"]:
            st.write(f"- {problem}")
    st.stop()

if source == "cache":
    st.warning(
        f"⚠️ البيانات المعروضة **محفوظة** ومش أسعار لايف: آخر يوم فيها "
        f"**{result['cached_until']}**. ياهو مش بيرد على السيرفر دلوقتي، "
        "فالتطبيق بيعرض النسخة المحفوظة عشان الصفحة تفضل شغالة.\n\n"
        f"⚠️ Showing **saved data**, not live prices. The saved series ends on "
        f"**{result['cached_until']}** because Yahoo is not answering the server right now."
    )

st.subheader(f"Data from {START_DATE[:4]} to {END_DATE[:4]}")
st.dataframe(data.describe(), use_container_width=True)
st.caption(
    f"{len(data):,} trading days · {data.index.min().date()} → {data.index.max().date()} · "
    f"source: {'live' if source == 'live' else 'saved copy'}"
)

close = data["Close"]

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
st.subheader("Closing price VS Time Chart")
st.plotly_chart(
    price_chart(f"{ticker} closing price", "Closing price", [{"y": close, "name": "Close"}]),
    use_container_width=True,
)

st.subheader("Moving Average")
st.plotly_chart(
    price_chart(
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
        f"{ticker} log returns",
        "Log return",
        [{"x": log_returns.index, "y": log_returns, "name": "Log returns"}],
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
# Next-day prediction (per-ticker model trained on daily returns)
# The model and the scaler it was trained with are loaded from models/.
# Nothing is refitted here: the model must see exactly the scale it learned on.
# The section degrades gracefully when models/ is missing.
# ---------------------------------------------------------------------------
st.subheader("Next-day prediction · توقع اليوم الجاي")

MODELS_DIR = BASE_DIR / "models"
close_values = close.to_numpy(dtype=float)

def _scaler_file(code: str):
    """The scaler is a tiny json saved next to the model.

    The right name is <CODE>_scaler.json, but the file can arrive as
    <CODE>_scaler.json.txt or <CODE>_scaler.keras after a rename or a WhatsApp
    transfer. The content is the same json under any of them.
    """
    direct = MODELS_DIR / f"{code}_scaler.json"
    if direct.exists():
        return direct
    matches = sorted(MODELS_DIR.glob(f"{code}_scaler*"))
    return matches[0] if matches else None


@st.cache_resource(show_spinner=False)
def ticker_model(code: str):
    """Load models/<CODE>_return.keras plus the scaler it was trained with.

    Returns ((model, data_min, data_max, meta), "") on success and
    (None, reason) otherwise. Nothing is refitted here.
    """
    model_file = MODELS_DIR / f"{code}_return.keras"
    scaler_file = _scaler_file(code)
    if not model_file.exists():
        return None, f"missing {model_file.name}"
    if scaler_file is None:
        return None, f"missing {code}_scaler.json next to {model_file.name}"
    try:
        import keras

        model = keras.models.load_model(str(model_file), compile=False)
        meta = json.loads(scaler_file.read_text())
        return (model, float(meta["data_min"]), float(meta["data_max"]), meta), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def predict_next_close(model, data_min, data_max, closes, seq):
    """Next close from the last `seq` closes, using the saved min/max."""
    closes = np.asarray(closes, dtype=float).ravel()
    returns = np.diff(closes) / closes[:-1]
    window = returns[-seq:]
    scaled = (window - data_min) / (data_max - data_min)
    predicted_scaled = float(model.predict(scaled.reshape(1, seq, 1), verbose=0)[0, 0])
    predicted_return = predicted_scaled * (data_max - data_min) + data_min
    return closes[-1] * (1.0 + predicted_return), predicted_return


loaded, load_error = ticker_model(ticker)

if loaded is None:
    st.info(
        "موديل التوقع مش متاح للسهم ده، وباقي التحليل فوق شغال عادي. "
        "التطبيق بيدوّر على models/<CODE>_return.keras و models/<CODE>_scaler.json "
        "جنب ملف التطبيق.\n\n"
        "No trained model for this ticker yet; everything above still works. "
        "The app looked for models/<TICKER>_return.keras and "
        "models/<TICKER>_scaler.json next to the app file. "
        f"{load_error}"
    )
else:
    model, data_min, data_max, meta = loaded
    seq = int(meta.get("seq", TIME_STEP))

    # Honest check on the last 20% of the history, using the saved scaler only.
    returns_all = np.diff(close_values) / close_values[:-1]
    xs, bases, actuals = [], [], []
    for i in range(seq, len(returns_all)):
        xs.append(returns_all[i - seq : i])
        bases.append(close_values[i])
        actuals.append(close_values[i + 1])

    X_all = np.asarray(xs)
    if len(X_all) >= 100:
        split = int(len(X_all) * 0.8)
        X_test = (X_all[split:] - data_min) / (data_max - data_min)
        with st.spinner("الموديل بيتوقع… · Running the model…"):
            pred_return = model.predict(X_test.reshape(-1, seq, 1), verbose=0).ravel()
        pred_return = pred_return * (data_max - data_min) + data_min
        pred_price = np.asarray(bases[split:]) * (1.0 + pred_return)
        actual_price = np.asarray(actuals[split:])
        base_price = np.asarray(bases[split:])

        mape_model = float(np.mean(np.abs(pred_price - actual_price) / actual_price) * 100)
        mape_base = float(np.mean(np.abs(base_price - actual_price) / actual_price) * 100)
        rmse_model = float(np.sqrt(mean_squared_error(pred_price, actual_price)))
        rmse_base = float(np.sqrt(mean_squared_error(base_price, actual_price)))

        next_price, next_return = predict_next_close(
            model, data_min, data_max, close_values, seq
        )
        col_model, col_base = st.columns(2)
        col_model.metric(
            "Predicted next close · توقع الإغلاق الجاي",
            f"{next_price:,.2f} EGP",
            f"{next_return * 100:+.2f}%",
        )
        col_base.metric(
            "Tomorrow = today · بكرة = النهاردة",
            f"{close_values[-1]:,.2f} EGP",
        )

        st.write(
            f"Test window: the last **{len(actual_price):,} days**, never seen in training. "
            f"Model error **{mape_model:.2f}%** vs **{mape_base:.2f}%** for the "
            "tomorrow = today baseline "
            f"(RMSE {rmse_model:.3f} vs {rmse_base:.3f} EGP)."
        )
        st.caption(
            f"خطأ فترة الاختبار: الموديل {mape_model:.2f}٪ مقابل {mape_base:.2f}٪ للبيزلاين. "
            "الموديل محفوظ ومتدرب على العائد اليومي، والـ scaler المحفوظ معاه هو المستخدم هنا، "
            "مفيش أي fit جديد في التطبيق."
        )
        if mape_model >= mape_base:
            st.caption(
                "The model does not beat the baseline on this window. That is information, "
                "not a bug: daily prices are close to noise, and tomorrow = today is hard to beat."
            )

        st.subheader("Prediction Vs Actual price (out of sample)")
        comparison = go.Figure()
        comparison.add_trace(
            go.Scatter(y=actual_price, name=f"{ticker} actual", mode="lines")
        )
        comparison.add_trace(
            go.Scatter(y=pred_price, name=f"{ticker} predicted", mode="lines")
        )
        comparison.add_trace(
            go.Scatter(y=base_price, name="tomorrow = today", mode="lines",
                       line={"dash": "dot"})
        )
        comparison.update_layout(
            height=440,
            xaxis_title="Time",
            yaxis_title="Stock price",
            margin={"l": 10, "r": 10, "t": 20, "b": 10},
            legend={"orientation": "h", "y": -0.15},
        )
        st.plotly_chart(comparison, use_container_width=True)
    else:
        st.info("مفيش تاريخ كفاية لتقييم الموديل. · Not enough history to score the model.")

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
