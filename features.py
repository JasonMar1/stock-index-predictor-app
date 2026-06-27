import numpy as np
import pandas as pd
import yfinance as yf
from model_config import SEQUENCE_LENGTH

INDEX_TICKERS = {
    "DJA":  "^DJA",
    "GSPC": "^GSPC",
    "IXIC": "^IXIC",
    "NYA":  "^NYA",
}

# Index embedding
INDEX_ORDER = ["DJA", "GSPC", "IXIC", "NYA"]
INDEX_TO_ID  = {name: i for i, name in enumerate(INDEX_ORDER)}

SEQUENCE_LENGTH = SEQUENCE_LENGTH
FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adjusted_close",
    "Volume",
    "Log_Returns",
    "Log_Returns_2",
    "Log_Returns_4",
    "Log_Returns_6",
    "Volatility",
    "RSI_6",
    "SMA_2",
    "SMA_6",
    "SMA_12",
    "EMA_2",
    "EMA_6",
    "MA_Crossover",
]


def compute_RSI(series: pd.Series, period: int = 6) -> pd.Series:
    delta    = series.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def build_monthly_features(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a raw OHLCV DataFrame (from yfinance, monthly resampled) and
    returns a DataFrame with all engineered features. No label column.
    """
    df = monthly_df.copy()

    # Monthly log returns
    df["Log_Returns"] = (
        np.log(df["Adjusted_close"]) - np.log(df["Adjusted_close"].shift(1))
    )

    df["Log_Returns_2"] = np.log(df["Adjusted_close"]) - np.log(df["Adjusted_close"].shift(2))
    df["Log_Returns_4"] = np.log(df["Adjusted_close"]) - np.log(df["Adjusted_close"].shift(4))
    df["Log_Returns_6"] = np.log(df["Adjusted_close"]) - np.log(df["Adjusted_close"].shift(6))

    df["RSI_6"] = compute_RSI(df["Adjusted_close"], 6)

    df["Volatility"] = df["Log_Returns"].rolling(window=3).std()

    df["SMA_2"]  = df["Adjusted_close"].rolling(window=2).mean()
    df["SMA_6"]  = df["Adjusted_close"].rolling(window=6).mean()
    df["SMA_12"] = df["Adjusted_close"].rolling(window=12).mean()

    df["EMA_2"]  = df["Adjusted_close"].ewm(span=2,  adjust=False).mean()
    df["EMA_6"]  = df["Adjusted_close"].ewm(span=6,  adjust=False).mean()

    df["MA_Crossover"] = (df["SMA_2"] > df["SMA_6"])

    df.dropna(inplace=True)

    return df


def fetch_and_build(index_name: str, period: str = "10y") -> pd.DataFrame:
    """
    Downloads data from Yahoo Finance, resamples to monthly then builds all features.
    """
    ticker = INDEX_TICKERS[index_name]
    raw = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"No data returned for {ticker}")

    # yfinance returns MultiIndex columns like ("Close", "^GSPC") — flatten to just "Close" etc.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Drop duplicate columns that can appear after flattening
    raw = raw.loc[:, ~raw.columns.duplicated()]

    # Resample to month-end
    monthly = raw.resample("ME").agg({
        "Open":   "first",
        "High":   "max",
        "Low":    "min",
        "Close":  "last",
        "Volume": "sum",
    })
    monthly["Adjusted_close"] = monthly["Close"]

    # If the last month-end label is in the future (current month not closed yet),
    # relabel it with today's actual date so "Data through" shows the truth
    today = pd.Timestamp.today().normalize()
    if monthly.index[-1] > today:
        monthly.index = monthly.index[:-1].tolist() + [today]

    df = build_monthly_features(monthly)
    df["Index"] = index_name
    return df


def build_sequences(df: pd.DataFrame, scaler=None, fit_scaler: bool = False):
    """
    Builds (X_sequences, dates, index_ids, scaler).

      sequence i = rows [i : i+SEQUENCE_LENGTH]
      date label = df.index[i + SEQUENCE_LENGTH]
    """
    from sklearn.preprocessing import StandardScaler

    feat = df[FEATURE_COLUMNS].values
    index_id = INDEX_TO_ID[df["Index"].iloc[0]]

    if fit_scaler:
        scaler = StandardScaler()
        feat = scaler.fit_transform(feat)
    elif scaler is not None:
        feat = scaler.transform(feat)

    sequences, dates, index_ids = [], [], []
    for i in range(len(feat) - SEQUENCE_LENGTH):
        sequences.append(feat[i : i + SEQUENCE_LENGTH])
        dates.append(df.index[i + SEQUENCE_LENGTH])
        index_ids.append(index_id)

    return (
        np.array(sequences, dtype=np.float32),
        dates,
        np.array(index_ids, dtype=np.int64),
        scaler
    )


def get_latest_sequence(df: pd.DataFrame, scaler) -> tuple:
    """
    Returns the single most-recent sequence for live inference.
    Requires a fitted scaler.
    """
    feat = df[FEATURE_COLUMNS].values
    feat_scaled = scaler.transform(feat)

    if len(feat_scaled) < SEQUENCE_LENGTH:
        raise ValueError(f"Not enough data: need {SEQUENCE_LENGTH} months, got {len(feat_scaled)}")

    seq = feat_scaled[-SEQUENCE_LENGTH:]
    index_id = INDEX_TO_ID[df["Index"].iloc[0]]
    last_date = df.index[-1]
    adj_close = float(df["Adjusted_close"].iloc[-1])

    return (
        np.array([seq], dtype=np.float32),   # shape (1, SEQ_LEN, n_features)
        np.array([index_id], dtype=np.int64),
        last_date,
        adj_close
    )
