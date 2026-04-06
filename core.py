import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import requests


# =========================
# Data (CoinGecko)
# =========================
COINGECKO_BASE = "https://api.coingecko.com/api/v3"

TIMEFRAME_TO_DAYS = {
    "1 Day": 1,
    "7 Days": 7,
    "30 Days": 30,
    "90 Days": 90,
    "180 Days": 180,
    "365 Days": 365,
}

def safe_get_json(url: str, params: dict | None = None, timeout: int = 20):
    last = None
    for attempt in range(3):
        r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        last = r
        if r.status_code == 429:
            time.sleep(1.2 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    if last is not None:
        last.raise_for_status()
    raise RuntimeError("Request failed.")

def fetch_xrp_market_chart(days: int, vs_currency: str = "usd") -> pd.DataFrame:
    url = f"{COINGECKO_BASE}/coins/ripple/market_chart"
    params = {"vs_currency": vs_currency, "days": days}
    data = safe_get_json(url, params=params)

    prices = pd.DataFrame(data.get("prices", []), columns=["ts_ms", "price"])
    vols = pd.DataFrame(data.get("total_volumes", []), columns=["ts_ms", "volume"])

    if prices.empty:
        raise RuntimeError("No price data returned from CoinGecko.")

    df = prices.merge(vols, on="ts_ms", how="left")
    df["time"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df = df[["time", "price", "volume"]].sort_values("time").reset_index(drop=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df.dropna(subset=["price"]).reset_index(drop=True)
    return df


# =========================
# Indicators / metrics
# =========================
def infer_dt_seconds(times: pd.Series) -> float:
    if len(times) >= 2:
        ns = times.astype("int64").values
        diffs = np.diff(ns)
        dt_seconds = float(np.median(diffs)) / 1e9
        if np.isfinite(dt_seconds) and dt_seconds > 0:
            return dt_seconds
    return 3600.0

def compute_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change()

def rsi_wilder(series: pd.Series, period: int = 14) -> pd.Series:
    s = series.astype(float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))

def bollinger(price: pd.Series, period: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = price.rolling(period).mean()
    sd = price.rolling(period).std()
    upper = mid + k * sd
    lower = mid - k * sd
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower})

def ema(price: pd.Series, span: int) -> pd.Series:
    return price.ewm(span=span, adjust=False).mean()

def make_trajectory_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    prices = df["price"].astype(float)
    rets = compute_returns(prices).dropna()

    last_price = float(prices.iloc[-1])
    last_ret = float(rets.iloc[-1]) if len(rets) else 0.0

    target_time = df["time"].iloc[-1] - pd.Timedelta(hours=24)
    idx = int((df["time"] - target_time).abs().idxmin())
    p_24 = float(prices.iloc[idx]) if idx >= 0 else float(prices.iloc[0])
    ret_24h = (last_price / p_24 - 1.0) if p_24 > 0 else 0.0

    vol = float(rets.tail(200).std()) if len(rets) else 0.0

    return {
        "last_price": last_price,
        "last_ret": last_ret,
        "ret_24h": ret_24h,
        "vol": vol,
        "n_points": int(len(df)),
        "first_time": df["time"].iloc[0],
        "last_time": df["time"].iloc[-1],
        "updated_utc": datetime.now(timezone.utc),
    }


# =========================
# Prediction models
# =========================
def predict_future(df: pd.DataFrame, horizon_points: int, method: str) -> pd.DataFrame:
    if len(df) < 30:
        raise ValueError("Not enough data points to predict. Try a longer timeframe.")

    y = df["price"].astype(float).values
    t = np.arange(len(y), dtype=float)
    y_log = np.log(np.maximum(y, 1e-12))

    if method == "Linear Trend":
        window = min(300, len(y))
        t_w = t[-window:]
        y_w = y_log[-window:]
        slope, intercept = np.polyfit(t_w, y_w, 1)
        t_future = np.arange(len(y), len(y) + horizon_points, dtype=float)
        y_future_log = slope * t_future + intercept
        y_future = np.exp(y_future_log)

    elif method == "EMA Drift":
        s = pd.Series(y_log)
        e = s.ewm(span=min(60, len(s)), adjust=False).mean()
        N = min(120, len(e) - 1)
        drift = float((e.iloc[-1] - e.iloc[-1 - N]) / max(N, 1))
        steps = np.arange(1, horizon_points + 1, dtype=float)
        y_future_log = float(e.iloc[-1]) + drift * steps
        y_future = np.exp(y_future_log)
    else:
        raise ValueError("Unknown prediction method.")

    dt_seconds = infer_dt_seconds(df["time"])
    last_time = df["time"].iloc[-1].to_pydatetime()
    future_times = [last_time + pd.Timedelta(seconds=dt_seconds * (i + 1)) for i in range(horizon_points)]
    return pd.DataFrame({"time": future_times, "pred_price": y_future})

def _predict_one_step_from_window(prices_window: np.ndarray, method: str) -> float:
    y = prices_window.astype(float)
    y_log = np.log(np.maximum(y, 1e-12))
    t = np.arange(len(y), dtype=float)

    if method == "Linear Trend":
        slope, intercept = np.polyfit(t, y_log, 1)
        next_log = slope * (len(y)) + intercept
        return float(np.exp(next_log))

    if method == "EMA Drift":
        s = pd.Series(y_log)
        e = s.ewm(span=min(60, len(s)), adjust=False).mean()
        N = min(30, len(e) - 1)
        drift = float((e.iloc[-1] - e.iloc[-1 - N]) / max(N, 1))
        next_log = float(e.iloc[-1]) + drift
        return float(np.exp(next_log))

    raise ValueError("Unknown method.")

def backtest_light(df: pd.DataFrame, method: str, window: int = 120, span: int = 240) -> Dict[str, float]:
    prices = df["price"].astype(float).values
    n = len(prices)
    if n < window + 5:
        return {"acc": 0.0, "mae": 0.0, "n": 0}

    start = max(window, n - span)
    correct = 0
    total = 0
    abs_pct_errs = []

    for i in range(start, n - 1):
        w = prices[i - window:i]
        p_now = prices[i]
        p_true_next = prices[i + 1]
        p_pred_next = _predict_one_step_from_window(w, method=method)

        dir_true = np.sign(p_true_next - p_now)
        dir_pred = np.sign(p_pred_next - p_now)
        if dir_true == dir_pred:
            correct += 1

        if p_true_next > 0:
            abs_pct_errs.append(abs(p_pred_next / p_true_next - 1.0))
        total += 1

    acc = (correct / total) if total else 0.0
    mae = float(np.mean(abs_pct_errs)) if abs_pct_errs else 0.0
    return {"acc": acc, "mae": mae, "n": float(total)}