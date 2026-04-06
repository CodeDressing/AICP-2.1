from dataclasses import dataclass
from typing import Callable, Dict, Any, List

import numpy as np
import pandas as pd

from core import (
    ema, bollinger, rsi_wilder, make_trajectory_metrics,
    backtest_light
)

# ============================================================
# Patch System
# ============================================================

@dataclass
class Patch:
    key: str
    name: str
    description: str
    enabled_by_default: bool
    apply: Callable[["AppContext"], None]

@dataclass
class AppContext:
    df: pd.DataFrame
    pred_df: pd.DataFrame
    notes: List[str]
    artifacts: Dict[str, Any]

    # settings
    pred_method: str
    band_k: float
    ma_fast: int
    ma_slow: int
    bb_period: int
    bb_k: float
    rsi_period: int
    backtest_window: int
    backtest_span: int


PATCHES: Dict[str, Patch] = {}

def register_patch(p: Patch):
    PATCHES[p.key] = p

def apply_enabled_patches(ctx: AppContext, enabled: Dict[str, bool]):
    ctx.notes.clear()
    ctx.artifacts.clear()
    for key, p in PATCHES.items():
        if enabled.get(key, False):
            p.apply(ctx)


# ============================================================
# 1) Signal Engine Patch
# - EMA crossover signal
# - RSI threshold crosses
# - Bollinger touches
# - Confluence score (0..3)
# ============================================================

def patch_signal_engine(ctx: AppContext):
    if ctx.df.empty:
        return

    price = ctx.df["price"].astype(float)
    fast = ema(price, ctx.ma_fast)
    slow = ema(price, ctx.ma_slow)
    rsi = rsi_wilder(price, ctx.rsi_period)
    bb = bollinger(price, ctx.bb_period, ctx.bb_k)

    # latest values
    if len(price) < max(ctx.ma_slow, ctx.bb_period, ctx.rsi_period) + 5:
        ctx.notes.append("Signal Engine: not enough points for stable indicators.")
        return

    # EMA crossover (look at last 2 points)
    ema_fast_prev, ema_fast_now = float(fast.iloc[-2]), float(fast.iloc[-1])
    ema_slow_prev, ema_slow_now = float(slow.iloc[-2]), float(slow.iloc[-1])

    ema_signal = "Neutral"
    if ema_fast_prev <= ema_slow_prev and ema_fast_now > ema_slow_now:
        ema_signal = "Bullish Cross"
    elif ema_fast_prev >= ema_slow_prev and ema_fast_now < ema_slow_now:
        ema_signal = "Bearish Cross"

    # RSI signal
    rsi_prev, rsi_now = float(rsi.iloc[-2]), float(rsi.iloc[-1])
    rsi_signal = "Neutral"
    if rsi_prev >= 30 and rsi_now < 30:
        rsi_signal = "Oversold Break (down)"
    elif rsi_prev <= 30 and rsi_now > 30:
        rsi_signal = "Recovering from Oversold"
    elif rsi_prev <= 70 and rsi_now > 70:
        rsi_signal = "Overbought Break (up)"
    elif rsi_prev >= 70 and rsi_now < 70:
        rsi_signal = "Cooling from Overbought"

    # Bollinger touch
    bb_row = bb.iloc[-1]
    upper = float(bb_row["bb_upper"]) if np.isfinite(bb_row["bb_upper"]) else np.nan
    lower = float(bb_row["bb_lower"]) if np.isfinite(bb_row["bb_lower"]) else np.nan
    p_now = float(price.iloc[-1])

    bb_signal = "Neutral"
    if np.isfinite(upper) and p_now >= upper:
        bb_signal = "Touched/Above Upper Band"
    elif np.isfinite(lower) and p_now <= lower:
        bb_signal = "Touched/Below Lower Band"

    # Confluence score
    score = 0
    score += 1 if ema_signal != "Neutral" else 0
    score += 1 if rsi_signal != "Neutral" else 0
    score += 1 if bb_signal != "Neutral" else 0

    out = {
        "ema_signal": ema_signal,
        "rsi_signal": rsi_signal,
        "bb_signal": bb_signal,
        "confluence": score,
        "ema_fast_now": float(ema_fast_now),
        "ema_slow_now": float(ema_slow_now),
        "rsi_now": float(rsi_now),
    }
    ctx.artifacts["signals"] = out
    ctx.notes.append(f"Signals: EMA={ema_signal} | RSI={rsi_signal} | BB={bb_signal} | Confluence={score}/3")

register_patch(Patch(
    key="signals",
    name="Signal Engine",
    description="EMA crossover + RSI threshold + Bollinger touches + confluence score.",
    enabled_by_default=True,
    apply=patch_signal_engine
))


# ============================================================
# 2) Regime Detection Patch
# Simple regime:
# - Trend strength via R^2 of log-price vs time
# - Volatility via std of returns
# - Label: Trending / Ranging, plus Volatility: Low/High
# ============================================================

def patch_regime(ctx: AppContext):
    if ctx.df.empty or len(ctx.df) < 60:
        return

    df = ctx.df.copy()
    price = df["price"].astype(float).values
    logp = np.log(np.maximum(price, 1e-12))
    t = np.arange(len(logp), dtype=float)

    # fit on recent window
    w = min(300, len(logp))
    x = t[-w:]
    y = logp[-w:]
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept

    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2)) + 1e-12
    r2 = 1.0 - (ss_res / ss_tot)

    # volatility
    rets = pd.Series(price).pct_change().dropna()
    vol = float(rets.tail(200).std()) if len(rets) else 0.0

    trending = (abs(slope) > 0.0005) and (r2 > 0.6)
    vol_label = "High" if vol > 0.03 else "Low"

    regime = "Trending" if trending else "Ranging"
    out = {"regime": regime, "r2": float(r2), "slope": float(slope), "vol": float(vol), "vol_label": vol_label}
    ctx.artifacts["regime"] = out
    ctx.notes.append(f"Regime: {regime} (R²={r2:.2f}) | Volatility: {vol_label} ({vol*100:.2f}%)")

register_patch(Patch(
    key="regime",
    name="Regime Detection",
    description="Trending vs ranging via log-price R² + slope, plus volatility label.",
    enabled_by_default=True,
    apply=patch_regime
))


# ============================================================
# 3) Prediction Confidence Scoring Patch
# Uses backtest_light to compute:
# - directional accuracy
# - avg abs % error
# Converts to 0..100 score
# ============================================================

def patch_confidence_score(ctx: AppContext):
    if ctx.df.empty:
        return

    bt = backtest_light(
        ctx.df,
        method=ctx.pred_method,
        window=ctx.backtest_window,
        span=ctx.backtest_span,
    )

    n = int(bt["n"])
    acc = float(bt["acc"])
    mae = float(bt["mae"])

    if n <= 0:
        score = 0.0
    else:
        # score heuristic: accuracy is primary; error penalizes
        # clamp mae around 0..10% typical bounds
        mae_penalty = min(mae / 0.10, 1.0)  # 0 => no penalty, 1 => max
        score = 100.0 * (0.75 * acc + 0.25 * (1.0 - mae_penalty))
        score = float(max(0.0, min(100.0, score)))

    ctx.artifacts["confidence"] = {
        "score": score,
        "acc": acc,
        "mae": mae,
        "n": n,
        "method": ctx.pred_method,
        "window": ctx.backtest_window,
        "span": ctx.backtest_span,
    }
    ctx.notes.append(f"Prediction confidence: {score:.0f}/100 (acc={acc*100:.1f}%, err={mae*100:.2f}%, n={n})")

register_patch(Patch(
    key="confidence",
    name="Prediction Confidence",
    description="Turns light backtest accuracy + error into a 0–100 confidence score.",
    enabled_by_default=True,
    apply=patch_confidence_score
))


# ============================================================
# 4) Chart Overlays Patch
# - RSI series for UI panel
# - EMA overlays
# - Bollinger series
# - Prediction bands (vol-based) using band_k and volatility
# ============================================================

def patch_chart_overlays(ctx: AppContext):
    if ctx.df.empty:
        return

    df = ctx.df
    price = df["price"].astype(float)

    # RSI
    rsi = rsi_wilder(price, ctx.rsi_period)
    ctx.artifacts["rsi_series"] = pd.DataFrame({"time": df["time"], "rsi": rsi}).dropna()

    # EMA overlays
    ema_fast = ema(price, ctx.ma_fast)
    ema_slow = ema(price, ctx.ma_slow)
    ctx.artifacts["ema_series"] = pd.DataFrame({
        "time": df["time"],
        f"ema_{ctx.ma_fast}": ema_fast,
        f"ema_{ctx.ma_slow}": ema_slow,
    }).dropna()

    # Bollinger
    bb = bollinger(price, ctx.bb_period, ctx.bb_k)
    bb_df = pd.concat([df[["time"]], bb], axis=1).dropna()
    ctx.artifacts["bb_series"] = bb_df

    # Prediction bands (only if pred exists)
    if not ctx.pred_df.empty:
        m = make_trajectory_metrics(df)
        vol = float(m["vol"])
        if not np.isfinite(vol) or vol <= 0:
            vol = 0.02

        k = float(ctx.band_k)
        pred = ctx.pred_df["pred_price"].astype(float).values
        bands = ctx.pred_df[["time"]].copy()
        bands["lower"] = pred * (1.0 - k * vol)
        bands["upper"] = pred * (1.0 + k * vol)
        ctx.artifacts["pred_bands"] = bands

register_patch(Patch(
    key="overlays",
    name="Chart Overlays",
    description="Adds RSI, EMA, Bollinger, and prediction confidence bands to the chart.",
    enabled_by_default=True,
    apply=patch_chart_overlays
))