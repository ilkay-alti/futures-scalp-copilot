from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.where(avg_loss != 0.0, 100.0)
    out = out.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return out


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average True Range."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average Directional Index."""
    high = df["high"]
    low = df["low"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = df["close"].shift(1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_w = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr_w.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr_w.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().fillna(0.0)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Session VWAP resetting at 00:00 UTC each day."""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_vol = typical * df["volume"]
    if isinstance(df.index, pd.DatetimeIndex):
        dates = df.index.tz_convert("UTC").date if df.index.tz is not None else df.index.date
        cum_tp_vol = tp_vol.groupby(dates).cumsum()
        cum_vol = df["volume"].groupby(dates).cumsum()
    else:
        cum_tp_vol = tp_vol.cumsum()
        cum_vol = df["volume"].cumsum()
    return (cum_tp_vol / cum_vol.replace(0.0, np.nan)).fillna(df["close"])


def volume_ratio(df: pd.DataFrame, window: int = 20) -> pd.Series:
    vol_ma = df["volume"].rolling(window=window, min_periods=1).mean()
    return (df["volume"] / vol_ma.replace(0.0, np.nan)).fillna(1.0)


def enrich_indicators(df: pd.DataFrame, drop_live_bar: bool = False) -> pd.DataFrame:
    """Computes technical indicators. Optionally drops the unclosed live candle first."""
    work = df.iloc[:-1].copy() if drop_live_bar and len(df) > 1 else df.copy()
    if work.empty:
        return work
    work["ema20"] = ema(work["close"], 20)
    work["ema50"] = ema(work["close"], 50)
    work["ema200"] = ema(work["close"], 200)
    work["vwap"] = session_vwap(work)
    work["rsi14"] = rsi(work["close"], 14)
    work["atr14"] = atr(work, 14)
    work["adx14"] = adx(work, 14)
    work["vol_ratio"] = volume_ratio(work, 20)

    ma20 = work["close"].rolling(20, min_periods=20).mean()
    sd20 = work["close"].rolling(20, min_periods=20).std()
    work["bb_z"] = (work["close"] - ma20) / sd20.replace(0.0, np.nan)
    work["don_hi20"] = work["high"].shift(1).rolling(20, min_periods=20).max()
    work["don_lo20"] = work["low"].shift(1).rolling(20, min_periods=20).min()
    work["vwap_dist_atr"] = (work["close"] - work["vwap"]) / work["atr14"].replace(0.0, np.nan)
    return work


def prior_swing_high_low(df: pd.DataFrame, lookback: int = 20) -> tuple[float, float]:
    """Computes swing high/low strictly over prior closed bars excluding the latest bar."""
    window = df.iloc[-(lookback + 1) : -1]
    if window.empty:
        return float(df["high"].iloc[-1]), float(df["low"].iloc[-1])
    return float(window["high"].max()), float(window["low"].min())


def detect_rsi_divergence(df: pd.DataFrame, direction: str, lookback: int = 15) -> bool:
    """Detects bullish/bearish RSI divergence between current closed bar and prior half of window."""
    if len(df) < lookback + 2 or "rsi14" not in df.columns:
        return False
    cur_close = float(df["close"].iloc[-1])
    cur_low = float(df["low"].iloc[-1])
    cur_high = float(df["high"].iloc[-1])
    cur_rsi = float(df["rsi14"].iloc[-1])

    prior = df.iloc[-(lookback + 1) : -2]
    if prior.empty:
        return False

    if direction == "LONG":
        idx_min = prior["low"].idxmin()
        prev_low = float(prior.loc[idx_min, "low"])
        prev_rsi = float(prior.loc[idx_min, "rsi14"])
        # Price made equal or lower low, RSI made meaningfully higher low
        return (cur_low <= prev_low * 1.001 or cur_close <= prev_low * 1.002) and (cur_rsi > prev_rsi + 2.0)

    idx_max = prior["high"].idxmax()
    prev_high = float(prior.loc[idx_max, "high"])
    prev_rsi = float(prior.loc[idx_max, "rsi14"])
    return (cur_high >= prev_high * 0.999 or cur_close >= prev_high * 0.998) and (cur_rsi < prev_rsi - 2.0)
