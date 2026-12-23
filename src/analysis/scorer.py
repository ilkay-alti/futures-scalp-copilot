from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from src.analysis.indicators import enrich_indicators, trend_bias_4h_closed
from src.config import Settings

Direction = Literal["LONG", "SHORT"]
SetupType = Literal[
    "TREND_PULLBACK",
    "EXTREME_REVERSAL",
    "MOMENTUM_BREAKOUT",
    "CROWDED_SQUEEZE",
    "LONG_LIQ_FLUSH",
    "OI_EXPANSION_BREAKOUT",
    "ASIA_RANGE_BO",
    "BB_SQUEEZE_BO",
    "RSI_HOOK_PULLBACK",
]
SignalTimeframe = Literal["5m", "15m", "1h"]

TREND_SETUPS_5M: frozenset[str] = frozenset({"TREND_PULLBACK", "MOMENTUM_BREAKOUT"})
OI_SETUPS_1H: frozenset[str] = frozenset({"CROWDED_SQUEEZE", "LONG_LIQ_FLUSH", "OI_EXPANSION_BREAKOUT"})
ALPHA_SETUPS_1H: frozenset[str] = frozenset({"ASIA_RANGE_BO", "BB_SQUEEZE_BO", "RSI_HOOK_PULLBACK"})
ALL_SETUPS_1H: frozenset[str] = OI_SETUPS_1H | ALPHA_SETUPS_1H

SETUP_NAMES_TR: dict[SetupType, str] = {
    "TREND_PULLBACK": "Güçlü Trend Geri Çekilmesi (5d)",
    "EXTREME_REVERSAL": "Aşırı Uzama Dönüşü (15d)",
    "MOMENTUM_BREAKOUT": "Momentum Kırılımı (5d)",
    "CROWDED_SQUEEZE": "Sıkışmış Pozisyon Dönüşü (1s)",
    "LONG_LIQ_FLUSH": "Long Likidasyon Tepkisi (1s)",
    "OI_EXPANSION_BREAKOUT": "OI Destekli Kırılım (1s)",
    "ASIA_RANGE_BO": "Asya Aralığı Kırılımı (1s)",
    "BB_SQUEEZE_BO": "Volatilite Sıkışma Kırılımı (1s)",
    "RSI_HOOK_PULLBACK": "4s Trend İçi RSI Dönüşü (1s)",
}


@dataclass
class BtcRegime:
    bias: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    shock: Literal["DUMP", "PUMP", "NONE"]
    last_close: float
    atr_5m: float
    summary_tr: str
    macro_1h_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    macro_4h_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"


@dataclass
class DerivativesSnapshot:
    funding_rate: float = 0.0
    spread_pct: float = 0.0
    oi_delta_15m_pct: float | None = None
    oi_delta_1h_pct: float | None = None
    oi_delta_3h_pct: float | None = None
    taker_buy_sell_ratio_1h: float | None = None
    orderbook_imbalance: float | None = None
    rsi_1h_pct: float | None = None
    rsi_15m_pct: float | None = None
    liq_trap_price: float | None = None
    liq_magnet_price: float | None = None
    liq_long_1h_usd: float | None = None
    liq_short_1h_usd: float | None = None


@dataclass
class SetupSignal:
    symbol: str
    direction: Direction
    setup_type: SetupType
    setup_name_tr: str
    signal_tf: SignalTimeframe
    score: int
    signal_close: float
    live_price: float
    atr_5m: float
    atr_15m: float
    signal_bar_low: float
    signal_bar_high: float
    recent_5_low: float
    recent_5_high: float
    rsi14_5m: float
    adx14_15m: float
    vol_ratio_5m: float
    deriv: DerivativesSnapshot
    btc_regime: BtcRegime
    reasons_tr: list[str] = field(default_factory=list)
    atr_1h: float = 0.0
    signal_bar_ts: str = ""


@dataclass
class ScanResult:
    symbol: str
    signal: SetupSignal | None
    rejection_reasons_tr: list[str] = field(default_factory=list)


def evaluate_btc_regime(
    btc_5m: pd.DataFrame,
    btc_15m: pd.DataFrame,
    btc_1h: pd.DataFrame | None = None,
    drop_live_bar: bool = True,
) -> BtcRegime:
    """Evaluates BTC 15m/5m regime, impulse shocks, and optional 1h macro EMA trend."""
    e5 = btc_5m if "atr14" in btc_5m.columns else enrich_indicators(btc_5m, drop_live_bar=drop_live_bar)
    e15 = btc_15m if "ema50" in btc_15m.columns else enrich_indicators(btc_15m, drop_live_bar=drop_live_bar)

    if len(e5) < 5 or len(e15) < 5:
        return BtcRegime(bias="NEUTRAL", shock="NONE", last_close=0.0, atr_5m=0.0, summary_tr="BTC verisi yetersiz")

    c5 = float(e5["close"].iloc[-1])
    atr5 = float(e5["atr14"].iloc[-1]) if pd.notna(e5["atr14"].iloc[-1]) else 0.0
    prev1 = float(e5["close"].iloc[-2])
    prev2 = float(e5["close"].iloc[-3])

    c15 = float(e15["close"].iloc[-1])
    ema50_15 = float(e15["ema50"].iloc[-1])
    vwap_15 = float(e15["vwap"].iloc[-1])

    if c15 > ema50_15 and c15 > vwap_15:
        bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "BULLISH"
        bias_tr = "Yükseliş"
    elif c15 < ema50_15 and c15 < vwap_15:
        bias = "BEARISH"
        bias_tr = "Düşüş"
    else:
        bias = "NEUTRAL"
        bias_tr = "Yatay"

    macro_1h_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    macro_4h_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    macro_tr = "Nötr"
    macro4_tr = "Nötr"
    if btc_1h is not None and not btc_1h.empty:
        e1h = btc_1h if "ema200" in btc_1h.columns else enrich_indicators(btc_1h, drop_live_bar=drop_live_bar)
        if len(e1h) >= 200:
            r1h = e1h.iloc[-1]
            if float(r1h["close"]) > float(r1h["ema50"]) > float(r1h["ema200"]):
                macro_1h_bias = "BULLISH"
                macro_tr = "Yükseliş"
            elif float(r1h["close"]) < float(r1h["ema50"]) < float(r1h["ema200"]):
                macro_1h_bias = "BEARISH"
                macro_tr = "Düşüş"
        b4 = trend_bias_4h_closed(e1h)
        if b4 == "BULLISH":
            macro_4h_bias = "BULLISH"
            macro4_tr = "Yükseliş"
        elif b4 == "BEARISH":
            macro_4h_bias = "BEARISH"
            macro4_tr = "Düşüş"

    move_1 = c5 - prev1
    move_2 = c5 - prev2
    shock: Literal["DUMP", "PUMP", "NONE"] = "NONE"
    shock_tr = "Şok Yok"
    if atr5 > 0:
        if move_1 < -1.5 * atr5 or move_2 < -2.0 * atr5:
            shock = "DUMP"
            shock_tr = "Sert Düşüş Şoku"
        elif move_1 > 1.5 * atr5 or move_2 > 2.0 * atr5:
            shock = "PUMP"
            shock_tr = "Sert Yükseliş Şoku"

    return BtcRegime(
        bias=bias,
        shock=shock,
        last_close=c5,
        atr_5m=atr5,
        summary_tr=f"4s: {macro4_tr} | 1s: {macro_tr} | 15d: {bias_tr} | {shock_tr} (BTC: {c5:,.1f})",
        macro_1h_bias=macro_1h_bias,
        macro_4h_bias=macro_4h_bias,
    )


def _check_trend_pullback(
    direction: Direction,
    row5: pd.Series,
    row15: pd.Series,
    row1h: pd.Series,
) -> tuple[bool, int, list[str]]:
    """Setup A (5m): Strong MTF aligned trend pullback to 5m EMA20 + VWAP reclaim."""
    adx15 = float(row15["adx14"])
    if adx15 < 22.0 or float(row5["vol_ratio"]) < 1.2:
        return False, 0, []

    if direction == "LONG":
        trend_1h = float(row1h["close"]) > float(row1h["ema50"]) > float(row1h["ema200"])
        trend_15m = float(row15["close"]) > float(row15["ema20"]) > float(row15["ema50"]) > float(row15["ema200"])
        touched = float(row5["low"]) <= float(row5["ema20"]) * 1.001
        reclaimed = (
            float(row5["close"]) > float(row5["open"])
            and float(row5["close"]) > float(row5["ema20"])
            and float(row5["close"]) > float(row5["vwap"])
        )
        rsi_ok = 42.0 <= float(row5["rsi14"]) <= 62.0
    else:
        trend_1h = float(row1h["close"]) < float(row1h["ema50"]) < float(row1h["ema200"])
        trend_15m = float(row15["close"]) < float(row15["ema20"]) < float(row15["ema50"]) < float(row15["ema200"])
        touched = float(row5["high"]) >= float(row5["ema20"]) * 0.999
        reclaimed = (
            float(row5["close"]) < float(row5["open"])
            and float(row5["close"]) < float(row5["ema20"])
            and float(row5["close"]) < float(row5["vwap"])
        )
        rsi_ok = 38.0 <= float(row5["rsi14"]) <= 58.0

    if not (trend_1h and trend_15m and touched and reclaimed and rsi_ok):
        return False, 0, []

    base_score = 41 + (4 if adx15 >= 26.0 else 0)
    reasons = [
        f"1s ve 15d tam hizalı güçlü trend (15d ADX: {adx15:.1f})",
        "5d EMA20 geri çekilmesinden VWAP üstü tepki kapanışı",
        f"RSI ({float(row5['rsi14']):.1f}) dengeli, hacim ({float(row5['vol_ratio']):.2f}x)",
    ]
    return True, base_score, reasons


def _check_extreme_reversal(
    direction: Direction,
    e15: pd.DataFrame,
    row1h: pd.Series,
) -> tuple[bool, int, list[str]]:
    """Setup B (15m): Extreme BB/RSI exhaustion + VWAP stretch reversal in non-runaway 1h regime."""
    if len(e15) < 3:
        return False, 0, []
    adx1h = float(row1h["adx14"])
    if adx1h > 32.0:
        return False, 0, []

    row15 = e15.iloc[-1]
    prev15 = e15.iloc[-2]
    if pd.isna(prev15["bb_z"]) or pd.isna(row15["vwap_dist_atr"]):
        return False, 0, []

    vol15 = float(row15["vol_ratio"])
    if vol15 < 1.4:
        return False, 0, []

    prev_z = float(prev15["bb_z"])
    prev_rsi = float(prev15["rsi14"])
    vwap_dist = float(row15["vwap_dist_atr"])

    if direction == "LONG":
        ok = (
            prev_z <= -2.2
            and prev_rsi <= 28.0
            and float(row15["close"]) > float(row15["open"])
            and vwap_dist <= -1.5
        )
    else:
        ok = (
            prev_z >= 2.2
            and prev_rsi >= 72.0
            and float(row15["close"]) < float(row15["open"])
            and vwap_dist >= 1.5
        )

    if not ok:
        return False, 0, []

    base_score = 41 + (4 if abs(prev_z) >= 2.6 else 0)
    reasons = [
        f"15d aşırı uzama sonrası dönüş mumu (BB-Z: {prev_z:+.2f}, RSI: {prev_rsi:.1f})",
        f"VWAP'tan {abs(vwap_dist):.2f}x ATR sapma + {vol15:.2f}x hacim",
        f"1s ADX ({adx1h:.1f}) kontrolsüz trend olmadığını doğruluyor",
    ]
    return True, base_score, reasons


def _check_momentum_breakout(
    direction: Direction,
    row5: pd.Series,
    row15: pd.Series,
    row1h: pd.Series,
    settings: Settings,
) -> tuple[bool, int, list[str]]:
    """Setup C (5m): Donchian 20-bar breakout aligned with 1h + 15m trend and volume surge."""
    adx15 = float(row15["adx14"])
    if adx15 < settings.min_adx_15m or float(row5["vol_ratio"]) < 1.5:
        return False, 0, []
    if pd.isna(row5["don_hi20"]) or pd.isna(row5["don_lo20"]):
        return False, 0, []

    if direction == "LONG":
        trend_1h = float(row1h["close"]) > float(row1h["ema50"]) > float(row1h["ema200"])
        trend_15m = float(row15["close"]) > float(row15["ema50"]) > float(row15["ema200"])
        broke = float(row5["close"]) > float(row5["don_hi20"])
        rsi_ok = 55.0 <= float(row5["rsi14"]) <= 75.0
    else:
        trend_1h = float(row1h["close"]) < float(row1h["ema50"]) < float(row1h["ema200"])
        trend_15m = float(row15["close"]) < float(row15["ema50"]) < float(row15["ema200"])
        broke = float(row5["close"]) < float(row5["don_lo20"])
        rsi_ok = 25.0 <= float(row5["rsi14"]) <= 45.0

    if not (trend_1h and trend_15m and broke and rsi_ok):
        return False, 0, []

    base_score = 39 + (5 if float(row5["vol_ratio"]) >= 2.0 else 0)
    reasons = [
        f"1s ve 15d trend yönünde (ADX: {adx15:.1f}) 20 bar Donchian kırılımı",
        f"Yüksek kırılım hacmi ({float(row5['vol_ratio']):.2f}x) ve momentum RSI ({float(row5['rsi14']):.1f})",
    ]
    return True, base_score, reasons


def has_1h_oi_candidate(e1h: pd.DataFrame, settings: Settings) -> list[Direction]:
    """Fast OHLCV-only 1h pre-filter for Setups D/E/F before fetching OI/taker endpoints."""
    if len(e1h) < 26:
        return []
    row = e1h.iloc[-1]
    cl = float(row["close"])
    op = float(row["open"])
    rsi = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50.0
    vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    if cl <= 0:
        return []

    dirs: list[Direction] = []
    if settings.enable_setup_d_crowded_squeeze:
        if rsi <= 34.0 and cl > op:
            dirs.append("LONG")
        elif rsi >= 66.0 and cl < op:
            dirs.append("SHORT")
    if settings.enable_setup_e_long_liq_flush:
        prev3 = float(e1h["close"].iloc[-4])
        if prev3 > 0 and ((cl - prev3) / prev3) * 100.0 <= -2.5 and vr >= 1.4:
            if "LONG" not in dirs:
                dirs.append("LONG")
    if settings.enable_setup_f_oi_breakout and vr >= 1.6:
        sw_hi = float(e1h["high"].iloc[-25:-1].max())
        sw_lo = float(e1h["low"].iloc[-25:-1].min())
        if cl > sw_hi and "LONG" not in dirs:
            dirs.append("LONG")
        elif cl < sw_lo and "SHORT" not in dirs:
            dirs.append("SHORT")
    return dirs


def _check_crowded_squeeze(
    direction: Direction,
    e1h: pd.DataFrame,
    deriv: DerivativesSnapshot,
) -> tuple[bool, int, list[str]]:
    """Setup D (1h): RSI extreme + rising coin-OI (>=+2.5%) + reversal candle + taker confirmation."""
    oi3 = deriv.oi_delta_3h_pct
    tr = deriv.taker_buy_sell_ratio_1h
    if oi3 is None or oi3 < 2.5 or tr is None or e1h.empty:
        return False, 0, []
    row = e1h.iloc[-1]
    rsi = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50.0
    cl = float(row["close"])
    op = float(row["open"])
    if direction == "LONG":
        if not (rsi <= 34.0 and cl > op and tr > 1.05):
            return False, 0, []
        side_txt = "satım bölgesinde sıkışan short'lara karşı"
    else:
        if not (rsi >= 66.0 and cl < op and tr < 0.95):
            return False, 0, []
        side_txt = "alım bölgesinde sıkışan long'lara karşı"

    base_score = min(45, 40 + int(max(0.0, oi3 - 2.5)))
    reasons = [
        f"1s RSI ({rsi:.1f}) aşırı {side_txt} dönüş mumu kapandı",
        f"3s coin-bazlı OI yükseldi (+%{oi3:.2f}) ve Taker oranı onayladı ({tr:.2f})",
    ]
    return True, base_score, reasons


def _check_long_liq_flush(
    direction: Direction,
    e1h: pd.DataFrame,
    deriv: DerivativesSnapshot,
) -> tuple[bool, int, list[str]]:
    """Setup E (1h, LONG-only): sharp drop + coin-OI flush (<=-2.5%) + elevated volume."""
    oi3 = deriv.oi_delta_3h_pct
    if direction != "LONG" or oi3 is None or oi3 > -2.5 or len(e1h) < 4:
        return False, 0, []
    row = e1h.iloc[-1]
    cl = float(row["close"])
    prev3 = float(e1h["close"].iloc[-4])
    vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    if prev3 <= 0 or vr < 1.4:
        return False, 0, []
    ret3 = ((cl - prev3) / prev3) * 100.0
    if ret3 > -2.5:
        return False, 0, []

    base_score = min(45, 42 + int(max(0.0, abs(oi3) - 2.5)))
    reasons = [
        f"3s içinde sert düşüş (%{ret3:.2f}) ile coin-bazlı OI temizlendi (%{oi3:.2f})",
        f"Yüksek tasfiye hacmi ({vr:.2f}x) sonrası long-likidasyon tepki kurulumu",
    ]
    return True, base_score, reasons


def _check_oi_expansion_breakout(
    direction: Direction,
    e1h: pd.DataFrame,
    deriv: DerivativesSnapshot,
) -> tuple[bool, int, list[str]]:
    """Setup F (1h): 24h swing breakout backed by fresh coin-OI (>=+1.5%) & aggressive taker flow."""
    oi1 = deriv.oi_delta_1h_pct
    tr = deriv.taker_buy_sell_ratio_1h
    if oi1 is None or oi1 < 1.5 or tr is None or len(e1h) < 26:
        return False, 0, []
    row = e1h.iloc[-1]
    cl = float(row["close"])
    vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    if vr < 1.6:
        return False, 0, []
    sw_hi = float(e1h["high"].iloc[-25:-1].max())
    sw_lo = float(e1h["low"].iloc[-25:-1].min())
    if direction == "LONG":
        if not (cl > sw_hi and tr >= 1.10):
            return False, 0, []
        lvl_txt = "24s zirve"
    else:
        if not (cl < sw_lo and tr <= 0.909):
            return False, 0, []
        lvl_txt = "24s dip"

    base_score = min(45, 42 + int(max(0.0, oi1 - 1.5)))
    reasons = [
        f"{lvl_txt} kırılımı taze coin-bazlı OI girişiyle desteklendi (+%{oi1:.2f})",
        f"Yüksek kırılım hacmi ({vr:.2f}x) ve agresif Taker akışı ({tr:.2f})",
    ]
    return True, base_score, reasons


def _passes_breakout_bar_quality(
    direction: Direction,
    row: pd.Series,
    require_ema200: bool,
    max_wick_ratio: float,
) -> bool:
    """Rejects breakouts below/above 1h EMA200 or with heavy rejection wicks (> max_wick_ratio)."""
    if require_ema200 and "ema200" in row.index and pd.notna(row["ema200"]):
        cl = float(row["close"])
        e200 = float(row["ema200"])
        if direction == "LONG" and cl <= e200:
            return False
        if direction == "SHORT" and cl >= e200:
            return False
    if max_wick_ratio > 0.0:
        hi, lo, op, cl = float(row["high"]), float(row["low"]), float(row["open"]), float(row["close"])
        rng = hi - lo
        if rng > 0:
            wick_rej = ((hi - max(op, cl)) / rng) if direction == "LONG" else ((min(op, cl) - lo) / rng)
            if wick_rej > max_wick_ratio:
                return False
    return True


def _check_asia_range_bo(
    direction: Direction,
    e1h: pd.DataFrame,
    bias_4h: str,
    btc_4h_bias: str = "NEUTRAL",
    require_btc_4h: bool = False,
    require_ema200: bool = False,
    max_wick_ratio: float = 0.0,
) -> tuple[bool, int, list[str]]:
    """Alpha Setup G (1h): 00-07 UTC Asian range breakout (07-16 UTC) aligned with closed 4h EMA20/50."""
    if not isinstance(e1h.index, pd.DatetimeIndex) or len(e1h) < 12:
        return False, 0, []
    if (direction == "LONG" and bias_4h != "BULLISH") or (direction == "SHORT" and bias_4h != "BEARISH"):
        return False, 0, []
    if require_btc_4h and (
        (direction == "LONG" and btc_4h_bias != "BULLISH") or (direction == "SHORT" and btc_4h_bias != "BEARISH")
    ):
        return False, 0, []
    row = e1h.iloc[-1]
    if not _passes_breakout_bar_quality(direction, row, require_ema200, max_wick_ratio):
        return False, 0, []
    prev = e1h.iloc[-2]
    cl = float(row["close"])
    pcl = float(prev["close"])
    vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    if cl <= 0 or pcl <= 0 or vr < 1.2:
        return False, 0, []

    idx = e1h.index.tz_convert("UTC") if e1h.index.tz is not None else e1h.index.tz_localize("UTC")
    last_ts = idx[-1]
    if not (7 <= last_ts.hour <= 16):
        return False, 0, []
    day_mask = (idx.floor("D") == last_ts.floor("D")) & (idx.hour < 7)
    asia = e1h.loc[day_mask]
    if len(asia) < 5:
        return False, 0, []
    asia_h = float(asia["high"].max())
    asia_l = float(asia["low"].min())
    if asia_h <= 0 or asia_l <= 0:
        return False, 0, []

    if direction == "LONG":
        if not (cl > asia_h and pcl <= asia_h):
            return False, 0, []
        txt = f"00–07 UTC Asya zirvesi ({asia_h:.6g}) hacimle ({vr:.2f}x) yukarı kırıldı"
    else:
        if not (cl < asia_l and pcl >= asia_l):
            return False, 0, []
        txt = f"00–07 UTC Asya dibi ({asia_l:.6g}) hacimle ({vr:.2f}x) aşağı kırıldı"

    score = min(90, 78 + int(min(10.0, vr)))
    return True, score, [
        txt,
        f"Kapalı 4s EMA20/EMA50 trendi yönü destekliyor ({bias_4h}) | +1R sonrası SL başabaş",
    ]


def _check_bb_squeeze_bo(
    direction: Direction,
    e1h: pd.DataFrame,
    bias_4h: str,
    btc_4h_bias: str = "NEUTRAL",
    require_btc_4h: bool = False,
    require_ema200: bool = False,
    max_wick_ratio: float = 0.0,
) -> tuple[bool, int, list[str]]:
    """Alpha Setup I (1h): Prior BB width percentile < 25% + |BB_z| > 2.0 + vol >= 1.5x + closed 4h trend."""
    if len(e1h) < 105 or "bb_width_pct" not in e1h.columns:
        return False, 0, []
    if (direction == "LONG" and bias_4h != "BULLISH") or (direction == "SHORT" and bias_4h != "BEARISH"):
        return False, 0, []
    if require_btc_4h and (
        (direction == "LONG" and btc_4h_bias != "BULLISH") or (direction == "SHORT" and btc_4h_bias != "BEARISH")
    ):
        return False, 0, []
    row = e1h.iloc[-1]
    if not _passes_breakout_bar_quality(direction, row, require_ema200, max_wick_ratio):
        return False, 0, []
    prev_wp = e1h["bb_width_pct"].iloc[-2]
    bb_z = row["bb_z"]
    vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    if pd.isna(prev_wp) or pd.isna(bb_z) or float(prev_wp) >= 0.25 or vr < 1.5:
        return False, 0, []
    bb_zf = float(bb_z)
    if direction == "LONG" and bb_zf <= 2.0:
        return False, 0, []
    if direction == "SHORT" and bb_zf >= -2.0:
        return False, 0, []

    score = min(89, 77 + int(min(10.0, vr)))
    side_tr = "yukarı" if direction == "LONG" else "aşağı"
    return True, score, [
        f"100s BB sıkışması (%{float(prev_wp) * 100:.0f} dilim) sonrası {side_tr} genişleme (Z={bb_zf:+.2f}, hacim {vr:.2f}x)",
        f"Kapalı 4s EMA20/EMA50 trendi uyumlu ({bias_4h}) | +1R sonrası SL başabaş",
    ]


def _check_rsi_hook_pullback(
    direction: Direction,
    e1h: pd.DataFrame,
    bias_4h: str,
    btc_4h_bias: str,
) -> tuple[bool, int, list[str]]:
    """Alpha Setup H (1h): RSI14 crosses back above 40 / below 60 inside aligned coin+BTC closed 4h trend."""
    if len(e1h) < 30:
        return False, 0, []
    if direction == "LONG" and not (bias_4h == "BULLISH" and btc_4h_bias == "BULLISH"):
        return False, 0, []
    if direction == "SHORT" and not (bias_4h == "BEARISH" and btc_4h_bias == "BEARISH"):
        return False, 0, []
    row = e1h.iloc[-1]
    prev = e1h.iloc[-2]
    r_cur, r_prev = row["rsi14"], prev["rsi14"]
    if pd.isna(r_cur) or pd.isna(r_prev):
        return False, 0, []
    rc, rp = float(r_cur), float(r_prev)
    cl, op = float(row["close"]), float(row["open"])
    if direction == "LONG":
        if not (rp < 40.0 and rc >= 40.0 and cl > op):
            return False, 0, []
        txt = f"1s RSI14 ({rp:.1f} → {rc:.1f}) 40 üstüne yeşil mumla döndü"
    else:
        if not (rp > 60.0 and rc <= 60.0 and cl < op):
            return False, 0, []
        txt = f"1s RSI14 ({rp:.1f} → {rc:.1f}) 60 altına kırmızı mumla döndü"

    depth = min(10.0, abs(50.0 - rp) / 5.0)
    score = min(88, 76 + int(depth))
    return True, score, [
        txt,
        f"Hem parite hem BTC kapalı 4s EMA20/EMA50 trendi uyumlu ({bias_4h}) | +1R sonrası SL başabaş",
    ]


def has_1h_alpha_candidate(
    e1h: pd.DataFrame,
    btc_regime: BtcRegime,
    settings: Settings,
    is_btc: bool = False,
) -> list[Direction]:
    """Fast OHLCV-only 1h filter for validated Alpha Ensemble setups (ASIA_BO, SQZ_BO, RSI_HOOK)."""
    if not (settings.enable_setup_asia_bo or settings.enable_setup_sqz_bo or settings.enable_setup_rsi_hook):
        return []
    if len(e1h) < 105:
        return []
    bias_4h = trend_bias_4h_closed(e1h)
    if bias_4h == "NEUTRAL":
        return []
    d: Direction = "LONG" if bias_4h == "BULLISH" else "SHORT"
    btc_shock_blocks = (not is_btc) and (
        (d == "LONG" and btc_regime.shock == "DUMP") or (d == "SHORT" and btc_regime.shock == "PUMP")
    )
    if btc_shock_blocks:
        return []
    req_b4 = settings.require_btc_4h_on_breakouts
    req_e200 = settings.require_1h_ema200_on_breakouts
    max_wk = settings.max_breakout_wick_ratio
    b4_btc = btc_regime.macro_4h_bias
    if settings.enable_setup_asia_bo and _check_asia_range_bo(d, e1h, bias_4h, b4_btc, req_b4, req_e200, max_wk)[0]:
        return [d]
    if settings.enable_setup_sqz_bo and _check_bb_squeeze_bo(d, e1h, bias_4h, b4_btc, req_b4, req_e200, max_wk)[0]:
        return [d]
    if settings.enable_setup_rsi_hook and _check_rsi_hook_pullback(d, e1h, bias_4h, b4_btc)[0]:
        return [d]
    return []


def _score_confluence(
    direction: Direction,
    setup_type: SetupType,
    base_structure_score: int,
    vol_r: float,
    deriv: DerivativesSnapshot,
    btc_regime: BtcRegime,
    is_btc: bool,
    settings: Settings | None = None,
) -> tuple[int, list[str]]:
    """Combines structure (45) + momentum/volume (20) + derivatives/heatmap (20) + BTC (15) - liq trap."""
    reasons: list[str] = []
    score = min(45, base_structure_score)

    # Momentum / Volume (max 20)
    mom_pts = 8
    if vol_r >= 2.0:
        mom_pts += 12
    elif vol_r >= 1.5:
        mom_pts += 8
    elif vol_r >= 1.2:
        mom_pts += 4
    score += min(20, mom_pts)

    # Derivatives / Orderbook / Taker / Heatmap (max 20)
    deriv_pts = 8
    if setup_type == "TREND_PULLBACK" and deriv.oi_delta_3h_pct is not None:
        if deriv.oi_delta_3h_pct < 0:
            deriv_pts += 3
            reasons.append(f"3s coin-OI hafif temizlenmiş (%{deriv.oi_delta_3h_pct:.2f})")
    elif deriv.oi_delta_15m_pct is not None and setup_type not in OI_SETUPS_1H:
        if deriv.oi_delta_15m_pct > 0.3:
            deriv_pts += 6
            reasons.append(f"Açık Pozisyon (OI) 15d artıyor (+%{deriv.oi_delta_15m_pct:.2f})")
        elif deriv.oi_delta_15m_pct < -0.5:
            deriv_pts -= 3

    if setup_type in ("CROWDED_SQUEEZE", "OI_EXPANSION_BREAKOUT", "LONG_LIQ_FLUSH"):
        deriv_pts += 6

    if deriv.taker_buy_sell_ratio_1h is not None and setup_type not in ("CROWDED_SQUEEZE", "OI_EXPANSION_BREAKOUT"):
        tr = deriv.taker_buy_sell_ratio_1h
        if (direction == "LONG" and tr >= 1.05) or (direction == "SHORT" and tr <= 0.95):
            deriv_pts += 4
            reasons.append(f"1s Taker akışı {direction} yönlü ({tr:.2f})")
        elif (direction == "LONG" and tr <= 0.85) or (direction == "SHORT" and tr >= 1.18):
            deriv_pts -= 3

    if deriv.orderbook_imbalance is not None:
        ob = deriv.orderbook_imbalance
        if (direction == "LONG" and ob > 0.12) or (direction == "SHORT" and ob < -0.12):
            deriv_pts += 6
            reasons.append(f"Emir defteri {direction} yönlü baskın ({ob:+.2f})")
        elif (direction == "LONG" and ob < -0.25) or (direction == "SHORT" and ob > 0.25):
            deriv_pts -= 4

    if (
        setup_type in TREND_SETUPS_5M
        and deriv.rsi_1h_pct is not None
        and deriv.rsi_15m_pct is not None
    ):
        deriv_pts += 4
        reasons.append(f"RSI Isı Haritası uyumlu (1s sıra %{deriv.rsi_1h_pct:.0f} | 15d sıra %{deriv.rsi_15m_pct:.0f})")

    if abs(deriv.funding_rate) <= 0.0002:
        deriv_pts += 2
    score += max(0, min(20, deriv_pts))

    # BTC Alignment (max 15)
    if is_btc:
        btc_pts = 12
    elif setup_type in ("EXTREME_REVERSAL", "CROWDED_SQUEEZE", "LONG_LIQ_FLUSH"):
        btc_pts = 10
        if setup_type == "LONG_LIQ_FLUSH" and btc_regime.shock == "DUMP":
            reasons.append("Dikkat: BTC kısa vadeli düşüş şoku altında")
    elif (direction == "LONG" and btc_regime.bias == "BULLISH") or (
        direction == "SHORT" and btc_regime.bias == "BEARISH"
    ):
        btc_pts = 15
        reasons.append("BTC 15d rejimi yönü destekliyor")
    elif btc_regime.bias == "NEUTRAL":
        btc_pts = 10 if setup_type == "OI_EXPANSION_BREAKOUT" else 8
    else:
        btc_pts = 6 if setup_type == "OI_EXPANSION_BREAKOUT" else 3
        reasons.append("Dikkat: BTC 15d eğilimi ters yönde")
    score += btc_pts

    if (
        settings is not None
        and settings.enable_liq_trap_penalty
        and deriv.liq_trap_price is not None
    ):
        score -= settings.liq_trap_penalty_pts
        reasons.insert(
            0,
            f"⚠️ SL yakınında yoğun tahmini likidasyon kümesi (stop-avı riski, -{settings.liq_trap_penalty_pts} puan)",
        )

    return max(0, min(100, score)), reasons


def _check_directional_drift(
    direction: Direction,
    signal_close: float,
    live_price: float,
    sig_atr: float,
) -> str | None:
    """Allows favorable pullbacks; rejects late chasing (>0.55x ATR) or excessive adverse move (>0.85x ATR)."""
    diff = (live_price - signal_close) if direction == "LONG" else (signal_close - live_price)
    if diff > 0.55 * sig_atr:
        return f"{direction}: Fiyat sinyal yönünde >0.55x ATR kaçmış (geç giriş)"
    if diff < -0.85 * sig_atr:
        return f"{direction}: Fiyat stop yönüne >0.85x ATR kaymış"
    return None


def evaluate_symbol_setup(
    symbol: str,
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    live_price: float,
    btc_regime: BtcRegime,
    deriv: DerivativesSnapshot,
    settings: Settings,
    drop_live_bar: bool = True,
    precomputed: bool = False,
) -> ScanResult:
    """Evaluates closed bars across 5m/15m/1h for Setup A, B, or C."""
    rejections: list[str] = []

    if precomputed:
        e5, e15, e1h = df_5m, df_15m, df_1h
    else:
        e5 = enrich_indicators(df_5m, drop_live_bar=drop_live_bar) if not df_5m.empty else df_5m
        e15 = enrich_indicators(df_15m, drop_live_bar=drop_live_bar) if not df_15m.empty else df_15m
        e1h = enrich_indicators(df_1h, drop_live_bar=drop_live_bar)

    any_5m_enabled = (
        settings.enable_setup_a_pullback
        or settings.enable_setup_b_reversal
        or settings.enable_setup_c_breakout
    )
    any_1h_oi_enabled = (
        settings.enable_setup_d_crowded_squeeze
        or settings.enable_setup_e_long_liq_flush
        or settings.enable_setup_f_oi_breakout
    )
    any_1h_alpha_enabled = (
        settings.enable_setup_asia_bo
        or settings.enable_setup_sqz_bo
        or settings.enable_setup_rsi_hook
    )
    has_5m_15m = len(e5) >= 210 and len(e15) >= 210
    if len(e1h) < 210 or (not has_5m_15m and not (any_1h_oi_enabled or any_1h_alpha_enabled)):
        return ScanResult(symbol=symbol, signal=None, rejection_reasons_tr=["Yetersiz geçmiş mum verisi (<210 kapalı bar)"])

    if deriv.spread_pct > settings.max_spread_pct:
        return ScanResult(
            symbol=symbol,
            signal=None,
            rejection_reasons_tr=[f"Bid/Ask makası çok geniş (%{deriv.spread_pct * 100:.3f} > %{settings.max_spread_pct * 100:.3f})"],
        )

    session_block_reason: str | None = None
    if any_5m_enabled and has_5m_15m and isinstance(e5.index, pd.DatetimeIndex):
        last_ts = e5.index[-1]
        utc_ts = last_ts.tz_convert("UTC") if last_ts.tz is not None else last_ts.tz_localize("UTC")
        close_hour = (utc_ts + pd.Timedelta(minutes=5)).hour
        if settings.block_vwap_reset_hours and close_hour in (0, 1):
            session_block_reason = "VWAP günlük sıfırlama saati (00:00–01:59 UTC / 03:00–04:59 TR)"
        elif settings.enable_session_filter and not (settings.session_start_utc <= close_hour <= settings.session_end_utc):
            session_block_reason = (
                f"Aktif yüksek likidite seansı dışı ({settings.session_start_utc:02d}:00–{settings.session_end_utc:02d}:59 UTC)"
            )

    has_oi_data = deriv.oi_delta_3h_pct is not None or deriv.oi_delta_1h_pct is not None
    if session_block_reason and not ((any_1h_oi_enabled and has_oi_data) or any_1h_alpha_enabled):
        return ScanResult(symbol=symbol, signal=None, rejection_reasons_tr=[session_block_reason])

    row1h = e1h.iloc[-1]
    atr1h = float(row1h["atr14"]) if pd.notna(row1h["atr14"]) else 0.0
    row5 = e5.iloc[-1] if has_5m_15m else row1h
    row15 = e15.iloc[-1] if has_5m_15m else row1h
    atr5 = float(row5["atr14"]) if (has_5m_15m and pd.notna(row5["atr14"])) else 0.0
    atr15 = float(row15["atr14"]) if (has_5m_15m and pd.notna(row15["atr14"])) else 0.0

    if float(row1h["close"]) <= 0 or (atr1h <= 0 and (atr5 <= 0 or atr15 <= 0)):
        return ScanResult(symbol=symbol, signal=None, rejection_reasons_tr=["Geçersiz ATR veya fiyat verisi"])

    if session_block_reason:
        rejections.append(session_block_reason)

    bias_4h = trend_bias_4h_closed(e1h) if any_1h_alpha_enabled else "NEUTRAL"
    is_btc = symbol == "BTC/USDT:USDT"
    best_signal: SetupSignal | None = None

    for direction in ("LONG", "SHORT"):
        dir_lit: Direction = direction

        btc_shock_blocks = False
        if not is_btc:
            if dir_lit == "LONG" and btc_regime.shock == "DUMP":
                rejections.append("LONG: BTC sert düşüş şoku nedeniyle engellendi")
                btc_shock_blocks = True
            elif dir_lit == "SHORT" and btc_regime.shock == "PUMP":
                rejections.append("SHORT: BTC sert yükseliş şoku nedeniyle engellendi")
                btc_shock_blocks = True

        if dir_lit == "LONG" and deriv.funding_rate > 0.0005:
            rejections.append(f"LONG: Fonlama oranı aşırı pozitif (%{deriv.funding_rate * 100:.3f})")
            continue
        if dir_lit == "SHORT" and deriv.funding_rate < -0.0005:
            rejections.append(f"SHORT: Fonlama oranı aşırı negatif (%{deriv.funding_rate * 100:.3f})")
            continue

        matched: list[tuple[SetupType, SignalTimeframe, int, list[str]]] = []
        if has_5m_15m and atr5 > 0 and atr15 > 0 and not session_block_reason and not btc_shock_blocks:
            if settings.enable_setup_a_pullback:
                ok_a, pts_a, reasons_a = _check_trend_pullback(dir_lit, row5, row15, row1h)
                if ok_a:
                    matched.append(("TREND_PULLBACK", "5m", pts_a, reasons_a))
            if settings.enable_setup_b_reversal:
                ok_b, pts_b, reasons_b = _check_extreme_reversal(dir_lit, e15, row1h)
                if ok_b:
                    matched.append(("EXTREME_REVERSAL", "15m", pts_b, reasons_b))
            if settings.enable_setup_c_breakout:
                ok_c, pts_c, reasons_c = _check_momentum_breakout(dir_lit, row5, row15, row1h, settings)
                if ok_c:
                    matched.append(("MOMENTUM_BREAKOUT", "5m", pts_c, reasons_c))

        if atr1h > 0:
            if settings.enable_setup_asia_bo and not btc_shock_blocks:
                ok_g, pts_g, reasons_g = _check_asia_range_bo(
                    dir_lit, e1h, bias_4h, btc_regime.macro_4h_bias, settings.require_btc_4h_on_breakouts,
                    settings.require_1h_ema200_on_breakouts, settings.max_breakout_wick_ratio,
                )
                if ok_g:
                    matched.append(("ASIA_RANGE_BO", "1h", pts_g, reasons_g))
            if settings.enable_setup_sqz_bo and not btc_shock_blocks:
                ok_i, pts_i, reasons_i = _check_bb_squeeze_bo(
                    dir_lit, e1h, bias_4h, btc_regime.macro_4h_bias, settings.require_btc_4h_on_breakouts,
                    settings.require_1h_ema200_on_breakouts, settings.max_breakout_wick_ratio,
                )
                if ok_i:
                    matched.append(("BB_SQUEEZE_BO", "1h", pts_i, reasons_i))
            if settings.enable_setup_rsi_hook and not btc_shock_blocks:
                ok_h, pts_h, reasons_h = _check_rsi_hook_pullback(dir_lit, e1h, bias_4h, btc_regime.macro_4h_bias)
                if ok_h:
                    matched.append(("RSI_HOOK_PULLBACK", "1h", pts_h, reasons_h))
            if settings.enable_setup_d_crowded_squeeze and not btc_shock_blocks:
                ok_d, pts_d, reasons_d = _check_crowded_squeeze(dir_lit, e1h, deriv)
                if ok_d:
                    matched.append(("CROWDED_SQUEEZE", "1h", pts_d, reasons_d))
            if settings.enable_setup_e_long_liq_flush:
                ok_e, pts_e, reasons_e = _check_long_liq_flush(dir_lit, e1h, deriv)
                if ok_e:
                    matched.append(("LONG_LIQ_FLUSH", "1h", pts_e, reasons_e))
            if settings.enable_setup_f_oi_breakout and not btc_shock_blocks:
                ok_f, pts_f, reasons_f = _check_oi_expansion_breakout(dir_lit, e1h, deriv)
                if ok_f:
                    matched.append(("OI_EXPANSION_BREAKOUT", "1h", pts_f, reasons_f))

        if not matched:
            if not btc_shock_blocks and not session_block_reason:
                rejections.append(f"{dir_lit}: Aktif kurulum koşulları oluşmadı")
            continue

        # Cross-sectional RSI Heatmap filter for 5m trend setups (1h leader + 15m dip)
        if (
            settings.enable_rsi_heatmap_filter
            and deriv.rsi_1h_pct is not None
            and deriv.rsi_15m_pct is not None
            and any(m[0] in TREND_SETUPS_5M for m in matched)
        ):
            hm_ok = (
                (deriv.rsi_1h_pct >= settings.rsi_heatmap_1h_min_pct and deriv.rsi_15m_pct <= settings.rsi_heatmap_15m_max_pct)
                if dir_lit == "LONG"
                else (
                    deriv.rsi_1h_pct <= (100.0 - settings.rsi_heatmap_1h_min_pct)
                    and deriv.rsi_15m_pct >= (100.0 - settings.rsi_heatmap_15m_max_pct)
                )
            )
            if not hm_ok:
                rejections.append(
                    f"{dir_lit}: RSI Isı Haritası uyumsuz (1s sıra %{deriv.rsi_1h_pct:.0f}, 15d sıra %{deriv.rsi_15m_pct:.0f})"
                )
                matched = [m for m in matched if m[0] not in TREND_SETUPS_5M]
                if not matched:
                    continue

        # Enforce BTC 1h macro trend alignment on 5m trend setups (TREND_PULLBACK & MOMENTUM_BREAKOUT)
        if settings.require_btc_1h_trend and any(m[0] in TREND_SETUPS_5M for m in matched):
            btc_macro_ok = (
                (dir_lit == "LONG" and btc_regime.macro_1h_bias == "BULLISH")
                or (dir_lit == "SHORT" and btc_regime.macro_1h_bias == "BEARISH")
            )
            if not btc_macro_ok:
                non_trend = [m for m in matched if m[0] not in TREND_SETUPS_5M]
                if not non_trend:
                    rejections.append(
                        f"{dir_lit}: BTC 1s makro trendi ({btc_regime.macro_1h_bias}) yönü desteklemiyor"
                    )
                    continue
                matched = non_trend

        # Veto counter-BTC 5m trend setups on altcoins when BTC 15m bias is strongly opposite
        if (
            not is_btc
            and any(m[0] in TREND_SETUPS_5M for m in matched)
            and (
                (dir_lit == "LONG" and btc_regime.bias == "BEARISH")
                or (dir_lit == "SHORT" and btc_regime.bias == "BULLISH")
            )
        ):
            non_trend = [m for m in matched if m[0] not in TREND_SETUPS_5M]
            if not non_trend:
                rejections.append(f"{dir_lit}: BTC 15d eğilimi ters yönde (Trend kurulumu engellendi)")
                continue
            matched = non_trend

        matched.sort(key=lambda x: x[2], reverse=True)
        for setup_type, sig_tf, base_pts, setup_reasons in matched:
            sig_row = row1h if sig_tf == "1h" else (row15 if sig_tf == "15m" else row5)
            sig_close = float(sig_row["close"])
            sig_atr = atr1h if sig_tf == "1h" else (atr15 if sig_tf == "15m" else atr5)
            if sig_atr <= 0 or sig_close <= 0:
                continue
            vol_for_score = float(sig_row["vol_ratio"]) if pd.notna(sig_row["vol_ratio"]) else 1.0

            if drop_live_bar:
                drift_err = _check_directional_drift(dir_lit, sig_close, live_price, sig_atr)
                if drift_err:
                    rejections.append(drift_err)
                    continue

            if setup_type in ALPHA_SETUPS_1H:
                total_score = int(base_pts)
                extra_reasons: list[str] = []
                if deriv.liq_magnet_price is not None:
                    extra_reasons.append(f"Yakın tahmini likidasyon mıknatısı: {deriv.liq_magnet_price:.6g}")
                if deriv.liq_trap_price is not None:
                    extra_reasons.append(f"Bilgi: SL yakınında likidasyon kümesi ({deriv.liq_trap_price:.6g})")
            else:
                total_score, extra_reasons = _score_confluence(
                    dir_lit, setup_type, base_pts, vol_for_score, deriv, btc_regime, is_btc, settings=settings
                )

            if total_score < settings.min_signal_score:
                rejections.append(
                    f"{dir_lit} ({SETUP_NAMES_TR[setup_type]}): Skor yetersiz ({total_score}/{settings.min_signal_score})"
                )
                continue

            recent_src = e5 if has_5m_15m else e1h
            recent_5 = recent_src.iloc[-5:]
            bar_ts_str = str(sig_row.name) if sig_row.name is not None else ""
            candidate = SetupSignal(
                symbol=symbol,
                direction=dir_lit,
                setup_type=setup_type,
                setup_name_tr=SETUP_NAMES_TR[setup_type],
                signal_tf=sig_tf,
                score=total_score,
                signal_close=sig_close,
                live_price=live_price,
                atr_5m=atr5,
                atr_15m=atr15,
                atr_1h=atr1h,
                signal_bar_low=float(sig_row["low"]),
                signal_bar_high=float(sig_row["high"]),
                recent_5_low=float(recent_5["low"].min()),
                recent_5_high=float(recent_5["high"].max()),
                rsi14_5m=float(row5["rsi14"]) if pd.notna(row5["rsi14"]) else 50.0,
                adx14_15m=float(row15["adx14"]) if pd.notna(row15["adx14"]) else 0.0,
                vol_ratio_5m=float(row5["vol_ratio"]) if pd.notna(row5["vol_ratio"]) else 1.0,
                deriv=deriv,
                btc_regime=btc_regime,
                reasons_tr=setup_reasons + extra_reasons,
                signal_bar_ts=bar_ts_str,
            )
            if best_signal is None or candidate.score > best_signal.score:
                best_signal = candidate

    return ScanResult(symbol=symbol, signal=best_signal, rejection_reasons_tr=rejections if best_signal is None else [])
