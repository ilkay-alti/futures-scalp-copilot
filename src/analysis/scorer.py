from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from src.analysis.indicators import enrich_indicators
from src.config import Settings

Direction = Literal["LONG", "SHORT"]
SetupType = Literal["TREND_PULLBACK", "EXTREME_REVERSAL", "MOMENTUM_BREAKOUT"]
SignalTimeframe = Literal["5m", "15m"]

SETUP_NAMES_TR: dict[SetupType, str] = {
    "TREND_PULLBACK": "Güçlü Trend Geri Çekilmesi (5d)",
    "EXTREME_REVERSAL": "Aşırı Uzama Dönüşü (15d)",
    "MOMENTUM_BREAKOUT": "Momentum Kırılımı (5d)",
}


@dataclass
class BtcRegime:
    bias: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    shock: Literal["DUMP", "PUMP", "NONE"]
    last_close: float
    atr_5m: float
    summary_tr: str
    macro_1h_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"


@dataclass
class DerivativesSnapshot:
    funding_rate: float = 0.0
    spread_pct: float = 0.0
    oi_delta_15m_pct: float | None = None
    oi_delta_1h_pct: float | None = None
    orderbook_imbalance: float | None = None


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
    macro_tr = "Nötr"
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
        summary_tr=f"15d: {bias_tr} | 1s Makro: {macro_tr} | {shock_tr} (BTC: {c5:,.1f})",
        macro_1h_bias=macro_1h_bias,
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


def _score_confluence(
    direction: Direction,
    setup_type: SetupType,
    base_structure_score: int,
    vol_r: float,
    deriv: DerivativesSnapshot,
    btc_regime: BtcRegime,
    is_btc: bool,
) -> tuple[int, list[str]]:
    """Combines structure (45) + momentum/volume (20) + derivatives (20) + BTC alignment (15)."""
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

    # Derivatives / Orderbook (max 20)
    deriv_pts = 8
    if deriv.oi_delta_15m_pct is not None:
        if deriv.oi_delta_15m_pct > 0.3:
            deriv_pts += 6
            reasons.append(f"Açık Pozisyon (OI) 15d artıyor (+%{deriv.oi_delta_15m_pct:.2f})")
        elif deriv.oi_delta_15m_pct < -0.5:
            deriv_pts -= 3
    if deriv.orderbook_imbalance is not None:
        ob = deriv.orderbook_imbalance
        if (direction == "LONG" and ob > 0.12) or (direction == "SHORT" and ob < -0.12):
            deriv_pts += 6
            reasons.append(f"Emir defteri {direction} yönlü baskın ({ob:+.2f})")
        elif (direction == "LONG" and ob < -0.25) or (direction == "SHORT" and ob > 0.25):
            deriv_pts -= 4
    if abs(deriv.funding_rate) <= 0.0002:
        deriv_pts += 2
    score += max(0, min(20, deriv_pts))

    # BTC Alignment (max 15)
    if is_btc:
        btc_pts = 12
    elif setup_type == "EXTREME_REVERSAL":
        btc_pts = 10
    elif (direction == "LONG" and btc_regime.bias == "BULLISH") or (
        direction == "SHORT" and btc_regime.bias == "BEARISH"
    ):
        btc_pts = 15
        reasons.append("BTC 15d rejimi yönü destekliyor")
    elif btc_regime.bias == "NEUTRAL":
        btc_pts = 8
    else:
        btc_pts = 3
        reasons.append("Dikkat: BTC 15d eğilimi ters yönde")
    score += btc_pts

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
        e5 = enrich_indicators(df_5m, drop_live_bar=drop_live_bar)
        e15 = enrich_indicators(df_15m, drop_live_bar=drop_live_bar)
        e1h = enrich_indicators(df_1h, drop_live_bar=drop_live_bar)

    if len(e5) < 210 or len(e15) < 210 or len(e1h) < 210:
        return ScanResult(symbol=symbol, signal=None, rejection_reasons_tr=["Yetersiz geçmiş mum verisi (<210 kapalı bar)"])

    if deriv.spread_pct > settings.max_spread_pct:
        return ScanResult(
            symbol=symbol,
            signal=None,
            rejection_reasons_tr=[f"Bid/Ask makası çok geniş (%{deriv.spread_pct * 100:.3f} > %{settings.max_spread_pct * 100:.3f})"],
        )

    if isinstance(e5.index, pd.DatetimeIndex):
        last_ts = e5.index[-1]
        utc_ts = last_ts.tz_convert("UTC") if last_ts.tz is not None else last_ts.tz_localize("UTC")
        close_hour = (utc_ts + pd.Timedelta(minutes=5)).hour
        if settings.block_vwap_reset_hours and close_hour in (0, 1):
            return ScanResult(
                symbol=symbol,
                signal=None,
                rejection_reasons_tr=["VWAP günlük sıfırlama saati (00:00–01:59 UTC / 03:00–04:59 TR)"],
            )
        if settings.enable_session_filter and not (settings.session_start_utc <= close_hour <= settings.session_end_utc):
            return ScanResult(
                symbol=symbol,
                signal=None,
                rejection_reasons_tr=[
                    f"Aktif yüksek likidite seansı dışı ({settings.session_start_utc:02d}:00–{settings.session_end_utc:02d}:59 UTC)"
                ],
            )

    row5 = e5.iloc[-1]
    row15 = e15.iloc[-1]
    row1h = e1h.iloc[-1]
    atr5 = float(row5["atr14"])
    atr15 = float(row15["atr14"])

    if atr5 <= 0 or atr15 <= 0 or float(row5["close"]) <= 0 or float(row15["close"]) <= 0:
        return ScanResult(symbol=symbol, signal=None, rejection_reasons_tr=["Geçersiz ATR veya fiyat verisi"])

    is_btc = symbol == "BTC/USDT:USDT"
    best_signal: SetupSignal | None = None

    for direction in ("LONG", "SHORT"):
        dir_lit: Direction = direction
        vetoed = False

        if not is_btc:
            if dir_lit == "LONG" and btc_regime.shock == "DUMP":
                rejections.append("LONG: BTC sert düşüş şoku nedeniyle engellendi")
                vetoed = True
            if dir_lit == "SHORT" and btc_regime.shock == "PUMP":
                rejections.append("SHORT: BTC sert yükseliş şoku nedeniyle engellendi")
                vetoed = True

        if dir_lit == "LONG" and deriv.funding_rate > 0.0005:
            rejections.append(f"LONG: Fonlama oranı aşırı pozitif (%{deriv.funding_rate * 100:.3f})")
            vetoed = True
        if dir_lit == "SHORT" and deriv.funding_rate < -0.0005:
            rejections.append(f"SHORT: Fonlama oranı aşırı negatif (%{deriv.funding_rate * 100:.3f})")
            vetoed = True

        if vetoed:
            continue

        matched: list[tuple[SetupType, SignalTimeframe, int, list[str]]] = []
        ok_a, pts_a, reasons_a = _check_trend_pullback(dir_lit, row5, row15, row1h)
        if ok_a:
            matched.append(("TREND_PULLBACK", "5m", pts_a, reasons_a))
        if settings.enable_setup_b_reversal:
            ok_b, pts_b, reasons_b = _check_extreme_reversal(dir_lit, e15, row1h)
            if ok_b:
                matched.append(("EXTREME_REVERSAL", "15m", pts_b, reasons_b))
        ok_c, pts_c, reasons_c = _check_momentum_breakout(dir_lit, row5, row15, row1h, settings)
        if ok_c:
            matched.append(("MOMENTUM_BREAKOUT", "5m", pts_c, reasons_c))

        if not matched:
            rejections.append(f"{dir_lit}: Trend Geri Çekilmesi veya Momentum Kırılımı koşulları oluşmadı")
            continue

        # Enforce BTC 1h macro trend alignment on trend setups (TREND_PULLBACK & MOMENTUM_BREAKOUT)
        if settings.require_btc_1h_trend:
            btc_macro_ok = (
                (dir_lit == "LONG" and btc_regime.macro_1h_bias == "BULLISH")
                or (dir_lit == "SHORT" and btc_regime.macro_1h_bias == "BEARISH")
            )
            if not btc_macro_ok:
                non_trend = [m for m in matched if m[0] == "EXTREME_REVERSAL"]
                if not non_trend:
                    rejections.append(
                        f"{dir_lit}: BTC 1s makro trendi ({btc_regime.macro_1h_bias}) yönü desteklemiyor"
                    )
                    continue
                matched = non_trend

        # Veto counter-BTC trend setups on altcoins when BTC 15m bias is strongly opposite
        if not is_btc and (
            (dir_lit == "LONG" and btc_regime.bias == "BEARISH")
            or (dir_lit == "SHORT" and btc_regime.bias == "BULLISH")
        ):
            non_trend = [m for m in matched if m[0] == "EXTREME_REVERSAL"]
            if not non_trend:
                rejections.append(f"{dir_lit}: BTC 15d eğilimi ters yönde (Trend kurulumu engellendi)")
                continue
            matched = non_trend

        matched.sort(key=lambda x: x[2], reverse=True)
        setup_type, sig_tf, base_pts, setup_reasons = matched[0]
        sig_row = row15 if sig_tf == "15m" else row5
        sig_close = float(sig_row["close"])
        sig_atr = atr15 if sig_tf == "15m" else atr5
        vol_for_score = float(sig_row["vol_ratio"])

        if drop_live_bar:
            drift_err = _check_directional_drift(dir_lit, sig_close, live_price, sig_atr)
            if drift_err:
                rejections.append(drift_err)
                continue

        total_score, extra_reasons = _score_confluence(
            dir_lit, setup_type, base_pts, vol_for_score, deriv, btc_regime, is_btc
        )

        if total_score < settings.min_signal_score:
            rejections.append(
                f"{dir_lit} ({SETUP_NAMES_TR[setup_type]}): Skor yetersiz ({total_score}/{settings.min_signal_score})"
            )
            continue

        recent_5 = e5.iloc[-5:]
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
            signal_bar_low=float(sig_row["low"]),
            signal_bar_high=float(sig_row["high"]),
            recent_5_low=float(recent_5["low"].min()),
            recent_5_high=float(recent_5["high"].max()),
            rsi14_5m=float(row5["rsi14"]),
            adx14_15m=float(row15["adx14"]),
            vol_ratio_5m=float(row5["vol_ratio"]),
            deriv=deriv,
            btc_regime=btc_regime,
            reasons_tr=setup_reasons + extra_reasons,
        )
        if best_signal is None or candidate.score > best_signal.score:
            best_signal = candidate

    return ScanResult(symbol=symbol, signal=best_signal, rejection_reasons_tr=rejections if best_signal is None else [])
