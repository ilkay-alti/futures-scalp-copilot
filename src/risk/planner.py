from __future__ import annotations

from dataclasses import dataclass, field

from src.analysis.scorer import Direction, SetupSignal, SetupType, SignalTimeframe
from src.config import Settings


@dataclass
class TradePlan:
    symbol: str
    direction: Direction
    setup_type: SetupType
    setup_name_tr: str
    signal_tf: SignalTimeframe
    score: int
    entry_price: float
    entry_zone_low: float
    entry_zone_high: float
    stop_loss: float
    sl_after_tp1: float
    sl_pct: float
    tp1: float
    tp2: float
    tp3: float
    net_rr_tp1: float
    net_rr_tp2: float
    net_rr_tp3: float
    round_trip_cost_pct: float
    recommended_leverage: int
    risk_usdt: float
    notional_usdt: float
    margin_usdt: float
    quantity_coin: float = 0.0
    min_notional: float = 5.0
    tp_weights: tuple[float, float, float] = (0.4, 0.4, 0.2)
    tp_split_label_tr: str = "%40 / %40 / %20"
    exit_mode: str = "PARTIAL"
    be_trigger_price: float = 0.0
    expiry_hours: int = 0
    reasons_tr: list[str] = field(default_factory=list)
    btc_summary_tr: str = ""
    funding_rate: float = 0.0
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
    signal_bar_ts: str = ""
    atr_1h: float = 0.0
    rs72_vs_btc: float | None = None


def build_trade_plan(
    signal: SetupSignal,
    settings: Settings,
    min_notional: float = 5.0,
) -> tuple[TradePlan | None, str | None]:
    """Calculates volatility-calibrated ATR SL, TP1-TP3, -0.35R trail after TP1, and safe leverage."""
    entry = signal.live_price if signal.live_price > 0 else signal.signal_close
    sig_atr = signal.atr_1h if signal.signal_tf == "1h" else (signal.atr_15m if signal.signal_tf == "15m" else signal.atr_5m)
    if entry <= 0 or sig_atr <= 0:
        return None, "Geçersiz giriş fiyatı veya ATR"

    round_trip_cost_pct = 2.0 * settings.taker_fee_pct + settings.slippage_pct
    exit_mode = "PARTIAL"
    expiry_hours = settings.signal_expiry_hours_1h if signal.signal_tf == "1h" else settings.signal_expiry_hours
    if signal.setup_type == "EXTREME_REVERSAL":
        sl_dist = 1.8 * signal.atr_15m
        tp1_m, tp2_m, tp3_m = 1.0, 1.5, 2.2
    elif signal.setup_type in ("ASIA_RANGE_BO", "BB_SQUEEZE_BO", "RSI_HOOK_PULLBACK"):
        sl_dist = 2.0 * signal.atr_1h
        tp_m = max(1.5, float(settings.tbe_tp_r))
        tp1_m = tp2_m = tp3_m = tp_m
        exit_mode = "TBE"
        expiry_hours = settings.signal_expiry_hours_tbe
    elif signal.setup_type == "CROWDED_SQUEEZE":
        sl_dist = 2.0 * signal.atr_1h
        tp_m = max(1.5, float(settings.tbe_tp_r))
        tp1_m = tp2_m = tp3_m = tp_m
        exit_mode = "TBE"
        expiry_hours = settings.signal_expiry_hours_1h
    elif signal.setup_type == "LONG_LIQ_FLUSH":
        sl_dist = 2.0 * signal.atr_1h
        tp1_m = tp2_m = tp3_m = 2.0
        exit_mode = "FIXED"
        expiry_hours = settings.signal_expiry_hours_1h
    elif signal.setup_type == "OI_EXPANSION_BREAKOUT":
        sl_dist = 2.0 * signal.atr_1h
        tp1_m, tp2_m, tp3_m = 1.2, 2.0, 3.0
    else:
        sl_dist = 2.0 * signal.atr_5m
        tp1_m, tp2_m, tp3_m = 1.2, 2.0, 3.0

    zone_pad = 0.15 * sig_atr
    entry_zone_low = max(1e-9, entry - zone_pad)
    entry_zone_high = entry + zone_pad
    be_r = max(0.5, float(settings.tbe_be_trigger_r))

    if signal.direction == "LONG":
        stop_loss = entry - sl_dist
        sl_after_tp1 = entry * (1.0 + round_trip_cost_pct) if exit_mode == "TBE" else entry - 0.35 * sl_dist
        be_trigger_price = (entry + be_r * sl_dist) if exit_mode == "TBE" else 0.0
        tp1 = entry + tp1_m * sl_dist
        tp2 = entry + tp2_m * sl_dist
        tp3 = entry + tp3_m * sl_dist
    else:
        stop_loss = entry + sl_dist
        sl_after_tp1 = entry * (1.0 - round_trip_cost_pct) if exit_mode == "TBE" else entry + 0.35 * sl_dist
        be_trigger_price = max(1e-9, entry - be_r * sl_dist) if exit_mode == "TBE" else 0.0
        tp1 = max(1e-9, entry - tp1_m * sl_dist)
        tp2 = max(1e-9, entry - tp2_m * sl_dist)
        tp3 = max(1e-9, entry - tp3_m * sl_dist)

    sl_pct = sl_dist / entry
    if sl_pct < settings.min_sl_pct:
        return (
            None,
            f"Stop mesafesi çok dar (%{sl_pct * 100:.2f} < %{settings.min_sl_pct * 100:.2f}); komisyon/fitil riski yüksek",
        )
    max_sl = settings.max_sl_pct_1h if signal.signal_tf == "1h" else settings.max_sl_pct
    if sl_pct > max_sl:
        return (
            None,
            f"Stop mesafesi çok geniş (%{sl_pct * 100:.2f} > %{max_sl * 100:.2f}); limit aşılıyor",
        )

    if round_trip_cost_pct / sl_pct > settings.max_fee_to_sl_ratio:
        return (
            None,
            f"Komisyon + kayma maliyeti stop mesafesinin %{settings.max_fee_to_sl_ratio * 100:.0f}'unu aşıyor",
        )

    denom = sl_pct + round_trip_cost_pct
    tp1_pct = abs(tp1 - entry) / entry
    tp2_pct = abs(tp2 - entry) / entry
    tp3_pct = abs(tp3 - entry) / entry

    net_rr_tp1 = (tp1_pct - round_trip_cost_pct) / denom
    net_rr_tp2 = (tp2_pct - round_trip_cost_pct) / denom
    net_rr_tp3 = (tp3_pct - round_trip_cost_pct) / denom

    if net_rr_tp2 < settings.min_net_rr_tp2:
        return None, f"Net R:R (TP2) yetersiz ({net_rr_tp2:.2f} < {settings.min_net_rr_tp2:.2f})"

    # Safe isolated leverage keeps liquidation > 2.2x stop distance away
    recommended_leverage = max(1, min(settings.max_leverage, int(1.0 / (sl_pct * 2.2))))

    equity = max(1.0, settings.account_equity_usdt)
    risk_usdt = equity * (settings.risk_per_trade_pct / 100.0)
    notional_usdt = risk_usdt / denom
    margin_usdt = notional_usdt / recommended_leverage

    reasons = list(signal.reasons_tr)
    max_margin = equity * 0.50
    if margin_usdt > max_margin:
        margin_usdt = max_margin
        notional_usdt = margin_usdt * recommended_leverage
        risk_usdt = notional_usdt * denom
        reasons.append("Teminat %50 sınırına göre pozisyon ölçeklendi")

    if notional_usdt < min_notional:
        return (
            None,
            f"Pozisyon tutarı (${notional_usdt:.1f}) borsa minimum emir sınırının (${min_notional:.1f}) altında",
        )

    if exit_mode == "TBE":
        tp_weights = (1.0, 0.0, 0.0)
        tp_split_label_tr = (
            f"%100 Tek Hedef ({tp1_m:.1f}R) | +{be_r:.1f}R→BE + "
            f"Canlı ATR Chandelier ({settings.chandelier_atr_mult_initial:.1f}→{settings.chandelier_atr_mult_tight:.1f}×ATR)"
        )
    elif exit_mode == "FIXED":
        tp_weights = (1.0, 0.0, 0.0)
        tp_split_label_tr = f"%100 Tek Hedef ({tp1_m:.1f}R) ({expiry_hours}s)"
    elif notional_usdt * 0.20 >= min_notional:
        tp_weights = (0.4, 0.4, 0.2)
        tp_split_label_tr = "%40 / %40 / %20"
    elif notional_usdt * 0.50 >= min_notional:
        tp_weights = (0.5, 0.5, 0.0)
        tp_split_label_tr = "%50 TP1 / %50 TP2 (Küçük kasa uyumlu)"
        reasons.append("TP3 parçası borsa min. emir sınırı altında kaldığı için %50/%50 TP1-TP2 planlandı")
    else:
        tp_weights = (0.0, 1.0, 0.0)
        tp_split_label_tr = "%100 TP2 Tek Hedef (Küçük kasa uyumlu)"
        reasons.append("Parçalı TP'ler min. emir sınırı altında kaldığı için %100 TP2 tek hedef planlandı")

    quantity_coin = notional_usdt / entry

    return (
        TradePlan(
            symbol=signal.symbol,
            direction=signal.direction,
            setup_type=signal.setup_type,
            setup_name_tr=signal.setup_name_tr,
            signal_tf=signal.signal_tf,
            score=signal.score,
            entry_price=entry,
            entry_zone_low=entry_zone_low,
            entry_zone_high=entry_zone_high,
            stop_loss=stop_loss,
            sl_after_tp1=sl_after_tp1,
            sl_pct=sl_pct,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            net_rr_tp1=net_rr_tp1,
            net_rr_tp2=net_rr_tp2,
            net_rr_tp3=net_rr_tp3,
            round_trip_cost_pct=round_trip_cost_pct,
            recommended_leverage=recommended_leverage,
            risk_usdt=risk_usdt,
            notional_usdt=notional_usdt,
            margin_usdt=margin_usdt,
            quantity_coin=quantity_coin,
            min_notional=min_notional,
            tp_weights=tp_weights,
            tp_split_label_tr=tp_split_label_tr,
            exit_mode=exit_mode,
            be_trigger_price=be_trigger_price,
            expiry_hours=expiry_hours,
            reasons_tr=reasons,
            btc_summary_tr=signal.btc_regime.summary_tr,
            funding_rate=signal.deriv.funding_rate,
            oi_delta_15m_pct=signal.deriv.oi_delta_15m_pct,
            oi_delta_1h_pct=signal.deriv.oi_delta_1h_pct,
            oi_delta_3h_pct=signal.deriv.oi_delta_3h_pct,
            taker_buy_sell_ratio_1h=signal.deriv.taker_buy_sell_ratio_1h,
            orderbook_imbalance=signal.deriv.orderbook_imbalance,
            rsi_1h_pct=signal.deriv.rsi_1h_pct,
            rsi_15m_pct=signal.deriv.rsi_15m_pct,
            liq_trap_price=signal.deriv.liq_trap_price,
            liq_magnet_price=signal.deriv.liq_magnet_price,
            liq_long_1h_usd=signal.deriv.liq_long_1h_usd,
            liq_short_1h_usd=signal.deriv.liq_short_1h_usd,
            signal_bar_ts=signal.signal_bar_ts,
            atr_1h=signal.atr_1h,
        ),
        None,
    )
