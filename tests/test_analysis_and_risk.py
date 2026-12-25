from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.indicators import enrich_indicators
from src.analysis.scorer import (
    BtcRegime,
    DerivativesSnapshot,
    SetupSignal,
    evaluate_symbol_setup,
)
from src.bot.chart import render_signal_chart
from src.config import Settings
from src.risk.planner import build_trade_plan


def _make_trend_df(
    n: int = 240,
    start: float = 100.0,
    step: float = 0.25,
    freq: str = "5min",
    vol: float = 1000.0,
    wave_amp: float = 0.0,
) -> pd.DataFrame:
    idx = pd.date_range("2026-12-10 00:00:00+00:00", periods=n, freq=freq)
    wave = wave_amp * np.sin(np.arange(n) * 0.45) if wave_amp > 0 else 0.0
    closes = start + np.arange(n) * step + wave
    opens = closes - step * 0.6
    highs = np.maximum(opens, closes) + abs(step) * 0.8 + 0.15
    lows = np.minimum(opens, closes) - abs(step) * 0.8 - 0.15
    vols = np.full(n, vol, dtype=float)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


def _neutral_btc() -> BtcRegime:
    return BtcRegime(
        bias="BULLISH",
        shock="NONE",
        last_close=90000.0,
        atr_5m=200.0,
        summary_tr="15d: Yükseliş | 1s Makro: Yükseliş | Şok Yok",
        macro_1h_bias="BULLISH",
    )


def test_closed_candle_non_repainting() -> None:
    df = _make_trend_df(n=230, step=0.2)
    base_enriched = enrich_indicators(df, drop_live_bar=True)
    df_mutated = df.copy()
    df_mutated.iloc[-1, df_mutated.columns.get_loc("close")] = 9999.0
    df_mutated.iloc[-1, df_mutated.columns.get_loc("high")] = 9999.0
    mutated_enriched = enrich_indicators(df_mutated, drop_live_bar=True)

    assert len(base_enriched) == 229
    assert float(base_enriched["ema200"].iloc[-1]) == float(mutated_enriched["ema200"].iloc[-1])
    assert float(base_enriched["rsi14"].iloc[-1]) == float(mutated_enriched["rsi14"].iloc[-1])


def test_setup_a_trend_pullback_long_and_risk_plan() -> None:
    settings = Settings(
        _env_file=None,
        min_signal_score=55,
        min_net_rr_tp2=1.25,
        enable_setup_a_pullback=True,
        enable_setup_c_breakout=True,
        enable_setup_asia_bo=False,
        enable_setup_sqz_bo=False,
        enable_setup_rsi_hook=False,
        enable_session_filter=False,
        block_vwap_reset_hours=False,
    )
    df1h = _make_trend_df(n=230, start=80.0, step=0.35, freq="1h", vol=5000.0)
    df15m = _make_trend_df(n=230, start=100.0, step=0.25, freq="15min", vol=3000.0)
    df5m = _make_trend_df(n=230, start=120.0, step=0.12, freq="5min", vol=1000.0, wave_amp=1.2)

    for offset, drop in [(-5, 0.25), (-4, 0.5), (-3, 0.7)]:
        idx_p = df5m.index[offset]
        df5m.loc[idx_p, "close"] = float(df5m.loc[idx_p, "close"]) - drop
        df5m.loc[idx_p, "open"] = float(df5m.loc[idx_p, "close"]) + 0.2
        df5m.loc[idx_p, "low"] = float(df5m.loc[idx_p, "close"]) - 0.3

    pre = enrich_indicators(df5m.iloc[:-1], drop_live_bar=False)
    vwap_val = float(pre["vwap"].iloc[-1])
    ema20_val = float(pre["ema20"].iloc[-1])
    close_target = max(vwap_val, ema20_val) + 0.35

    idx_sig = df5m.index[-2]
    df5m.loc[idx_sig, "open"] = close_target - 0.35
    df5m.loc[idx_sig, "low"] = ema20_val - 0.10
    df5m.loc[idx_sig, "close"] = close_target
    df5m.loc[idx_sig, "high"] = close_target + 0.2
    df5m.loc[idx_sig, "volume"] = 2200.0

    deriv = DerivativesSnapshot(
        funding_rate=0.0001,
        spread_pct=0.0002,
        oi_delta_15m_pct=1.2,
        orderbook_imbalance=0.25,
    )
    scan = evaluate_symbol_setup(
        symbol="ETH/USDT:USDT",
        df_5m=df5m,
        df_15m=df15m,
        df_1h=df1h,
        live_price=close_target,
        btc_regime=_neutral_btc(),
        deriv=deriv,
        settings=settings,
        drop_live_bar=True,
    )
    assert scan.signal is not None
    assert scan.signal.direction == "LONG"
    assert scan.signal.setup_type == "TREND_PULLBACK"
    assert scan.signal.signal_tf == "5m"

    plan, err = build_trade_plan(scan.signal, settings)
    assert err is None
    assert plan is not None
    assert plan.stop_loss < plan.sl_after_tp1 < plan.entry_price < plan.tp1 < plan.tp2 < plan.tp3
    assert plan.net_rr_tp2 >= settings.min_net_rr_tp2
    assert plan.recommended_leverage <= max(1, int(1.0 / (plan.sl_pct * 2.2)))
    assert plan.quantity_coin > 0

    from src.bot.telegram_app import (
        _binance_futures_url,
        _format_tv_pinescript,
        _mexc_futures_url,
        _okx_futures_url,
        _tradingview_url,
        format_signal_card_tr,
    )
    assert _binance_futures_url("BTC/USDT:USDT") == "https://app.binance.com/en/futures/BTCUSDT"
    assert _okx_futures_url("BTC/USDT:USDT") == "https://www.okx.com/trade-swap/btc-usdt-swap"
    assert _okx_futures_url("1000PEPE/USDT:USDT") == "https://www.okx.com/trade-swap/pepe-usdt-swap"
    assert _mexc_futures_url("BTC/USDT:USDT") == "https://www.mexc.com/futures/BTC_USDT"
    assert _mexc_futures_url("1000SHIB/USDT:USDT") == "https://www.mexc.com/futures/SHIB_USDT"
    assert _tradingview_url("BTC/USDT:USDT", "1h") == "https://www.tradingview.com/chart/?symbol=BINANCE:BTCUSDT.P&interval=60"
    pine = _format_tv_pinescript(plan, lambda _s, v: f"{v:.2f}")
    assert "//@version=5" in pine and "hline(" in pine and "fill(e, sl" in pine
    card_html = format_signal_card_tr(plan, lambda _s, v: f"{v:.2f}")
    assert "Hızlı Emir Bileti" in card_html

    png_buf = render_signal_chart(df5m, plan)
    assert png_buf.getvalue().startswith(b"\x89PNG")


def test_setup_b_extreme_reversal_15m() -> None:
    settings = Settings(
        _env_file=None,
        min_signal_score=55,
        min_net_rr_tp2=1.25,
        enable_setup_b_reversal=True,
        enable_session_filter=False,
        block_vwap_reset_hours=False,
    )
    # Ranging 1h (ADX <= 32)
    df1h = _make_trend_df(n=230, start=100.0, step=0.0, freq="1h", vol=5000.0, wave_amp=2.0)
    df15m = _make_trend_df(n=230, start=100.0, step=0.0, freq="15min", vol=2000.0, wave_amp=0.8)
    df5m = _make_trend_df(n=230, start=100.0, step=0.0, freq="5min", vol=1000.0, wave_amp=0.3)

    # Sharp flush on 15m bar -3 (prev closed bar) then bullish reversal close on bar -2 (latest closed bar)
    for k, drop in [(-6, 1.5), (-5, 3.0), (-4, 5.0), (-3, 8.5)]:
        idx_k = df15m.index[k]
        c = 100.0 - drop
        df15m.loc[idx_k, "open"] = c + 0.8
        df15m.loc[idx_k, "close"] = c
        df15m.loc[idx_k, "high"] = c + 1.0
        df15m.loc[idx_k, "low"] = c - 0.5
        df15m.loc[idx_k, "volume"] = 4000.0

    sig_idx = df15m.index[-2]
    df15m.loc[sig_idx, "open"] = 91.5
    df15m.loc[sig_idx, "low"] = 91.0
    df15m.loc[sig_idx, "close"] = 93.2
    df15m.loc[sig_idx, "high"] = 93.5
    df15m.loc[sig_idx, "volume"] = 5000.0

    scan = evaluate_symbol_setup(
        symbol="SOL/USDT:USDT",
        df_5m=df5m,
        df_15m=df15m,
        df_1h=df1h,
        live_price=93.2,
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=settings,
        drop_live_bar=True,
    )
    assert scan.signal is not None
    assert scan.signal.direction == "LONG"
    assert scan.signal.setup_type == "EXTREME_REVERSAL"
    assert scan.signal.signal_tf == "15m"

    plan, err = build_trade_plan(scan.signal, settings)
    assert err is None and plan is not None
    assert plan.signal_tf == "15m"


def test_setup_c_momentum_breakout_5m() -> None:
    settings = Settings(
        _env_file=None,
        min_signal_score=55,
        min_net_rr_tp2=1.25,
        enable_setup_a_pullback=True,
        enable_setup_c_breakout=True,
        enable_setup_asia_bo=False,
        enable_setup_sqz_bo=False,
        enable_setup_rsi_hook=False,
        enable_session_filter=False,
        block_vwap_reset_hours=False,
    )
    df1h = _make_trend_df(n=230, start=80.0, step=0.2, freq="1h", vol=5000.0)
    df15m = _make_trend_df(n=230, start=100.0, step=0.2, freq="15min", vol=3000.0)
    df5m = _make_trend_df(n=230, start=120.0, step=0.02, freq="5min", vol=1000.0, wave_amp=0.8)

    # Latest closed bar breaks cleanly above 20-bar high with volume surge & RSI in [55, 75]
    pre = df5m.iloc[-22:-2]
    don_hi = float(pre["high"].max())
    sig_idx = df5m.index[-2]
    df5m.loc[sig_idx, "open"] = don_hi - 0.1
    df5m.loc[sig_idx, "low"] = don_hi - 0.15
    df5m.loc[sig_idx, "close"] = don_hi + 0.12
    df5m.loc[sig_idx, "high"] = don_hi + 0.2
    df5m.loc[sig_idx, "volume"] = 2500.0

    scan = evaluate_symbol_setup(
        symbol="BNB/USDT:USDT",
        df_5m=df5m,
        df_15m=df15m,
        df_1h=df1h,
        live_price=don_hi + 0.12,
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=settings,
        drop_live_bar=True,
    )
    assert scan.signal is not None
    assert scan.signal.direction == "LONG"
    assert scan.signal.setup_type == "MOMENTUM_BREAKOUT"


def test_btc_shock_and_funding_veto() -> None:
    settings = Settings(_env_file=None, enable_session_filter=False, block_vwap_reset_hours=False)
    df1h = _make_trend_df(n=230, start=80.0, step=0.3, freq="1h")
    df15m = _make_trend_df(n=230, start=100.0, step=0.2, freq="15min")
    df5m = _make_trend_df(n=230, start=120.0, step=0.15, freq="5min")

    dump_btc = BtcRegime(
        bias="BEARISH",
        shock="DUMP",
        last_close=85000.0,
        atr_5m=250.0,
        summary_tr="Düşüş Eğilimli | Sert Düşüş Şoku",
    )
    res_btc_veto = evaluate_symbol_setup(
        symbol="SOL/USDT:USDT",
        df_5m=df5m,
        df_15m=df15m,
        df_1h=df1h,
        live_price=float(df5m["close"].iloc[-2]),
        btc_regime=dump_btc,
        deriv=DerivativesSnapshot(funding_rate=0.0006, spread_pct=0.0002),
        settings=settings,
        drop_live_bar=True,
    )
    assert res_btc_veto.signal is None
    assert any("BTC sert düşüş" in r for r in res_btc_veto.rejection_reasons_tr)
    assert any("Fonlama oranı" in r for r in res_btc_veto.rejection_reasons_tr)


def test_risk_planner_rejects_micro_stop_fee_erosion() -> None:
    settings = Settings(_env_file=None, min_sl_pct=0.0040, max_sl_pct=0.035)
    sig = SetupSignal(
        symbol="BTC/USDT:USDT",
        direction="LONG",
        setup_type="TREND_PULLBACK",
        setup_name_tr="Güçlü Trend Geri Çekilmesi (5d)",
        signal_tf="5m",
        score=75,
        signal_close=100000.0,
        live_price=100000.0,
        atr_5m=50.0,
        atr_15m=100.0,
        signal_bar_low=99950.0,
        signal_bar_high=100050.0,
        recent_5_low=99950.0,
        recent_5_high=100050.0,
        rsi14_5m=52.0,
        adx14_15m=24.0,
        vol_ratio_5m=1.5,
        deriv=DerivativesSnapshot(),
        btc_regime=_neutral_btc(),
    )
    plan, err = build_trade_plan(sig, settings)
    assert plan is None
    assert err is not None and "çok dar" in err


def test_small_account_min_notional_and_adaptive_tp_split() -> None:
    sig = SetupSignal(
        symbol="ETH/USDT:USDT",
        direction="LONG",
        setup_type="TREND_PULLBACK",
        setup_name_tr="Güçlü Trend Geri Çekilmesi (5d)",
        signal_tf="5m",
        score=80,
        signal_close=2000.0,
        live_price=2000.0,
        atr_5m=8.0,  # sl_dist = 16.0 -> sl_pct = 0.8%
        atr_15m=16.0,
        signal_bar_low=1992.0,
        signal_bar_high=2004.0,
        recent_5_low=1990.0,
        recent_5_high=2005.0,
        rsi14_5m=52.0,
        adx14_15m=24.0,
        vol_ratio_5m=1.5,
        deriv=DerivativesSnapshot(),
        btc_regime=_neutral_btc(),
    )
    # $100 equity, 1% risk = $1 -> notional ~ $107 -> min_notional=50 -> 2-way 50/50 split!
    s_100_1pct = Settings(_env_file=None, account_equity_usdt=100.0, risk_per_trade_pct=1.0)
    plan_2way, err2 = build_trade_plan(sig, s_100_1pct, min_notional=50.0)
    assert err2 is None and plan_2way is not None
    assert plan_2way.tp_weights == (0.5, 0.5, 0.0)

    # $100 equity, 1% risk with wide stop (sl_dist=20 -> notional ~$88) on min_notional=50 -> 1-way 100% TP2!
    sig_wide = SetupSignal(**{**sig.__dict__, "atr_5m": 12.0})
    plan_1way, err1 = build_trade_plan(sig_wide, s_100_1pct, min_notional=50.0)
    assert err1 is None and plan_1way is not None
    assert plan_1way.tp_weights == (0.0, 1.0, 0.0)

    # Too small notional (< min_notional=120) must be rejected cleanly
    plan_rej, err_rej = build_trade_plan(sig_wide, s_100_1pct, min_notional=120.0)
    assert plan_rej is None
    assert err_rej is not None and "minimum emir sınırının" in err_rej


def test_counter_btc_trend_veto_on_altcoins() -> None:
    settings = Settings(
        _env_file=None,
        min_signal_score=55,
        min_net_rr_tp2=1.25,
        enable_setup_a_pullback=True,
        enable_setup_asia_bo=False,
        enable_setup_sqz_bo=False,
        enable_setup_rsi_hook=False,
        require_btc_1h_trend=False,
        enable_session_filter=False,
        block_vwap_reset_hours=False,
    )
    df1h = _make_trend_df(n=230, start=80.0, step=0.35, freq="1h", vol=5000.0)
    df15m = _make_trend_df(n=230, start=100.0, step=0.25, freq="15min", vol=3000.0)
    df5m = _make_trend_df(n=230, start=120.0, step=0.12, freq="5min", vol=1000.0, wave_amp=1.2)
    for offset, drop in [(-5, 0.25), (-4, 0.5), (-3, 0.7)]:
        idx_p = df5m.index[offset]
        df5m.loc[idx_p, "close"] = float(df5m.loc[idx_p, "close"]) - drop
        df5m.loc[idx_p, "open"] = float(df5m.loc[idx_p, "close"]) + 0.2
        df5m.loc[idx_p, "low"] = float(df5m.loc[idx_p, "close"]) - 0.3
    pre = enrich_indicators(df5m.iloc[:-1], drop_live_bar=False)
    vwap_val = float(pre["vwap"].iloc[-1])
    ema20_val = float(pre["ema20"].iloc[-1])
    close_target = max(vwap_val, ema20_val) + 0.35
    idx_sig = df5m.index[-2]
    df5m.loc[idx_sig, "open"] = close_target - 0.35
    df5m.loc[idx_sig, "low"] = ema20_val - 0.10
    df5m.loc[idx_sig, "close"] = close_target
    df5m.loc[idx_sig, "high"] = close_target + 0.2
    df5m.loc[idx_sig, "volume"] = 2200.0

    bearish_btc = BtcRegime(
        bias="BEARISH",
        shock="NONE",
        last_close=43000.0,
        atr_5m=150.0,
        summary_tr="15d: Düşüş | Şok Yok",
    )
    res = evaluate_symbol_setup(
        symbol="ETH/USDT:USDT",
        df_5m=df5m,
        df_15m=df15m,
        df_1h=df1h,
        live_price=close_target,
        btc_regime=bearish_btc,
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=settings,
        drop_live_bar=True,
    )
    assert res.signal is None
    assert any("BTC 15d eğilimi ters yönde" in r for r in res.rejection_reasons_tr)

    # Also verify BTC 1h macro veto when require_btc_1h_trend=True
    s_macro = Settings(
        _env_file=None,
        min_signal_score=55,
        min_net_rr_tp2=1.25,
        enable_setup_a_pullback=True,
        enable_setup_asia_bo=False,
        enable_setup_sqz_bo=False,
        enable_setup_rsi_hook=False,
        require_btc_1h_trend=True,
        enable_session_filter=False,
        block_vwap_reset_hours=False,
    )
    neutral_15m_bear_1h = BtcRegime(
        bias="BULLISH",
        shock="NONE",
        last_close=43000.0,
        atr_5m=150.0,
        summary_tr="15d: Yükseliş | 1s Makro: Düşüş",
        macro_1h_bias="BEARISH",
    )
    res_macro = evaluate_symbol_setup(
        symbol="ETH/USDT:USDT",
        df_5m=df5m,
        df_15m=df15m,
        df_1h=df1h,
        live_price=close_target,
        btc_regime=neutral_15m_bear_1h,
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=s_macro,
        drop_live_bar=True,
    )
    assert res_macro.signal is None
    assert any("BTC 1s makro trendi" in r for r in res_macro.rejection_reasons_tr)


def test_session_vwap_reset_and_1h_setup_c_and_setup_b_toggle() -> None:
    # 1. VWAP reset hour (00:00-01:59 UTC) rejection
    idx_vwap = pd.date_range("2026-12-09 05:00:00+00:00", periods=230, freq="5min")
    df5_vwap = _make_trend_df(n=230, start=100.0, step=0.05, freq="5min")
    df5_vwap.index = idx_vwap
    df1h = _make_trend_df(n=230, start=80.0, step=0.2, freq="1h")
    df15m = _make_trend_df(n=230, start=100.0, step=0.2, freq="15min")

    res_vwap = evaluate_symbol_setup(
        symbol="ETH/USDT:USDT",
        df_5m=df5_vwap,
        df_15m=df15m,
        df_1h=df1h,
        live_price=float(df5_vwap["close"].iloc[-2]),
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=Settings(
            _env_file=None,
            enable_setup_a_pullback=True,
            enable_setup_asia_bo=False,
            enable_setup_sqz_bo=False,
            enable_setup_rsi_hook=False,
            block_vwap_reset_hours=True,
            enable_session_filter=False,
        ),
        drop_live_bar=True,
    )
    assert res_vwap.signal is None
    assert any("VWAP günlük sıfırlama" in r for r in res_vwap.rejection_reasons_tr)

    # 2. Outside active session (e.g. 21:00 UTC) rejection
    idx_late = pd.date_range("2026-12-09 02:00:00+00:00", periods=230, freq="5min")
    df5_late = _make_trend_df(n=230, start=100.0, step=0.05, freq="5min")
    df5_late.index = idx_late
    res_late = evaluate_symbol_setup(
        symbol="ETH/USDT:USDT",
        df_5m=df5_late,
        df_15m=df15m,
        df_1h=df1h,
        live_price=float(df5_late["close"].iloc[-2]),
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=Settings(
            _env_file=None,
            enable_setup_a_pullback=True,
            enable_setup_asia_bo=False,
            enable_setup_sqz_bo=False,
            enable_setup_rsi_hook=False,
            block_vwap_reset_hours=True,
            enable_session_filter=True,
            session_start_utc=7,
            session_end_utc=16,
        ),
        drop_live_bar=True,
    )
    assert res_late.signal is None
    assert any("seansı dışı" in r for r in res_late.rejection_reasons_tr)

    # 3. Setup C must reject LONG when 1h trend is bearish
    df1h_bear = _make_trend_df(n=230, start=200.0, step=-0.25, freq="1h", vol=5000.0)
    df5_c = _make_trend_df(n=230, start=120.0, step=0.02, freq="5min", vol=1000.0, wave_amp=0.8)
    don_hi = float(df5_c.iloc[-22:-2]["high"].max())
    sig_idx = df5_c.index[-2]
    df5_c.loc[sig_idx, "open"] = don_hi - 0.1
    df5_c.loc[sig_idx, "low"] = don_hi - 0.15
    df5_c.loc[sig_idx, "close"] = don_hi + 0.12
    df5_c.loc[sig_idx, "high"] = don_hi + 0.2
    df5_c.loc[sig_idx, "volume"] = 2500.0
    res_c = evaluate_symbol_setup(
        symbol="BNB/USDT:USDT",
        df_5m=df5_c,
        df_15m=df15m,
        df_1h=df1h_bear,
        live_price=don_hi + 0.12,
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(funding_rate=0.0, spread_pct=0.0002),
        settings=Settings(_env_file=None, min_signal_score=55, enable_setup_c_breakout=True, enable_session_filter=False, block_vwap_reset_hours=False),
        drop_live_bar=True,
    )
    assert res_c.signal is None

    # 4. Setup B and Setup C disabled by default
    assert Settings(_env_file=None).enable_setup_b_reversal is False
    assert Settings(_env_file=None).enable_setup_c_breakout is False
