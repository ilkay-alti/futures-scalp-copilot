from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.market_map import (
    LiveLiquidationTracker,
    compute_rsi_heatmap,
    estimate_liquidation_map,
)
from src.analysis.scorer import (
    BtcRegime,
    DerivativesSnapshot,
    evaluate_symbol_setup,
)
from src.config import Settings
from src.risk.planner import build_trade_plan


def _make_df(n: int = 230, base: float = 100.0, step: float = 0.05, freq: str = "1h", vol: float = 1000.0) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=n, freq=freq)
    closes = base + np.arange(n) * step + np.sin(np.arange(n) * 0.4) * 0.5
    closes = np.maximum(1.0, closes)
    opens = closes - 0.1
    highs = np.maximum(opens, closes) + 0.4
    lows = np.minimum(opens, closes) - 0.4
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": np.full(n, vol)},
        index=idx,
    )


def _neutral_btc(macro: str = "NEUTRAL") -> BtcRegime:
    return BtcRegime(
        bias="NEUTRAL",
        shock="NONE",
        last_close=90000.0,
        atr_5m=120.0,
        summary_tr="Yatay",
        macro_1h_bias=macro,  # type: ignore[arg-type]
    )


def test_rsi_heatmap_ranks_and_leader_pullbacks() -> None:
    e1h = {}
    e15 = {}
    # 5 symbols; A is 1h leader (rsi 70) with 15m dip (rsi 30)
    vals = [
        ("A/USDT:USDT", 70.0, 30.0),
        ("B/USDT:USDT", 65.0, 72.0),
        ("C/USDT:USDT", 50.0, 50.0),
        ("D/USDT:USDT", 35.0, 28.0),
        ("E/USDT:USDT", 25.0, 68.0),
    ]
    for sym, r1, r15 in vals:
        e1h[sym] = pd.DataFrame({"rsi14": [r1]})
        e15[sym] = pd.DataFrame({"rsi14": [r15]})

    hm = compute_rsi_heatmap(e1h, e15)
    assert hm.total_pairs == 5
    assert hm.hottest(1)[0].symbol == "A/USDT:USDT"
    assert hm.coldest(1)[0].symbol == "E/USDT:USDT"
    longs, shorts = hm.leader_pullbacks(min_1h_pct=60.0, max_15m_pct=55.0)
    assert [x.symbol for x in longs] == ["A/USDT:USDT"]
    assert [x.symbol for x in shorts] == ["E/USDT:USDT"]


def test_liquidation_map_bins_and_detects_trap_without_lookahead() -> None:
    df = _make_df(n=40, base=100.0, step=0.0, vol=1000.0)
    df["high"] = 101.0
    df["low"] = 99.0
    df["close"] = 100.0
    # Confirmed pivot low at bar 20 (100 - 0.9/50*98 -> ~96.236 for 50x, ~94.47 for 25x)
    df.iloc[20, df.columns.get_loc("low")] = 98.0
    df.iloc[20, df.columns.get_loc("volume")] = 3000.0
    lmap = estimate_liquidation_map(df, current_price=100.0, lookback=30)
    assert len(lmap.long_zones) > 0
    # Mutating final bar (-1) must NOT create a pivot at the unconfirmed bar
    df_mut = df.copy()
    df_mut.iloc[-1, df_mut.columns.get_loc("high")] = 150.0
    lmap_mut = estimate_liquidation_map(df_mut, current_price=100.0, lookback=30)
    assert all(z.price < 130.0 for z in lmap_mut.short_zones)
    # With entry=100 and sl_dist=4.0, trap band is [94.0, 98.8] -> hits ~96.24 cluster
    trap = lmap.nearest_trap("LONG", entry=100.0, sl_dist=4.0)
    assert trap is not None and 94.0 <= trap.price <= 98.8


def test_live_liquidation_tracker_side_mapping_and_pruning() -> None:
    tr = LiveLiquidationTracker(max_window_sec=3600)
    tr.connected = True
    tr.record_event("BTCUSDT", "SELL", 50_000.0, now_ts=1000.0)  # LONG liq
    tr.record_event("BTCUSDT", "BUY", 20_000.0, now_ts=2000.0)   # SHORT liq
    tr.record_event("ETHUSDT", "SELL", 10_000.0, now_ts=2500.0)
    st = tr.get_stats("BTCUSDT", now_ts=2600.0)
    assert st.long_1h_usd == 50_000.0 and st.long_15m_usd == 0.0
    assert st.short_1h_usd == 20_000.0 and st.short_15m_usd == 20_000.0
    top = tr.top_liquidated(window_sec=3600, n=2, now_ts=2600.0)
    assert top[0][0] == "BTCUSDT"
    # After expiry
    assert tr.get_stats("BTCUSDT", now_ts=6000.0).long_1h_usd == 0.0


def test_setups_d_e_f_bypass_session_and_build_1h_plan() -> None:
    # 5m ends at 22:00 UTC (outside 07-16 UTC session)
    idx5 = pd.date_range("2026-12-10 02:55:00+00:00", periods=230, freq="5min")
    df5 = _make_df(n=230, base=100.0, step=0.01, freq="5min")
    df5.index = idx5
    df15 = _make_df(n=230, base=100.0, step=0.01, freq="15min")

    # Setup D (LONG crowded squeeze): downtrend 1h so RSI <= 34, bullish reversal close
    df1h_d = _make_df(n=230, base=140.0, step=-0.25, freq="1h", vol=1000.0)
    sig_i = df1h_d.index[-2]
    df1h_d.loc[sig_i, "open"] = float(df1h_d.loc[sig_i, "close"]) - 1.2
    df1h_d.loc[sig_i, "volume"] = 2200.0
    live_d = float(df1h_d.loc[sig_i, "close"])
    settings = Settings(
        _env_file=None,
        account_equity_usdt=100.0,
        risk_per_trade_pct=2.0,
        enable_session_filter=True,
        session_start_utc=7,
        session_end_utc=16,
        min_signal_score=65,
    )
    res_d = evaluate_symbol_setup(
        "SOL/USDT:USDT",
        df5,
        df15,
        df1h_d,
        live_price=live_d,
        btc_regime=_neutral_btc("BEARISH"),
        deriv=DerivativesSnapshot(spread_pct=0.0002, oi_delta_3h_pct=3.5, taker_buy_sell_ratio_1h=1.18),
        settings=settings,
        drop_live_bar=True,
    )
    assert res_d.signal is not None
    assert res_d.signal.setup_type == "CROWDED_SQUEEZE"
    assert res_d.signal.signal_tf == "1h"
    plan_d, err_d = build_trade_plan(res_d.signal, settings, min_notional=5.0)
    assert plan_d is not None and err_d is None and plan_d.signal_tf == "1h"

    # Setup E (LONG-only liquidation flush)
    df1h_e = _make_df(n=230, base=100.0, step=0.0, freq="1h", vol=1000.0)
    df1h_e.loc[df1h_e.index[-2], "close"] = float(df1h_e.loc[df1h_e.index[-5], "close"]) * 0.96
    df1h_e.loc[df1h_e.index[-2], "low"] = float(df1h_e.loc[df1h_e.index[-2], "close"]) - 0.5
    df1h_e.loc[df1h_e.index[-2], "volume"] = 2500.0
    res_e = evaluate_symbol_setup(
        "SOL/USDT:USDT",
        df5,
        df15,
        df1h_e,
        live_price=float(df1h_e.loc[df1h_e.index[-2], "close"]),
        btc_regime=BtcRegime("BEARISH", "DUMP", 90000.0, 200.0, "Şok", "BEARISH"),
        deriv=DerivativesSnapshot(spread_pct=0.0002, oi_delta_3h_pct=-3.2),
        settings=settings,
        drop_live_bar=True,
    )
    assert res_e.signal is not None and res_e.signal.setup_type == "LONG_LIQ_FLUSH" and res_e.signal.direction == "LONG"

    # Setup E must NOT fire SHORT on an upward spike
    df1h_es = _make_df(n=230, base=100.0, step=0.0, freq="1h", vol=1000.0)
    df1h_es.loc[df1h_es.index[-2], "close"] = float(df1h_es.loc[df1h_es.index[-5], "close"]) * 1.05
    df1h_es.loc[df1h_es.index[-2], "volume"] = 2500.0
    res_es = evaluate_symbol_setup(
        "SOL/USDT:USDT",
        df5,
        df15,
        df1h_es,
        live_price=float(df1h_es.loc[df1h_es.index[-2], "close"]),
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(spread_pct=0.0002, oi_delta_3h_pct=-3.2),
        settings=settings,
        drop_live_bar=True,
    )
    assert res_es.signal is None

    # Setup F (OI expansion breakout LONG)
    df1h_f = _make_df(n=230, base=100.0, step=0.0, freq="1h", vol=1000.0)
    hi24 = float(df1h_f.iloc[-26:-2]["high"].max())
    df1h_f.loc[df1h_f.index[-2], "close"] = hi24 + 0.5
    df1h_f.loc[df1h_f.index[-2], "high"] = hi24 + 0.8
    df1h_f.loc[df1h_f.index[-2], "volume"] = 2500.0
    assert Settings(_env_file=None).enable_setup_f_oi_breakout is False
    res_f = evaluate_symbol_setup(
        "SOL/USDT:USDT",
        df5,
        df15,
        df1h_f,
        live_price=hi24 + 0.5,
        btc_regime=_neutral_btc(),
        deriv=DerivativesSnapshot(spread_pct=0.0002, oi_delta_1h_pct=2.2, taker_buy_sell_ratio_1h=1.25),
        settings=settings.model_copy(update={"enable_setup_f_oi_breakout": True}),
        drop_live_bar=True,
    )
    assert res_f.signal is not None and res_f.signal.setup_type == "OI_EXPANSION_BREAKOUT"


def test_rsi_heatmap_filter_and_liq_trap_penalty_on_setup_c() -> None:
    from tests.test_analysis_and_risk import _make_trend_df

    df1h = _make_trend_df(n=230, start=80.0, step=0.2, freq="1h", vol=5000.0)
    df15 = _make_trend_df(n=230, start=100.0, step=0.2, freq="15min", vol=3000.0)
    df5 = _make_trend_df(n=230, start=120.0, step=0.02, freq="5min", vol=1000.0, wave_amp=0.8)
    don_hi = float(df5.iloc[-22:-2]["high"].max())
    sig_i = df5.index[-2]
    df5.loc[sig_i, "open"] = don_hi - 0.1
    df5.loc[sig_i, "low"] = don_hi - 0.15
    df5.loc[sig_i, "close"] = don_hi + 0.12
    df5.loc[sig_i, "high"] = don_hi + 0.2
    df5.loc[sig_i, "volume"] = 2500.0
    live = don_hi + 0.12
    btc = BtcRegime("BULLISH", "NONE", 90000.0, 120.0, "Yükseliş", "BULLISH")
    st = Settings(_env_file=None, enable_setup_c_breakout=True, enable_session_filter=False, block_vwap_reset_hours=False, min_signal_score=55, min_net_rr_tp2=1.25)

    # Bad heatmap rank (1h weak 30%, 15m hot 80%) -> vetoed
    bad = evaluate_symbol_setup(
        "SOL/USDT:USDT", df5, df15, df1h, live, btc,
        DerivativesSnapshot(spread_pct=0.0002, rsi_1h_pct=30.0, rsi_15m_pct=80.0),
        st, drop_live_bar=True,
    )
    assert bad.signal is None
    assert any("RSI Isı Haritası uyumsuz" in r for r in bad.rejection_reasons_tr)

    # Good heatmap rank (1h 75%, 15m 40%) -> passes
    good = evaluate_symbol_setup(
        "SOL/USDT:USDT", df5, df15, df1h, live, btc,
        DerivativesSnapshot(spread_pct=0.0002, rsi_1h_pct=75.0, rsi_15m_pct=40.0),
        st, drop_live_bar=True,
    )
    assert good.signal is not None

    # Same with liq trap -> penalized when enable_liq_trap_penalty=True
    assert st.enable_liq_trap_penalty is False
    trapped = evaluate_symbol_setup(
        "SOL/USDT:USDT", df5, df15, df1h, live, btc,
        DerivativesSnapshot(spread_pct=0.0002, rsi_1h_pct=75.0, rsi_15m_pct=40.0, liq_trap_price=live - 0.5),
        st.model_copy(update={"min_signal_score": 40, "enable_liq_trap_penalty": True}),
        drop_live_bar=True,
    )
    assert trapped.signal is not None
    assert good.signal.score - trapped.signal.score == st.liq_trap_penalty_pts
