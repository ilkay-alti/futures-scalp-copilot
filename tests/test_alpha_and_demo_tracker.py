from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd

from src.analysis.indicators import enrich_indicators, trend_bias_4h_closed
from src.analysis.scorer import (
    BtcRegime,
    DerivativesSnapshot,
    SetupSignal,
    evaluate_symbol_setup,
)
from src.config import Settings
from src.exchange.demo_executor import BinanceDemoExecutor, DemoAccountSnapshot, DemoPosition
from src.risk.planner import build_trade_plan
from src.storage.journal import SignalJournal


def _make_1h_trend(n: int = 320, end_utc: str = "2026-12-10 08:00:00+00:00", slope: float = 0.25, base: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(end=end_utc, periods=n, freq="1h", tz="UTC")
    closes = base + np.arange(n, dtype=float) * slope + np.sin(np.arange(n) * 0.4) * 0.8
    opens = closes - slope * 0.5
    highs = np.maximum(opens, closes) + 1.0
    lows = np.minimum(opens, closes) - 1.0
    vols = np.full(n, 1000.0)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def _btc_regime(macro_4h: str = "BULLISH") -> BtcRegime:
    return BtcRegime(
        bias="NEUTRAL",
        shock="NONE",
        last_close=50000.0,
        atr_5m=100.0,
        summary_tr="test",
        macro_1h_bias=macro_4h,  # type: ignore[arg-type]
        macro_4h_bias=macro_4h,  # type: ignore[arg-type]
    )


def test_trend_bias_4h_closed_ignores_partial_4h_bar() -> None:
    # End at 09:00 UTC -> current 08:00-12:00 4h bar is incomplete (only 08:00 & 09:00 = 2 bars)
    df = _make_1h_trend(n=320, end_utc="2026-12-10 09:00:00+00:00", slope=0.3)
    assert trend_bias_4h_closed(df) == "BULLISH"
    # Even a huge crash inside the incomplete 08:00-12:00 4h bucket must NOT flip closed 4h bias
    df_crash = df.copy()
    df_crash.iloc[-2:, df_crash.columns.get_loc("close")] = 1.0
    assert trend_bias_4h_closed(df_crash) == "BULLISH"


def test_asia_range_bo_triggers_and_rejects_outside_window() -> None:
    # Last closed bar is 08:00 UTC (index -1), drop_live_bar=False
    df = _make_1h_trend(n=320, end_utc="2026-12-10 08:00:00+00:00", slope=0.25)
    # Flatten 00..06 UTC Asian range to [175, 180] and keep 07:00 inside
    day = df.index.floor("D") == pd.Timestamp("2026-12-10 00:00:00+00:00")
    asia_mask = day & (df.index.hour < 7)
    df.loc[asia_mask, "open"] = 177.0
    df.loc[asia_mask, "close"] = 178.0
    df.loc[asia_mask, "high"] = 180.0
    df.loc[asia_mask, "low"] = 175.0
    df.iloc[-2, df.columns.get_loc("close")] = 179.0
    df.iloc[-1, df.columns.get_loc("open")] = 179.2
    df.iloc[-1, df.columns.get_loc("close")] = 183.0
    df.iloc[-1, df.columns.get_loc("high")] = 183.5
    df.iloc[-1, df.columns.get_loc("volume")] = 2000.0

    s = Settings(
        _env_file=None,
        enable_setup_asia_bo=True,
        enable_setup_sqz_bo=False,
        enable_setup_rsi_hook=False,
        enable_setup_d_crowded_squeeze=False,
        enable_setup_e_long_liq_flush=False,
    )
    res = evaluate_symbol_setup(
        "SOL/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df, 183.0, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s, drop_live_bar=False,
    )
    assert res.signal is not None
    assert res.signal.setup_type == "ASIA_RANGE_BO"
    assert res.signal.direction == "LONG"
    assert res.signal.signal_tf == "1h"

    plan, err = build_trade_plan(res.signal, s.model_copy(update={"account_equity_usdt": 100.0, "risk_per_trade_pct": 1.0}))
    assert err is None and plan is not None
    assert plan.exit_mode == "TBE"
    assert plan.tp_weights == (1.0, 0.0, 0.0)
    assert plan.expiry_hours == 48
    assert plan.be_trigger_price > plan.entry_price

    # Low volume must reject
    df_lv = df.copy()
    df_lv.iloc[-1, df_lv.columns.get_loc("volume")] = 500.0
    res_lv = evaluate_symbol_setup(
        "SOL/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df_lv, 183.0, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s, drop_live_bar=False,
    )
    assert res_lv.signal is None


def test_bb_squeeze_bo_and_rsi_hook_and_btc_4h_alignment() -> None:
    # Build BB squeeze: uptrend for 4h EMA20>EMA50, then tight flat 25h range, then sharp breakout
    df = _make_1h_trend(n=320, end_utc="2026-12-10 20:00:00+00:00", slope=0.35, base=100.0)
    flat_px = float(df["close"].iloc[-26])
    for k in range(-25, -1):
        df.iloc[k, df.columns.get_loc("open")] = flat_px
        df.iloc[k, df.columns.get_loc("close")] = flat_px + (0.05 if k % 2 == 0 else -0.05)
        df.iloc[k, df.columns.get_loc("high")] = flat_px + 0.15
        df.iloc[k, df.columns.get_loc("low")] = flat_px - 0.15
    df.iloc[-1, df.columns.get_loc("open")] = flat_px
    df.iloc[-1, df.columns.get_loc("close")] = flat_px + 3.0
    df.iloc[-1, df.columns.get_loc("high")] = flat_px + 3.2
    df.iloc[-1, df.columns.get_loc("volume")] = 3000.0

    s_sqz = Settings(
        _env_file=None,
        enable_setup_asia_bo=False, enable_setup_sqz_bo=True, enable_setup_rsi_hook=False,
        enable_setup_d_crowded_squeeze=False, enable_setup_e_long_liq_flush=False,
    )
    res_sqz = evaluate_symbol_setup(
        "AVAX/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df, flat_px + 3.0, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_sqz, drop_live_bar=False,
    )
    assert res_sqz.signal is not None and res_sqz.signal.setup_type == "BB_SQUEEZE_BO"

    # BTC 4h BEARISH must block BB_SQUEEZE_BO LONG
    res_sqz_bear = evaluate_symbol_setup(
        "AVAX/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df, flat_px + 3.0, _btc_regime("BEARISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_sqz, drop_live_bar=False,
    )
    assert res_sqz_bear.signal is None

    # BTC 5m DUMP shock must block BB_SQUEEZE_BO LONG
    btc_dump = BtcRegime(bias="BEARISH", shock="DUMP", last_close=50000.0, atr_5m=100.0, summary_tr="dump", macro_4h_bias="BULLISH")
    res_sqz_dump = evaluate_symbol_setup(
        "AVAX/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df, flat_px + 3.0, btc_dump,
        DerivativesSnapshot(spread_pct=0.0001), s_sqz, drop_live_bar=False,
    )
    assert res_sqz_dump.signal is None

    # RSI hook: precomputed e1h with RSI crossing 38 -> 43 green bar inside BULLISH 4h
    e1h = enrich_indicators(_make_1h_trend(n=320, end_utc="2026-12-10 20:00:00+00:00", slope=0.3), drop_live_bar=False)
    e1h.iloc[-2, e1h.columns.get_loc("rsi14")] = 37.5
    e1h.iloc[-1, e1h.columns.get_loc("rsi14")] = 42.5
    c_last = float(e1h["close"].iloc[-1])
    e1h.iloc[-1, e1h.columns.get_loc("open")] = c_last - 1.0

    s_hk = Settings(
        _env_file=None,
        enable_setup_asia_bo=False, enable_setup_sqz_bo=False, enable_setup_rsi_hook=True,
        enable_setup_d_crowded_squeeze=False, enable_setup_e_long_liq_flush=False,
    )
    res_ok = evaluate_symbol_setup(
        "LINK/USDT:USDT", pd.DataFrame(), pd.DataFrame(), e1h, c_last, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_hk, drop_live_bar=False, precomputed=True,
    )
    assert res_ok.signal is not None and res_ok.signal.setup_type == "RSI_HOOK_PULLBACK"

    res_no = evaluate_symbol_setup(
        "LINK/USDT:USDT", pd.DataFrame(), pd.DataFrame(), e1h, c_last, _btc_regime("BEARISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_hk, drop_live_bar=False, precomputed=True,
    )
    assert res_no.signal is None


def test_planner_setup_e_fixed_2r_and_d_tbe_3r() -> None:
    s = Settings(_env_file=None, account_equity_usdt=100.0, risk_per_trade_pct=1.0)
    for st, exp_mode, exp_tp_m in (("LONG_LIQ_FLUSH", "FIXED", 2.0), ("CROWDED_SQUEEZE", "TBE", 5.0)):
        sig = SetupSignal(
            symbol="SOL/USDT:USDT", direction="LONG", setup_type=st, setup_name_tr="t", signal_tf="1h",  # type: ignore[arg-type]
            score=82, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
            signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
            rsi14_5m=35.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
        )
        plan, err = build_trade_plan(sig, s)
        assert err is None and plan is not None
        assert plan.exit_mode == exp_mode
        assert plan.tp_weights == (1.0, 0.0, 0.0)
        assert abs(plan.tp1 - (100.0 + exp_tp_m * 2.0)) < 1e-6
        assert plan.expiry_hours == 36


def test_journal_skips_demo_and_handles_tbe_and_fixed(tmp_path: Path) -> None:
    j = SignalJournal(db_path=str(tmp_path / "j.db"))
    s = Settings(_env_file=None, account_equity_usdt=100.0, risk_per_trade_pct=1.0)
    sig = SetupSignal(
        symbol="ETH/USDT:USDT", direction="LONG", setup_type="ASIA_RANGE_BO", setup_name_tr="t", signal_tf="1h",
        score=82, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)

    # Demo row must be untouched by evaluate_open_signals even when mainnet hits SL
    demo_id = j.add_signal(plan, created_at=created)
    j.update_signal_meta(demo_id, {"demo": True})

    # Paper TBE row hits +1R (102.0) and closes above BE, then drops to BE -> closes 0.0R
    paper_id = j.add_signal(plan, created_at=created)
    idx = pd.date_range(created, periods=4, freq="5min", tz="UTC")
    bars_be = pd.DataFrame(
        {
            "open": [100.0, 101.5, 100.5, 100.0],
            "high": [102.5, 101.8, 100.6, 100.0],
            "low": [99.8, 101.0, 99.5, 99.0],
            "close": [101.5, 101.2, 99.9, 99.5],
            "volume": [100.0] * 4,
        },
        index=idx,
    )
    bars_sl = bars_be.copy()
    bars_sl["low"] = 90.0

    class _FakeClient:
        async def fetch_ohlcv_df(self, symbol: str, tf: str, limit: int = 200, use_cache: bool = True) -> pd.DataFrame:
            return bars_be

    evs = asyncio.run(j.evaluate_open_signals(_FakeClient()))
    assert len(evs) == 1 and evs[0]["id"] == paper_id and evs[0]["new_status"] == "BE" and evs[0]["realized_r"] == 0.0
    demo_row = j.get_signal_by_id(demo_id)
    assert demo_row is not None and demo_row["status"] == "OPEN" and demo_row["closed_at"] is None


def test_demo_executor_only_if_flat_and_leverage_parsing() -> None:
    ex = BinanceDemoExecutor("k", "s", {1})
    ex._markets_loaded = True
    ex.exchange.markets = {"ETH/USDT:USDT": {"id": "ETHUSDT", "swap": True, "quote": "USDT", "active": True}}
    ex.exchange.fetch_positions = AsyncMock(
        return_value=[
            {
                "symbol": "ETH/USDT:USDT",
                "contracts": 0.023,
                "side": "short",
                "entryPrice": 1498.22,
                "markPrice": 1515.0,
                "unrealizedPnl": -0.38,
                "leverage": None,
                "marginMode": "isolated",
                "info": {"leverage": "16", "positionAmt": "-0.023"},
            }
        ]
    )
    ex.exchange.cancel_all_orders = AsyncMock(return_value=[])
    ex.exchange.fetch_balance = AsyncMock(return_value={"USDT": {"total": 5000.0, "free": 4998.0}})
    ex.exchange.fetch_open_orders = AsyncMock(return_value=[])

    # Must NOT cancel orders when position is open and only_if_flat=True
    cancelled = asyncio.run(ex.cancel_symbol_orders("ETH/USDT:USDT", only_if_flat=True))
    assert cancelled == 0
    ex.exchange.cancel_all_orders.assert_not_called()

    # Must parse leverage from info.leverage when top-level leverage is None
    snap = asyncio.run(ex.fetch_account_snapshot())
    assert len(snap.positions) == 1 and snap.positions[0].leverage == 16


def test_reconcile_demo_positions_protects_sl_moves_be_and_settles_exact(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "j.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        enable_profit_lock_trailing=False,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.2f}")

    sig = SetupSignal(
        symbol="ETH/USDT:USDT", direction="LONG", setup_type="ASIA_RANGE_BO", setup_name_tr="t", signal_tf="1h",
        score=82, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 10, 9, 5, tzinfo=timezone.utc)
    sig_id = bot.journal.add_signal(plan, created_at=created)
    bot.journal.update_signal_meta(
        sig_id,
        {"demo": True, "demo_sl_id": "sl_old", "demo_sl_price": 98.0, "demo_avg_price": 100.0, "demo_init_qty": 0.5, "demo_be_moved": False},
    )

    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

    # 1. Open on Demo, missing SL trigger -> must re-attach SL, NEVER cancel_symbol_orders
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5000.0, 4990.0, [DemoPosition("ETH/USDT:USDT", "LONG", 0.5, 100.0, 100.5, 0.25, 10, "isolated")], 0, 0
        )
    )
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(return_value=[])
    bot.demo.ensure_stop_loss = AsyncMock(return_value=(True, "sl_restored", 98.0, ""))
    bot.demo.ensure_take_profit = AsyncMock(return_value=(True, "tp_restored", 106.0, ""))
    bot.demo.cancel_symbol_orders = AsyncMock(return_value=0)
    bot.client.fetch_ohlcv_df = AsyncMock(return_value=pd.DataFrame())

    upd1 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now))
    assert upd1 == 2
    bot.demo.ensure_stop_loss.assert_awaited_once()
    bot.demo.ensure_take_profit.assert_awaited_once()
    bot.demo.cancel_symbol_orders.assert_not_called()

    # 2. Closed 1h bar hit +1R (102.0) and closed above BE -> must move SL to BE_TRAIL
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(
        return_value=[{"id": "sl_restored", "info": {"orderType": "STOP_MARKET"}}, {"id": "tp_restored", "info": {"orderType": "TAKE_PROFIT_MARKET"}}]
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl_be", ""))
    idx1h = pd.date_range("2026-12-10 08:00:00+00:00", periods=2, freq="1h", tz="UTC")
    df1h = pd.DataFrame(
        {"open": [100.0, 101.2], "high": [102.5, 101.5], "low": [99.8, 101.0], "close": [101.2, 101.3], "volume": [100.0, 10.0]},
        index=idx1h,
    )
    bot.client.fetch_ohlcv_df = AsyncMock(return_value=df1h)
    upd2 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now))
    assert upd2 == 1
    bot.demo.replace_stop_loss.assert_awaited_once()
    r_mid = bot.journal.get_signal_by_id(sig_id)
    assert r_mid is not None and r_mid["status"] == "BE_TRAIL"

    # 3. Position gone on Demo -> cancel_symbol_orders(only_if_flat=True) + exact realized PnL (+2.85$)
    bot.demo.fetch_account_snapshot = AsyncMock(return_value=DemoAccountSnapshot(5002.85, 5002.85, [], 0, 0))
    bot.demo.fetch_symbol_realized_pnl = AsyncMock(return_value=(2.85, 106.0))
    upd3 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(hours=1)))
    assert upd3 == 1
    bot.demo.cancel_symbol_orders.assert_awaited_once_with("ETH/USDT:USDT", only_if_flat=True)
    r_end = bot.journal.get_signal_by_id(sig_id)
    assert r_end is not None and r_end["status"] == "TP" and abs(float(r_end["realized_usdt"]) - 2.85) < 1e-4


def test_1a_strict_quota_and_30pct_margin_reserve_guard(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot
    from src.exchange.demo_executor import DemoExecutionResult, DemoOrderReceipt

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "q.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
    )
    bot = ScalpTelegramBot(s)
    assert s.max_open_positions == 4 and s.max_same_direction_positions == 2
    assert s.be_exempt_from_quota is False and s.margin_reserve_pct == 0.30
    assert s.max_open_risk_pct == 5.0 and s.daily_loss_limit_r == 2.5
    assert s.auto_scan_max_alerts_per_cycle == 4
    assert s.tbe_tp_r == 5.0 and s.tbe_be_trigger_r == 1.2 and s.tracker_interval_sec == 20
    s_def = Settings(_env_file=None, db_path=str(tmp_path / "def.db"), telegram_allowed_user_ids="123")
    assert s_def.account_equity_usdt == 100.0 and s_def.risk_per_trade_pct == 1.5
    assert s_def.enable_auto_compounding is True and s_def.enable_rs72_ranking is True
    assert s_def.chandelier_atr_mult_initial == 3.0 and s_def.chandelier_atr_mult_tight == 2.0
    assert s_def.enable_setup_rsi_hook is False and s_def.max_sl_pct_1h == 0.055
    assert s_def.require_1h_ema200_on_breakouts is True and s_def.max_breakout_wick_ratio == 0.40

    def _mk_plan(sym: str, direction: str = "LONG") -> object:
        sig = SetupSignal(
            symbol=sym, direction=direction, setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",  # type: ignore[arg-type]
            score=80, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
            signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
            rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
        )
        plan, _ = build_trade_plan(sig, s)
        assert plan is not None
        return plan

    # 1. Strict M2 (noBE): 2 LONG (1 PROFIT_TRAIL + 1 OPEN) fills 2/2 LONG quota -> 3rd LONG blocked
    #    and PROFIT_TRAIL contributes 0.0 to open_risk_usdt
    for sym, st in [("B/USDT:USDT", "PROFIT_TRAIL"), ("C/USDT:USDT", "OPEN")]:
        sid = bot.journal.add_signal(_mk_plan(sym, "LONG"))  # type: ignore[arg-type]
        bot.journal.update_signal_meta(sid, {"demo": True, "demo_margin_usdt": 3.0})
        if st != "OPEN":
            bot.journal.mark_signal_status(sid, st)

    bud_check = bot._demo_budget_state()
    assert abs(bud_check["open_risk_usdt"] - 1.0) < 1e-6

    sid_blk, _, err_blk = asyncio.run(bot._execute_demo_entry(_mk_plan("D/USDT:USDT", "LONG")))  # type: ignore[arg-type]
    assert sid_blk is None and "2/2" in err_blk

    # 2. Opposite SHORT still allowed when margin reserve ($70 deployable) has plenty of room
    bot.demo.open_plan = AsyncMock(
        return_value=DemoExecutionResult(
            ok=True,
            receipt=DemoOrderReceipt("S1/USDT:USDT", "SHORT", "e1", 0.5, 100.0, "sl1", 102.0, ["tp1"], 20, 50.0),
        )
    )
    sid_ok, rc, err_ok = asyncio.run(bot._execute_demo_entry(_mk_plan("S1/USDT:USDT", "SHORT")))  # type: ignore[arg-type]
    assert err_ok == "" and sid_ok is not None and rc is not None

    # 3. 30% untouched cash reserve guard: with 3/4 open (B, C, S1), if used margin >= $69, new $2+ margin trade must be blocked
    bot.journal.update_signal_meta(sid_ok, {"demo_margin_usdt": 62.0})
    sid_res, _, err_res = asyncio.run(bot._execute_demo_entry(_mk_plan("S3/USDT:USDT", "SHORT")))  # type: ignore[arg-type]
    assert sid_res is None and "tampon" in err_res.lower()

    # 4. Reserve floor lock: if closed demo losses drop effective equity <= $30, block all new entries
    bot.journal.close_signal_exact(sid_ok, "SL", -72.0)
    sid_flr, _, err_flr = asyncio.run(bot._execute_demo_entry(_mk_plan("S4/USDT:USDT", "SHORT")))  # type: ignore[arg-type]
    assert sid_flr is None and "taban" in err_flr.lower()


def test_unlimited_demo_mode_allows_multiple_symbols_but_blocks_duplicate(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot
    from src.exchange.demo_executor import DemoExecutionResult, DemoOrderReceipt

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "u.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        max_open_positions=0,
        max_same_direction_positions=0,
        margin_reserve_pct=0.0,
        max_open_risk_pct=0.0,
        daily_loss_limit_r=0.0,
    )
    assert s.max_open_positions == 0 and s.max_same_direction_positions == 0
    assert s.margin_reserve_pct == 0.0 and s.max_open_risk_pct == 0.0 and s.daily_loss_limit_r == 0.0

    bot = ScalpTelegramBot(s)
    def _mk(sym: str) -> object:
        sig = SetupSignal(
            symbol=sym, direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
            score=80, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
            signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
            rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
        )
        plan, _ = build_trade_plan(sig, s)
        assert plan is not None
        return plan

    for i in range(8):
        sym = f"C{i}/USDT:USDT"
        bot.demo.open_plan = AsyncMock(
            return_value=DemoExecutionResult(
                ok=True,
                receipt=DemoOrderReceipt(sym, "LONG", f"e{i}", 0.5, 100.0, f"sl{i}", 98.0, [f"tp{i}"], 20, 50.0),
            )
        )
        sid, rc, err = asyncio.run(bot._execute_demo_entry(_mk(sym)))  # type: ignore[arg-type]
        assert err == "" and sid is not None and rc is not None

    # Duplicate same symbol must still be blocked
    sid_dup, _, err_dup = asyncio.run(bot._execute_demo_entry(_mk("C0/USDT:USDT")))  # type: ignore[arg-type]
    assert sid_dup is None and "zaten açık" in err_dup.lower()


def test_profit_lock_trailing_steps_up_and_never_moves_back(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "tr.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        enable_profit_lock_trailing=True,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.4f}")
    bot._get_live_atr_1h = AsyncMock(return_value=1.0)  # type: ignore[method-assign]

    sig = SetupSignal(
        symbol="ENA/USDT:USDT", direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
        score=82, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 10, 8, 5, tzinfo=timezone.utc)
    sig_id = bot.journal.add_signal(plan, created_at=created)
    bot.journal.update_signal_meta(
        sig_id,
        {"demo": True, "demo_sl_id": "sl0", "demo_sl_price": 98.0, "demo_avg_price": 100.0, "demo_init_qty": 0.5},
    )
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(
        return_value=[{"id": "sl0", "info": {"orderType": "STOP_MARKET"}}, {"id": "tp0", "info": {"orderType": "TAKE_PROFIT_MARKET"}}]
    )

    # 1. Mark below +1.20R (+1.10R = 102.20) -> MUST NOT choke breakout yet
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5001.1, 4990.0, [DemoPosition("ENA/USDT:USDT", "LONG", 0.5, 100.0, 102.20, 1.10, 10, "isolated")], 0, 2
        )
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl0", ""))
    assert asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now)) == 0

    # 1b. Mark reaches +1.25R (102.50) -> arms BE (~100.13)
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5001.25, 4990.0, [DemoPosition("ENA/USDT:USDT", "LONG", 0.5, 100.0, 102.50, 1.25, 10, "isolated")], 0, 2
        )
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl1", ""))
    u1 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(minutes=1)))
    assert u1 == 1
    sl1_px = bot.demo.replace_stop_loss.call_args[0][2]
    assert abs(sl1_px - 100.13) < 0.05
    assert bot.journal.get_signal_by_id(sig_id)["status"] == "PROFIT_TRAIL"

    # 2. Mark surges to +2.40R (104.80, mult=3.0x ATR=3.0) -> Chandelier steps SL up to 101.80
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5002.4, 4990.0, [DemoPosition("ENA/USDT:USDT", "LONG", 0.5, 100.0, 104.80, 2.40, 10, "isolated")], 0, 2
        )
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl2", ""))
    u2 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(minutes=2)))
    assert u2 == 1
    sl2_px = bot.demo.replace_stop_loss.call_args[0][2]
    assert abs(sl2_px - 101.80) < 0.05

    # 2b. Mark reaches +2.60R (105.20, mult tightens 3.0 -> 2.0x ATR=2.0) -> Chandelier steps SL up to 103.20
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5002.60, 4990.0, [DemoPosition("ENA/USDT:USDT", "LONG", 0.5, 100.0, 105.20, 2.60, 10, "isolated")], 0, 2
        )
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl2b", ""))
    u2b = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(minutes=3)))
    assert u2b == 1
    sl2b_px = bot.demo.replace_stop_loss.call_args[0][2]
    assert abs(sl2b_px - 103.20) < 0.05

    # 3. Mark drops back to 103.50 -> SL must NEVER move down
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5001.75, 4990.0, [DemoPosition("ENA/USDT:USDT", "LONG", 0.5, 100.0, 103.50, 1.75, 10, "isolated")], 0, 2
        )
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl3", ""))
    u3 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(minutes=4)))
    assert u3 == 0
    bot.demo.replace_stop_loss.assert_not_called()


def test_be_trail_upgrades_to_profit_trail_and_classifies_trail_win(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "be_up.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        enable_profit_lock_trailing=True,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.4f}")
    bot.demo.round_price = MagicMock(side_effect=lambda sym, px: round(float(px), 4))  # type: ignore[method-assign]

    sig = SetupSignal(
        symbol="1000PEPE/USDT:USDT", direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
        score=82, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 10, 8, 5, tzinfo=timezone.utc)
    sig_id = bot.journal.add_signal(plan, created_at=created)
    # Reproduce BE_TRAIL at entry*(1+cost) = 100.13, mark advances to +2.20R (104.40) -> Chandelier 3.0x ATR (1.0) locks 101.40
    bot._get_live_atr_1h = AsyncMock(return_value=1.0)  # type: ignore[method-assign]
    bot.journal.mark_signal_status(sig_id, "BE_TRAIL")
    bot.journal.update_signal_meta(
        sig_id,
        {
            "demo": True,
            "demo_sl_id": "sl_be",
            "demo_sl_price": 100.13,
            "demo_avg_price": 100.0,
            "demo_init_qty": 0.5,
            "demo_peak_r": 2.20,
        },
    )
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(
        return_value=[
            {"id": "sl_be", "info": {"orderType": "STOP_MARKET"}},
            {"id": "tp0", "info": {"orderType": "TAKE_PROFIT_MARKET"}},
        ]
    )
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5002.2, 4990.0, [DemoPosition("1000PEPE/USDT:USDT", "LONG", 0.5, 100.0, 104.40, 2.20, 14, "isolated")], 0, 2
        )
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl_prof", ""))
    upd = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now))
    assert upd == 1
    row_after = bot.journal.get_signal_by_id(sig_id)
    assert row_after is not None and row_after["status"] == "PROFIT_TRAIL"
    meta_after = bot.journal.get_signal_meta(row_after)
    assert abs(float(meta_after["demo_sl_price"]) - 101.40) < 1e-4

    # When closed on Demo with +0.15R from PROFIT_TRAIL -> status must be TRAIL_WIN
    bot.demo.fetch_account_snapshot = AsyncMock(return_value=DemoAccountSnapshot(5000.15, 5000.15, [], 0, 0))
    bot.demo.cancel_symbol_orders = AsyncMock(return_value=0)
    bot.demo.fetch_symbol_realized_pnl = AsyncMock(return_value=(0.15, 100.33))
    upd_close = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(minutes=5)))
    assert upd_close == 1
    r_closed = bot.journal.get_signal_by_id(sig_id)
    assert r_closed is not None and r_closed["status"] == "TRAIL_WIN"

    # Mid-ladder PROFIT_TRAIL close at +1.20R must also classify as TRAIL_WIN (not full TP)
    sig_id2 = bot.journal.add_signal(plan, created_at=created)
    bot.journal.mark_signal_status(sig_id2, "PROFIT_TRAIL")
    bot.journal.update_signal_meta(sig_id2, {"demo": True, "demo_sl_id": "sl_p2", "demo_sl_price": 102.0})
    bot.demo.fetch_symbol_realized_pnl = AsyncMock(return_value=(1.20, 102.53))
    upd_close2 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now + timedelta(minutes=6)))
    assert upd_close2 == 1
    r_closed2 = bot.journal.get_signal_by_id(sig_id2)
    assert r_closed2 is not None and r_closed2["status"] == "TRAIL_WIN"


def test_reconcile_alerts_on_kritik_sl_and_untracked_orphan(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "alert.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        enable_profit_lock_trailing=True,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    bot._connected_override = True
    bot.demo._connected = True
    bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.2f}")
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

    # 1. Untracked orphan position with NO SL alerts once and does not spam second poll
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5000.0, 4990.0, [DemoPosition("XRP/USDT:USDT", "SHORT", 10.0, 1.0, 1.02, -0.2, 10, "isolated")], 0, 0
        )
    )
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(return_value=[])
    assert asyncio.run(bot._reconcile_demo_positions(fake_app)) == 1
    first_msg = fake_app.bot.send_message.call_args.kwargs["text"]
    assert "Takipsiz Demo Pozisyon" in first_msg and "SL YOK" in first_msg
    assert asyncio.run(bot._reconcile_demo_positions(fake_app)) == 0

    # 2. KRİTİK replace_stop_loss error sends 🚨 Telegram alert
    sig = SetupSignal(
        symbol="SOL/USDT:USDT", direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
        score=82, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 10, 8, 5, tzinfo=timezone.utc)
    sid = bot.journal.add_signal(plan, created_at=created)
    bot.journal.update_signal_meta(
        sid, {"demo": True, "demo_sl_id": "sl0", "demo_sl_price": 98.0, "demo_avg_price": 100.0}
    )
    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5001.2, 4990.0, [DemoPosition("SOL/USDT:USDT", "LONG", 0.5, 100.0, 102.4, 1.2, 10, "isolated")], 0, 2
        )
    )
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(
        return_value=[{"id": "sl0", "info": {"orderType": "STOP_MARKET"}}, {"id": "tp0", "info": {"orderType": "TAKE_PROFIT_MARKET"}}]
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(False, "", "KRİTİK: Eski SL iptal edildi, yeni kurulamadı!"))
    fake_app.bot.send_message.reset_mock()
    asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now))
    sent_texts = [c.kwargs["text"] for c in fake_app.bot.send_message.call_args_list]
    assert any("KRİTİK" in t and "🚨" in t for t in sent_texts)


def test_simulate_portfolio_unlimited_caps() -> None:
    from src.backtest.runner import BacktestReport, BacktestTrade, simulate_portfolio_equity

    t0 = pd.Timestamp("2026-12-10 08:00:00+00:00")
    trades = [
        BacktestTrade(
            symbol=f"C{i}/USDT:USDT",
            entry_time=t0,
            exit_time=t0 + pd.Timedelta(hours=2),
            direction="LONG",
            setup_type="BB_SQUEEZE_BO",
            score=80,
            entry_price=100.0,
            sl=98.0,
            tp1=106.0,
            tp2=106.0,
            tp3=106.0,
            outcome="TP1",
            realized_r=1.0,
            is_first_half=True,
        )
        for i in range(4)
    ]
    rep = BacktestReport(symbol="MULTI", bars_5m=100, trades=trades, total_trades=4)
    pf = simulate_portfolio_equity([rep], initial_equity=100.0, risk_pct=1.0, max_open=0, max_same_dir=0)
    assert pf["taken_trades"] == 4 and pf["skipped_corr"] == 0 and pf["final_equity"] > 100.0


def test_profit_lock_clamps_on_narrow_sl_and_pullback_retry() -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    fn = ScalpTelegramBot._compute_profit_lock_sl
    # Case A: narrow SL (0.65%), peak +1.85R, mark right at +1.85R -> clamped safely below mark
    res_a = fn("LONG", 100.0, 99.35, 0.0013, 1.85, 101.2025)
    assert res_a is not None
    sl_a, lock_a = res_a
    assert sl_a <= 101.2025 - 0.15 * 0.65 + 1e-9
    assert lock_a >= 1.45

    # Case B: pullback after transient retry (peak +1.85R, mark pulled back to +1.50R = 103.00)
    res_b = fn("LONG", 100.0, 98.0, 0.0013, 1.85, 103.00)
    assert res_b is not None
    sl_b, lock_b = res_b
    assert abs(sl_b - 102.70) < 1e-6 and 1.25 <= lock_b <= 1.32

    # Case C: SHORT symmetry on narrow SL (0.65%)
    res_c = fn("SHORT", 100.0, 100.65, 0.0013, 1.85, 98.7975)
    assert res_c is not None
    sl_c, lock_c = res_c
    assert sl_c >= 98.7975 + 0.15 * 0.65 - 1e-9
    assert lock_c >= 1.45

    # Case D: mark pulled back below BE + 0.10R + 0.15R buffer -> None
    assert fn("LONG", 100.0, 98.0, 0.0013, 1.85, 100.50) is None


def test_reconcile_skips_when_action_lock_held(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "lk.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
    )
    bot = ScalpTelegramBot(s)
    bot.demo.fetch_account_snapshot = AsyncMock()
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

    async def _run() -> int:
        async with bot._action_lock:
            return await bot._reconcile_demo_positions(fake_app)

    assert asyncio.run(_run()) == 0
    bot.demo.fetch_account_snapshot.assert_not_called()


def test_demo_expiry_skips_profit_trail_and_closes_open(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "exp.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.5,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    bot.demo._connected = True
    bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.2f}")
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

    def _mk(sym: str):
        sig = SetupSignal(
            symbol=sym, direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
            score=80, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
            signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
            rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
        )
        p, _ = build_trade_plan(sig, s)
        assert p is not None
        return p

    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    now = created + timedelta(hours=49)
    sid_tr = bot.journal.add_signal(_mk("SOL/USDT:USDT"), created_at=created)
    bot.journal.mark_signal_status(sid_tr, "PROFIT_TRAIL")
    bot.journal.update_signal_meta(sid_tr, {"demo": True, "demo_sl_id": "sl1", "demo_sl_price": 101.8, "demo_peak_r": 1.6, "expiry_hours": 48})

    sid_op = bot.journal.add_signal(_mk("AVAX/USDT:USDT"), created_at=created)
    bot.journal.update_signal_meta(sid_op, {"demo": True, "demo_sl_id": "sl2", "demo_sl_price": 98.0, "expiry_hours": 48})

    bot.demo.fetch_account_snapshot = AsyncMock(
        return_value=DemoAccountSnapshot(
            5000.0, 4990.0, [
                DemoPosition("SOL/USDT:USDT", "LONG", 0.5, 100.0, 103.0, 1.5, 10, "isolated"),
                DemoPosition("AVAX/USDT:USDT", "LONG", 0.5, 100.0, 100.2, 0.1, 10, "isolated"),
            ], 0, 4
        )
    )
    bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(
        return_value=[{"id": "sl1", "info": {"orderType": "STOP_MARKET"}}, {"id": "sl2", "info": {"orderType": "STOP_MARKET"}}, {"id": "tp", "info": {"orderType": "TAKE_PROFIT_MARKET"}}]
    )
    bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl_new", ""))
    bot.demo.close_symbol_position = AsyncMock(return_value=(True, 100.2, ""))
    bot.demo.fetch_symbol_realized_pnl = AsyncMock(return_value=(0.10, 100.2))

    upd = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=now))
    assert upd >= 1
    bot.demo.close_symbol_position.assert_awaited_once_with("AVAX/USDT:USDT", client_tag=f"e{sid_op}")
    assert bot.journal.get_signal_by_id(sid_op)["status"] == "EXPIRED"  # type: ignore[index]
    assert bot.journal.get_signal_by_id(sid_tr)["closed_at"] is None  # type: ignore[index]


def test_profit_trail_close_near_tp1_classifies_as_tp(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "tpcls.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="k",
        binance_demo_api_secret="sec",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.5,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    bot.demo._connected = True
    bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.2f}")
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

    sig = SetupSignal(
        symbol="RIVER/USDT:USDT", direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
        score=80, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    created = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    sid = bot.journal.add_signal(plan, created_at=created)
    bot.journal.mark_signal_status(sid, "PROFIT_TRAIL")
    bot.journal.update_signal_meta(sid, {"demo": True, "demo_sl_id": "sl1", "demo_sl_price": 102.5})

    bot.demo.fetch_account_snapshot = AsyncMock(return_value=DemoAccountSnapshot(5002.4, 5002.4, [], 0, 0))
    bot.demo.cancel_symbol_orders = AsyncMock(return_value=0)
    # close_px within 0.15 * sl_dist (0.30) of tp1 (110.0), even though realized ratio is < 1.75R
    bot.demo.fetch_symbol_realized_pnl = AsyncMock(return_value=(2.40, 109.85))
    assert asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=created + timedelta(hours=2))) == 1
    assert bot.journal.get_signal_by_id(sid)["status"] == "TP"  # type: ignore[index]


def test_maybe_send_daily_summary_once_in_window(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "ds.db"),
        telegram_allowed_user_ids="123",
        daily_summary_enabled=True,
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.5,
    )
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

    sig = SetupSignal(
        symbol="SOL/USDT:USDT", direction="LONG", setup_type="BB_SQUEEZE_BO", setup_name_tr="t", signal_tf="1h",
        score=80, signal_close=100.0, live_price=100.0, atr_5m=0.0, atr_15m=0.0, atr_1h=1.0,
        signal_bar_low=99.0, signal_bar_high=101.0, recent_5_low=98.0, recent_5_high=102.0,
        rsi14_5m=50.0, adx14_15m=20.0, vol_ratio_5m=1.5, deriv=DerivativesSnapshot(), btc_regime=_btc_regime(),
    )
    plan, _ = build_trade_plan(sig, s)
    assert plan is not None
    sid = bot.journal.add_signal(plan, created_at=datetime(2026, 12, 23, 8, 0, tzinfo=timezone.utc))
    bot.journal.close_signal_exact(sid, "TRAIL_WIN", 1.80, close_price=102.5, now_utc=datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc))

    # Outside window -> False
    assert asyncio.run(bot._maybe_send_daily_summary(fake_app, datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc))) is False
    # Inside 00:05–00:30 UTC -> True, sends once
    assert asyncio.run(bot._maybe_send_daily_summary(fake_app, datetime(2026, 12, 24, 0, 10, tzinfo=timezone.utc))) is True
    msg = fake_app.bot.send_message.call_args.kwargs["text"]
    assert "2026-12-23 UTC" in msg and "1.80" in msg
    # Second call same day -> False
    assert asyncio.run(bot._maybe_send_daily_summary(fake_app, datetime(2026, 12, 24, 0, 15, tzinfo=timezone.utc))) is False


def test_breakout_anti_wick_and_ema200_filters() -> None:
    df = _make_1h_trend(n=320, end_utc="2026-12-10 20:00:00+00:00", slope=0.35, base=100.0)
    flat_px = float(df["close"].iloc[-26])
    for k in range(-25, -1):
        df.iloc[k, df.columns.get_loc("open")] = flat_px
        df.iloc[k, df.columns.get_loc("close")] = flat_px + (0.05 if k % 2 == 0 else -0.05)
        df.iloc[k, df.columns.get_loc("high")] = flat_px + 0.15
        df.iloc[k, df.columns.get_loc("low")] = flat_px - 0.15
    df.iloc[-1, df.columns.get_loc("open")] = flat_px
    df.iloc[-1, df.columns.get_loc("close")] = flat_px + 3.0
    df.iloc[-1, df.columns.get_loc("low")] = flat_px - 0.1
    df.iloc[-1, df.columns.get_loc("high")] = flat_px + 3.2  # clean wick
    df.iloc[-1, df.columns.get_loc("volume")] = 3000.0

    s_ok = Settings(
        _env_file=None,
        enable_setup_asia_bo=False, enable_setup_sqz_bo=True, enable_setup_rsi_hook=False,
        enable_setup_d_crowded_squeeze=False, enable_setup_e_long_liq_flush=False,
        require_1h_ema200_on_breakouts=True, max_breakout_wick_ratio=0.40,
    )
    assert evaluate_symbol_setup(
        "AVAX/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df, flat_px + 3.0, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_ok, drop_live_bar=False,
    ).signal is not None

    # Heavy upper rejection wick (> 0.40) -> rejected
    df_wick = df.copy()
    df_wick.iloc[-1, df_wick.columns.get_loc("high")] = flat_px + 7.0  # wick = 4.0 / 7.1 = 0.56 > 0.40
    assert evaluate_symbol_setup(
        "AVAX/USDT:USDT", pd.DataFrame(), pd.DataFrame(), df_wick, flat_px + 3.0, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_ok, drop_live_bar=False,
    ).signal is None

    # Close below 1h EMA200 -> rejected
    e1h = enrich_indicators(df, drop_live_bar=False)
    e1h.iloc[-1, e1h.columns.get_loc("ema200")] = float(e1h["close"].iloc[-1]) + 5.0
    assert evaluate_symbol_setup(
        "AVAX/USDT:USDT", pd.DataFrame(), pd.DataFrame(), e1h, flat_px + 3.0, _btc_regime("BULLISH"),
        DerivativesSnapshot(spread_pct=0.0001), s_ok, precomputed=True,
    ).signal is None


def test_sync_watchdog_alerts_after_3_failures_and_recovers(tmp_path: Path) -> None:
    from src.bot.telegram_app import ScalpTelegramBot

    s = Settings(_env_file=None, db_path=str(tmp_path / "wd.db"), telegram_allowed_user_ids="123")
    bot = ScalpTelegramBot(s)
    bot._known_chats = {123}
    fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

    bot._reconcile_demo_positions = AsyncMock(side_effect=RuntimeError("DNS down"))  # type: ignore[method-assign]
    asyncio.run(bot._run_sync_step(fake_app))
    asyncio.run(bot._run_sync_step(fake_app))
    assert fake_app.bot.send_message.call_count == 0
    asyncio.run(bot._run_sync_step(fake_app))
    assert fake_app.bot.send_message.call_count == 1
    assert "Senkronizasyon Uyarısı" in fake_app.bot.send_message.call_args.kwargs["text"]
    asyncio.run(bot._run_sync_step(fake_app))
    assert fake_app.bot.send_message.call_count == 1  # no spam

    bot._reconcile_demo_positions = AsyncMock(return_value=0)  # type: ignore[method-assign]
    asyncio.run(bot._run_sync_step(fake_app))
    assert fake_app.bot.send_message.call_count == 2
    assert "Düzeldi" in fake_app.bot.send_message.call_args.kwargs["text"]
    assert bot._sync_fail_streak == 0 and bot._sync_alerted is False
