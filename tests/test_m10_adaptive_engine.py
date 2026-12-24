from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd

from src.analysis.scanner import _compute_rs72_vs_btc, sort_plans_by_priority
from src.analysis.scorer import BtcRegime, DerivativesSnapshot, SetupSignal
from src.bot.telegram_app import ScalpTelegramBot
from src.config import Settings
from src.exchange.demo_executor import DemoAccountSnapshot, DemoExecutionResult, DemoOrderReceipt, DemoPosition
from src.risk.planner import TradePlan, build_trade_plan


def _mk_signal(symbol: str = "SOL/USDT:USDT", direction: str = "LONG", entry: float = 100.0, atr1h: float = 1.0) -> SetupSignal:
    return SetupSignal(
        symbol=symbol,
        direction=direction,  # type: ignore[arg-type]
        setup_type="BB_SQUEEZE_BO",
        setup_name_tr="Volatilite Sıkışma Kırılımı (1s)",
        signal_tf="1h",
        score=82,
        signal_close=entry,
        live_price=entry,
        atr_5m=0.0,
        atr_15m=0.0,
        atr_1h=atr1h,
        signal_bar_low=entry - 0.5,
        signal_bar_high=entry + 0.5,
        recent_5_low=entry - 1.0,
        recent_5_high=entry + 1.0,
        rsi14_5m=55.0,
        adx14_15m=24.0,
        vol_ratio_5m=1.8,
        deriv=DerivativesSnapshot(),
        btc_regime=BtcRegime("BULLISH", "NONE", 90000.0, 200.0, "ok", "BULLISH", "BULLISH"),
    )


def _mk_ohlcv_1h(n: int = 80, start_px: float = 100.0, end_px: float = 110.0, atr_step: float = 1.0) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01", periods=n, freq="1h", tz="UTC")
    closes = np.linspace(start_px, end_px, n)
    return pd.DataFrame(
        {
            "open": closes - 0.2 * atr_step,
            "high": closes + 0.5 * atr_step,
            "low": closes - 0.5 * atr_step,
            "close": closes,
            "volume": np.full(n, 1000.0),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# 1. M10 Adaptive Live-ATR Chandelier Trailing Stop
# ---------------------------------------------------------------------------


def test_m10_adaptive_chandelier_thresholds_tightening_and_symmetry() -> None:
    fn = ScalpTelegramBot._compute_adaptive_chandelier_sl
    # Entry=100, orig_sl=98 (sl_dist=2.0), cost=0.0013 -> be_base = 100.13
    # 1) Strictly below +1.20R -> MUST return None (let breakout breathe)
    assert fn("LONG", 100.0, 98.0, 0.0013, 1.19, 102.38, 1.0, 102.38) is None

    # 2) At +1.20R (peak=102.4, live_atr=1.0): 102.4 - 3.0*1.0 = 99.4 < be_base(100.13) -> locks exactly at BE
    r_be = fn("LONG", 100.0, 98.0, 0.0013, 1.20, 102.40, 1.0, 102.40)
    assert r_be is not None
    sl_be, lk_be = r_be
    assert abs(sl_be - 100.13) < 1e-6 and lk_be == 0.0

    # 3) At +2.40R (peak=104.8, live_atr=1.0 -> mult=3.0): ch_sl = 104.8 - 3.0 = 101.8 (> be_base)
    r_mid = fn("LONG", 100.0, 98.0, 0.0013, 2.40, 104.80, 1.0, 104.80)
    assert r_mid is not None
    assert abs(r_mid[0] - 101.80) < 1e-6 and 0.80 <= r_mid[1] <= 0.85

    # 4) Volatility expansion: if live_atr spikes to 1.8 at +2.40R -> 104.8 - 5.4 = 99.4 < be_base -> widens to BE
    r_vol = fn("LONG", 100.0, 98.0, 0.0013, 2.40, 104.80, 1.8, 104.80)
    assert r_vol is not None and abs(r_vol[0] - 100.13) < 1e-6

    # 5) Regime tightening at >= +2.50R (peak=105.0, live_atr=1.0 -> mult drops 3.0 -> 2.0): ch_sl = 105.0 - 2.0 = 103.0
    r_tight = fn("LONG", 100.0, 98.0, 0.0013, 2.50, 105.00, 1.0, 105.00)
    assert r_tight is not None
    assert abs(r_tight[0] - 103.00) < 1e-6 and 1.40 <= r_tight[1] <= 1.45

    # 6) Mark-price safety clamp on pullback: peak=105.0 (cand=103.0), mark pulled back to 102.0 -> clamped to 102.0 - 0.15*2.0 = 101.70
    r_pb = fn("LONG", 100.0, 98.0, 0.0013, 2.50, 105.00, 1.0, 102.00)
    assert r_pb is not None and abs(r_pb[0] - 101.70) < 1e-6

    # 7) Mark pulled back below BE + 0.15*sl_dist -> MUST return None (never reject on Binance)
    assert fn("LONG", 100.0, 98.0, 0.0013, 2.50, 105.00, 1.0, 100.20) is None

    # 8) NaN / zero live_atr safely falls back to sl_dist / 2.0 = 1.0
    r_nan = fn("LONG", 100.0, 98.0, 0.0013, 2.50, 105.00, float("nan"), 105.00)
    assert r_nan is not None and abs(r_nan[0] - 103.00) < 1e-6

    # 9) Full SHORT symmetry: entry=100, orig_sl=102 (sl_dist=2.0), peak=+2.50R (95.0), live_atr=1.0 -> 95.0 + 2.0 = 97.0
    r_sh = fn("SHORT", 100.0, 102.0, 0.0013, 2.50, 95.00, 1.0, 95.00)
    assert r_sh is not None
    assert abs(r_sh[0] - 97.00) < 1e-6 and 1.40 <= r_sh[1] <= 1.45
    assert fn("SHORT", 100.0, 102.0, 0.0013, 1.19, 97.62, 1.0, 97.62) is None
    assert fn("SHORT", 100.0, 102.0, 0.0013, 2.50, 95.00, 1.0, 99.80) is None


def test_m10_reconcile_uses_live_atr_and_never_loosens_locked_stop(tmp_path: Path) -> None:
    s = Settings(
        _env_file=None,
        db_path=str(tmp_path / "m10_rec.db"),
        telegram_allowed_user_ids="123",
        binance_demo_api_key="TEST_KEY_123",
        binance_demo_api_secret="TEST_SEC_123",
    )
    bot = ScalpTelegramBot(s)
    try:
        bot._known_chats = {123}
        bot.demo._connected = True
        bot.client.format_price = MagicMock(side_effect=lambda sym, px: f"{float(px):.2f}")
        # Live 1h OHLCV with ATR ~ 1.0
        bot.client.fetch_ohlcv_df = AsyncMock(return_value=_mk_ohlcv_1h(40, 100.0, 105.0, atr_step=1.0))
        fake_app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))))

        plan, err = build_trade_plan(_mk_signal("SOL/USDT:USDT", "LONG", 100.0, atr1h=1.0), s)
        assert plan is not None and err is None
        # M10 TP MUST be 5.0R (100 + 5*2.0 = 110.0) and BE trigger 1.2R (102.4)
        assert abs(plan.tp1 - 110.0) < 1e-6
        assert abs(plan.be_trigger_price - 102.4) < 1e-6

        sid = bot.journal.add_signal(plan, created_at=datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc))
        bot.journal.update_signal_meta(sid, {"demo": True, "demo_sl_id": "sl0", "demo_sl_price": 98.0, "demo_avg_price": 100.0})

        # Step 1: mark = 105.2 (+2.6R -> tight mult 2.0x live ATR ~ 1.0 -> SL moves near ~103.2)
        bot.demo.fetch_account_snapshot = AsyncMock(
            return_value=DemoAccountSnapshot(5000.0, 4990.0, [DemoPosition("SOL/USDT:USDT", "LONG", 0.5, 100.0, 105.2, 2.6, 10, "isolated")], 0, 2)
        )
        bot.demo.fetch_symbol_open_trigger_orders = AsyncMock(
            return_value=[{"id": "sl0", "info": {"orderType": "STOP_MARKET"}}, {"id": "tp0", "info": {"orderType": "TAKE_PROFIT_MARKET"}}]
        )
        bot.demo.replace_stop_loss = AsyncMock(return_value=(True, "sl1", ""))
        bot.demo.round_price = MagicMock(side_effect=lambda sym, px: round(float(px), 4))

        upd1 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)))
        assert upd1 == 1
        row1 = bot.journal.get_signal_by_id(sid)
        meta1 = bot.journal.get_signal_meta(row1)
        assert row1 is not None and row1["status"] == "PROFIT_TRAIL"
        assert meta1["demo_sl_price"] > 102.5
        assert meta1["demo_peak_price"] >= 105.2

        # Step 2: Live ATR suddenly explodes to 5.0 -> stop MUST NEVER loosen below already locked SL!
        bot._live_atr1h_cache.clear()
        bot.client.fetch_ohlcv_df = AsyncMock(return_value=_mk_ohlcv_1h(40, 100.0, 105.0, atr_step=5.0))
        bot.demo.replace_stop_loss.reset_mock()
        upd2 = asyncio.run(bot._reconcile_demo_positions(fake_app, now_utc=datetime(2026, 12, 24, 12, 5, tzinfo=timezone.utc)))
        assert upd2 == 0
        bot.demo.replace_stop_loss.assert_not_awaited()

        # Step 3: Corrupt / out-of-scale live ATR (0.001x or 20x entry ATR) MUST be rejected and fall back safely
        bot._live_atr1h_cache.clear()
        bot.client.fetch_ohlcv_df = AsyncMock(return_value=_mk_ohlcv_1h(40, 100.0, 100.001, atr_step=0.001))
        assert abs(asyncio.run(bot._get_live_atr_1h("SOL/USDT:USDT", fallback_atr=1.0)) - 1.0) < 1e-9
    finally:
        asyncio.run(bot.demo.close())
        asyncio.run(bot.client.close())


# ---------------------------------------------------------------------------
# 2. RS72 Relative Strength vs BTC Ranking (Zero-Lookahead)
# ---------------------------------------------------------------------------


def test_rs72_computation_and_directional_ranking() -> None:
    btc = _mk_ohlcv_1h(80, 100.0, 105.0)    # 72h return ~ +4.5%
    leader = _mk_ohlcv_1h(80, 100.0, 125.0) # 72h return ~ +22.5% -> RS72 strongly positive
    laggard = _mk_ohlcv_1h(80, 100.0, 88.0) # 72h return ~ -10.8% -> RS72 strongly negative

    assert _compute_rs72_vs_btc("BTC/USDT:USDT", btc, btc) == 0.0
    assert _compute_rs72_vs_btc("SHORT/USDT:USDT", leader.iloc[:50], btc) is None
    rs_lead = _compute_rs72_vs_btc("SOL/USDT:USDT", leader, btc)
    rs_lag = _compute_rs72_vs_btc("DOGE/USDT:USDT", laggard, btc)
    assert rs_lead is not None and rs_lead > 0.10
    assert rs_lag is not None and rs_lag < -0.10

    s = Settings(_env_file=None)
    p_weak_long, _ = build_trade_plan(_mk_signal("AAA/USDT:USDT", "LONG", 100.0), s)
    p_strong_long, _ = build_trade_plan(_mk_signal("BBB/USDT:USDT", "LONG", 100.0), s)
    p_strong_short, _ = build_trade_plan(_mk_signal("CCC/USDT:USDT", "SHORT", 100.0), s)
    p_none, _ = build_trade_plan(_mk_signal("DDD/USDT:USDT", "LONG", 100.0), s)
    assert p_weak_long and p_strong_long and p_strong_short and p_none

    p_weak_long.score = 90
    p_weak_long.rs72_vs_btc = 0.02
    p_strong_long.score = 78
    p_strong_long.rs72_vs_btc = 0.18
    p_strong_short.score = 80
    p_strong_short.rs72_vs_btc = -0.25  # Directional RS for SHORT = +0.25 -> #1!
    p_none.score = 99
    p_none.rs72_vs_btc = None

    ranked = sort_plans_by_priority([p_none, p_weak_long, p_strong_long, p_strong_short], enable_rs72=True)
    assert [p.symbol for p in ranked] == [
        "CCC/USDT:USDT",  # SHORT with -25% RS (+0.25 directional)
        "BBB/USDT:USDT",  # LONG with +18% RS (+0.18 directional)
        "AAA/USDT:USDT",  # LONG with +2% RS
        "DDD/USDT:USDT",  # None RS always ranked after valid RS
    ]

    # When RS72 disabled, pure score order takes over
    by_score = sort_plans_by_priority(ranked, enable_rs72=False)
    assert by_score[0].symbol == "DDD/USDT:USDT" and by_score[1].symbol == "AAA/USDT:USDT"


# ---------------------------------------------------------------------------
# 3. Auto-Compounding Equity Scaling, Reserve Floor Ratchet & Notional Cap
# ---------------------------------------------------------------------------


def test_auto_compounding_scales_up_on_profits_and_down_on_drawdown(tmp_path: Path) -> None:
    s = Settings(
        _env_file=None,
        trading_env="live",
        live_trading_enabled=True,
        binance_live_api_key="LIVE_KEY_TEST_123",
        binance_live_api_secret="LIVE_SEC_TEST_123",
        telegram_allowed_user_ids="777",
        live_db_path=str(tmp_path / "cmp_live.db"),
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.5,
        margin_reserve_pct=0.30,
        enable_auto_compounding=True,
    )
    bot = ScalpTelegramBot(s)
    try:
        # Inject a closed +$50 Demo/Live win -> eff_eq = $150, reserve_floor ratchets to 30% * 150 = $45!
        p_init, _ = build_trade_plan(_mk_signal("BTC/USDT:USDT", "LONG", 100.0, atr1h=1.0), s)
        assert p_init is not None
        sid0 = bot.journal.add_signal(p_init)
        bot.journal.update_signal_meta(sid0, {"demo": True})
        bot.journal.close_signal_exact(sid0, "TP", 50.0, close_price=110.0)

        bud_up = bot._demo_budget_state()
        assert abs(bud_up["eff_eq"] - 150.0) < 1e-6
        assert abs(bud_up["reserve_floor"] - 45.0) < 1e-6
        assert bot._effective_settings().account_equity_usdt == 150.0

        # Execute a plan originally built at $100 -> _execute_demo_entry MUST compound it up to $150 (1.5% = $2.25 risk)
        captured: list[TradePlan] = []

        async def _fake_open(p: TradePlan, client_tag: str = "sig") -> DemoExecutionResult:
            captured.append(p)
            return DemoExecutionResult(
                ok=True,
                receipt=DemoOrderReceipt(p.symbol, p.direction, "e1", p.quantity_coin, p.entry_price, "s1", p.stop_loss, ["t1"], p.recommended_leverage, p.notional_usdt, tp_price=p.tp1),
            )

        bot.demo.open_plan = _fake_open  # type: ignore[method-assign]
        p_stale, _ = build_trade_plan(_mk_signal("SOL/USDT:USDT", "LONG", 100.0, atr1h=1.0), s)
        assert p_stale is not None and abs(p_stale.risk_usdt - 1.50) < 1e-6

        sig_id, rc, err = asyncio.run(bot._execute_demo_entry(p_stale))
        assert sig_id is not None and rc is not None and err == ""
        assert len(captured) == 1
        assert abs(captured[0].risk_usdt - 2.25) < 0.05  # 1.5% of $150!
        assert abs(bot.demo.min_free_usdt - 45.0) < 1e-6
        assert abs(bot.demo.max_notional_usdt - 300.0) < 1e-6  # 2.0x eff_eq = $300 (capped <= $2000)

        # Now close that trade at -$70 loss -> eff_eq drops to $80
        # Reserve floor MUST stay >= $30 (30% of starting $100), risk MUST shrink to 1.5% of $80 = $1.20!
        bot.journal.close_signal_exact(sig_id, "SL", -70.0, close_price=98.0)
        bud_dn = bot._demo_budget_state()
        assert abs(bud_dn["eff_eq"] - 80.0) < 1e-6
        assert abs(bud_dn["reserve_floor"] - 30.0) < 1e-6
        assert bot._effective_settings().account_equity_usdt == 80.0

        p_dn, _ = build_trade_plan(_mk_signal("AVAX/USDT:USDT", "LONG", 100.0, atr1h=1.0), s)
        assert p_dn is not None
        sig_id2, _, err2 = asyncio.run(bot._execute_demo_entry(p_dn))
        assert sig_id2 is not None and err2 == ""
        assert abs(captured[1].risk_usdt - 1.20) < 0.05  # 1.5% of $80!
        assert abs(bot.demo.min_free_usdt - 30.0) < 1e-6
        assert abs(bot.demo.max_notional_usdt - 200.0) < 1e-6  # Never below live_max_notional_usdt ($200)
    finally:
        asyncio.run(bot.demo.close())
        asyncio.run(bot.client.close())
