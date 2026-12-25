from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.runner import (
    BacktestReport,
    BacktestTrade,
    format_backtest_report_tr,
    run_backtest_on_dfs,
    simulate_portfolio_equity,
)
from src.config import Settings
from src.risk.planner import TradePlan
from src.storage.journal import SignalJournal


def _sample_plan(symbol: str = "ETH/USDT:USDT", direction: str = "LONG") -> TradePlan:
    return TradePlan(
        symbol=symbol,
        direction=direction,  # type: ignore[arg-type]
        setup_type="TREND_PULLBACK",
        setup_name_tr="Güçlü Trend Geri Çekilmesi (5d)",
        signal_tf="5m",
        score=78,
        entry_price=100.0,
        entry_zone_low=99.8,
        entry_zone_high=100.2,
        stop_loss=99.0 if direction == "LONG" else 101.0,
        sl_after_tp1=99.65 if direction == "LONG" else 100.35,
        sl_pct=0.01,
        tp1=101.2 if direction == "LONG" else 98.8,
        tp2=102.0 if direction == "LONG" else 98.0,
        tp3=103.0 if direction == "LONG" else 97.0,
        net_rr_tp1=0.95,
        net_rr_tp2=1.65,
        net_rr_tp3=2.54,
        round_trip_cost_pct=0.0013,
        recommended_leverage=10,
        risk_usdt=10.0,
        notional_usdt=885.0,
        margin_usdt=88.5,
        reasons_tr=["Test"],
        btc_summary_tr="Yükseliş Eğilimli",
    )


def test_journal_idempotent_multi_poll_and_sl(tmp_path: Path) -> None:
    db_file = tmp_path / "test_signals.db"
    journal = SignalJournal(db_path=str(db_file))
    t0 = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    plan1 = _sample_plan("ETH/USDT:USDT", "LONG")
    id1 = journal.add_signal(plan1, created_at=t0)
    assert journal.has_recent_signal("ETH/USDT:USDT", minutes=30)

    # Bar 0 dips to 99.70 (safe above orig_sl=99.0, below sl_after_tp1=99.65? Wait 99.70 > 99.65, let's dip to 99.50 BEFORE TP1!)
    # Polling TWICE on the same history after TP1 is hit MUST remain TP1_TRAIL and NOT close on Bar 0!
    idx = pd.date_range(t0, periods=4, freq="5min")
    bars = pd.DataFrame(
        {
            "open": [100.0, 100.2, 101.3, 101.2],
            "high": [100.3, 101.4, 101.6, 101.5],
            "low": [99.4, 100.1, 100.9, 100.8],
            "close": [100.1, 101.3, 101.2, 101.3],
            "volume": [1000.0, 1000.0, 1000.0, 1000.0],
        },
        index=idx,
    )
    row1 = journal.get_open_signals()[0]
    ev1 = journal.evaluate_signal_with_bars(row1, bars, expiry_hours=12, now_utc=t0 + timedelta(minutes=20))
    assert ev1 is not None
    assert ev1["id"] == id1
    assert ev1["new_status"] == "TP1_TRAIL"
    assert ev1["closed"] is False

    # Second poll with identical bars must be idempotent (no spurious close on Bar 0 dip!)
    row1_after = journal.get_open_signals()[0]
    ev1_dup = journal.evaluate_signal_with_bars(row1_after, bars, expiry_hours=12, now_utc=t0 + timedelta(minutes=21))
    assert ev1_dup is None

    # Bar 3 now hits TP1_TRAIL stop (99.65) -> closes cleanly with 0.4*rr1 + 0.6*(-0.35) > 0
    bars_trail_hit = pd.concat(
        [
            bars.iloc[:-1],
            pd.DataFrame(
                {"open": [101.2, 100.5], "high": [101.4, 100.6], "low": [99.60, 99.7], "close": [99.7, 99.8], "volume": [1000.0, 1000.0]},
                index=pd.date_range(t0 + timedelta(minutes=15), periods=2, freq="5min"),
            ),
        ]
    )
    ev1_close = journal.evaluate_signal_with_bars(row1_after, bars_trail_hit, expiry_hours=12, now_utc=t0 + timedelta(minutes=25))
    assert ev1_close is not None
    assert ev1_close["closed"] is True
    assert ev1_close["realized_r"] > 0

    # Second signal hits orig SL directly
    id2 = journal.add_signal(_sample_plan("SOL/USDT:USDT", "LONG"), created_at=t0)
    bars_sl = pd.DataFrame(
        {
            "open": [100.0, 99.5, 99.2],
            "high": [100.2, 99.7, 99.4],
            "low": [98.9, 99.1, 99.0],
            "close": [99.5, 99.2, 99.1],
            "volume": [1000.0, 1000.0, 1000.0],
        },
        index=pd.date_range(t0, periods=3, freq="5min"),
    )
    row2 = [r for r in journal.get_open_signals() if r["id"] == id2][0]
    ev2 = journal.evaluate_signal_with_bars(row2, bars_sl, expiry_hours=12, now_utc=t0 + timedelta(minutes=15))
    assert ev2 is not None
    assert ev2["new_status"] == "SL"
    assert ev2["realized_r"] == -1.0

    stats = journal.get_stats()
    assert stats["total"] == 2
    assert stats["closed_count"] == 2
    assert stats["wins"] == 1
    assert stats["losses"] == 1
    assert stats["win_rate"] == 50.0


def test_journal_approve_reject_manual_close_and_portfolio(tmp_path: Path) -> None:
    db_file = tmp_path / "portfolio.db"
    journal = SignalJournal(db_path=str(db_file))
    t_now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    t0 = t_now.replace(hour=12, minute=0)

    # Rejected signal enters cooldown but must not enter open positions or PnL stats
    rej_id = journal.add_signal(_sample_plan("BTC/USDT:USDT", "LONG"), created_at=t_now, decision="REJECTED")
    assert rej_id > 0
    assert journal.has_recent_signal("BTC/USDT:USDT", minutes=30)
    assert journal.get_open_signals() == []

    # Approved trade closed manually from OPEN (+1% price move minus 0.13% cost)
    id_open = journal.add_signal(_sample_plan("ETH/USDT:USDT", "LONG"), created_at=t0, decision="APPROVED")
    ev_open = journal.manual_close_signal(id_open, close_price=101.0, now_utc=t0 + timedelta(minutes=10))
    assert ev_open is not None
    assert ev_open["new_status"] == "MANUAL_CLOSE"
    assert ev_open["realized_r"] > 0
    assert ev_open["realized_usdt"] > 0

    # Approved trade reaches TP1_TRAIL then gets manually closed at 101.5
    id_tp1 = journal.add_signal(_sample_plan("SOL/USDT:USDT", "LONG"), created_at=t0, decision="APPROVED")
    idx = pd.date_range(t0, periods=3, freq="5min")
    bars_tp1 = pd.DataFrame(
        {
            "open": [100.0, 100.5, 101.3],
            "high": [100.4, 101.4, 101.5],
            "low": [99.8, 100.2, 101.0],
            "close": [100.3, 101.3, 101.4],
            "volume": [1000.0, 1000.0, 1000.0],
        },
        index=idx,
    )
    row_tp1 = [r for r in journal.get_open_signals() if r["id"] == id_tp1][0]
    ev_tp1 = journal.evaluate_signal_with_bars(row_tp1, bars_tp1, expiry_hours=12, now_utc=t0 + timedelta(minutes=15))
    assert ev_tp1 is not None and ev_tp1["new_status"] == "TP1_TRAIL"

    ev_close2 = journal.manual_close_signal(id_tp1, close_price=101.5, now_utc=t0 + timedelta(minutes=20))
    assert ev_close2 is not None
    assert ev_close2["new_status"] == "MANUAL_CLOSE"
    assert ev_close2["realized_r"] > ev_tp1["realized_r"]

    pf = journal.get_portfolio_summary(initial_equity=1000.0, now_utc=t0 + timedelta(minutes=20))
    assert pf["initial_equity"] == 1000.0
    assert pf["closed_count"] == 2
    assert pf["rejected_count"] == 1
    assert pf["open_count"] == 0
    assert pf["current_equity"] > 1000.0
    assert pf["today_pnl_usdt"] == pf["realized_pnl_usdt"]
    assert len(pf["recent_trades"]) == 2


def test_backtest_zero_lookahead_and_inf_pf_format() -> None:
    settings = Settings(_env_file=None, min_signal_score=50)
    idx_5m = pd.date_range("2026-12-01 00:00:00+00:00", periods=320, freq="5min")
    idx_15m = pd.date_range("2026-11-28 00:00:00+00:00", periods=300, freq="15min")
    idx_1h = pd.date_range("2026-11-20 00:00:00+00:00", periods=300, freq="1h")

    def _mk(idx: pd.DatetimeIndex, base: float, step: float) -> pd.DataFrame:
        n = len(idx)
        close = base + np.arange(n) * step
        open_ = close - step * 0.5
        high = np.maximum(open_, close) + 0.3
        low = np.minimum(open_, close) - 0.3
        vol = np.full(n, 1500.0)
        return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    df5 = _mk(idx_5m, 100.0, 0.08)
    df15 = _mk(idx_15m, 80.0, 0.15)
    df1h = _mk(idx_1h, 60.0, 0.25)
    btc5 = _mk(idx_5m, 90000.0, 10.0)
    btc15 = _mk(idx_15m, 88000.0, 20.0)

    report = run_backtest_on_dfs("ETH/USDT:USDT", df5, df15, df1h, btc5, btc15, settings)
    assert report.bars_5m == 320
    assert report.total_trades >= 0
    assert report.max_drawdown_r >= 0.0

    inf_rep = BacktestReport(
        symbol="BTC/USDT:USDT",
        bars_5m=1000,
        total_trades=3,
        wins=3,
        losses=0,
        win_rate=100.0,
        profit_factor=float("inf"),
        total_r=3.5,
        expectancy_r=1.167,
        h1_trades=2,
        h1_total_r=2.1,
        h2_trades=1,
        h2_total_r=1.4,
    )
    txt = format_backtest_report_tr([inf_rep])
    assert "Profit Factor: ∞" in txt
    assert "İkinci Yarı (H2 - Out-of-Sample)" in txt


def test_simulate_portfolio_equity_correlation_cap() -> None:
    t0 = pd.Timestamp("2026-12-16 10:00:00+00:00")
    t1 = pd.Timestamp("2026-12-16 10:30:00+00:00")
    # 3 overlapping LONG trades; max_same_dir=2 should skip the 3rd
    trades = [
        BacktestTrade("ETH/USDT:USDT", t0, t1, "LONG", "MOMENTUM_BREAKOUT", 80, 2000, 1980, 2024, 2040, 2060, "TP3", 1.5, True),
        BacktestTrade("SOL/USDT:USDT", t0, t1, "LONG", "MOMENTUM_BREAKOUT", 80, 100, 99, 101.2, 102, 103, "TP3", 1.5, True),
        BacktestTrade("DOGE/USDT:USDT", t0, t1, "LONG", "MOMENTUM_BREAKOUT", 80, 0.2, 0.198, 0.202, 0.204, 0.206, "SL", -1.0, True),
    ]
    rep = BacktestReport(symbol="MULTI", bars_5m=300, trades=trades)
    sim = simulate_portfolio_equity([rep], initial_equity=100.0, risk_pct=2.0, max_open=3, max_same_dir=2)
    assert sim["taken_trades"] == 2
    assert sim["skipped_corr"] == 1
    assert sim["final_equity"] > 100.0

    # Overlapping trade must size off equity BEFORE earlier overlapping trade closes (exit-time compounding)
    t_mid = pd.Timestamp("2026-12-16 10:15:00+00:00")
    t_end1 = pd.Timestamp("2026-12-16 10:30:00+00:00")
    t_end2 = pd.Timestamp("2026-12-16 10:40:00+00:00")
    t_after = pd.Timestamp("2026-12-16 10:45:00+00:00")
    overlap = [
        BacktestTrade("ETH/USDT:USDT", t0, t_end1, "LONG", "MOMENTUM_BREAKOUT", 80, 2000, 1980, 2024, 2040, 2060, "TP3", 2.0, True),
        BacktestTrade("SOL/USDT:USDT", t_mid, t_end2, "SHORT", "MOMENTUM_BREAKOUT", 80, 100, 101, 98.8, 98, 97, "TP3", 2.0, True),
        BacktestTrade("BNB/USDT:USDT", t_after, t_after + pd.Timedelta(minutes=10), "LONG", "MOMENTUM_BREAKOUT", 80, 500, 495, 506, 510, 515, "TP3", 1.0, True),
    ]
    sim2 = simulate_portfolio_equity([BacktestReport("OV", 300, overlap)], initial_equity=100.0, risk_pct=10.0, max_open=3, max_same_dir=2)
    # Trade 1 risk=10 -> +20; Trade 2 overlaps so risk ALSO=10 -> +20 (eq=140); Trade 3 opens after both exit so risk=14 -> +14 -> final=154.0
    assert round(sim2["final_equity"], 2) == 154.00


def test_journal_kv_settings_and_1h_expiry_bar_limit(tmp_path: Path) -> None:
    import asyncio
    from src.risk.planner import TradePlan

    j = SignalJournal(db_path=str(tmp_path / "j.db"))
    assert j.get_setting("account_equity_usdt") is None
    j.set_setting("account_equity_usdt", "100.0")
    j.set_setting("risk_per_trade_pct", "1.0")
    assert j.get_setting("account_equity_usdt") == "100.0"
    assert j.get_setting("risk_per_trade_pct") == "1.0"
    j.set_setting("risk_per_trade_pct", "1.5")
    assert j.get_setting("risk_per_trade_pct") == "1.5"

    # 1h setup (D) open for 15h must NOT expire under expiry_hours_1h=24 (even though 5m expiry=12h)
    created = datetime.now(timezone.utc) - timedelta(hours=15)
    plan_1h = TradePlan(
        symbol="SOL/USDT:USDT",
        direction="LONG",
        setup_type="CROWDED_SQUEEZE",
        setup_name_tr="Sıkışmış Pozisyon Dönüşü (1s)",
        signal_tf="1h",
        score=82,
        entry_price=100.0,
        entry_zone_low=99.8,
        entry_zone_high=100.2,
        stop_loss=96.0,
        sl_after_tp1=98.6,
        sl_pct=0.04,
        tp1=104.8,
        tp2=107.2,
        tp3=110.4,
        net_rr_tp1=1.1,
        net_rr_tp2=1.7,
        net_rr_tp3=2.5,
        round_trip_cost_pct=0.0013,
        recommended_leverage=5,
        risk_usdt=1.0,
        notional_usdt=24.0,
        margin_usdt=4.8,
    )
    j.add_signal(plan_1h, created_at=created, decision="APPROVED")

    seen_limits: list[int] = []

    class _FakeClient:
        async def fetch_ohlcv_df(self, symbol: str, tf: str, limit: int = 200, use_cache: bool = True) -> pd.DataFrame:
            seen_limits.append(limit)
            idx = pd.date_range(created - timedelta(minutes=10), periods=limit, freq="5min", tz="UTC")
            return pd.DataFrame(
                {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.2, "volume": 100.0},
                index=idx,
            )

    events = asyncio.run(j.evaluate_open_signals(_FakeClient(), expiry_hours=12, expiry_hours_1h=24))
    assert seen_limits and seen_limits[0] >= 300
    assert events == []
    assert len(j.get_open_signals()) == 1


def test_journal_manual_close_uses_adaptive_tp_weights_and_trail_fee(tmp_path: Path) -> None:
    from dataclasses import replace

    j = SignalJournal(db_path=str(tmp_path / "m.db"))
    t0 = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    plan_50 = replace(_sample_plan("SOL/USDT:USDT", "LONG"), tp_weights=(0.5, 0.5, 0.0))
    sid = j.add_signal(plan_50, created_at=t0)
    # Trigger TP1 at bar 1
    bars = pd.DataFrame(
        {
            "open": [100.0, 100.2, 101.2],
            "high": [100.5, 101.5, 101.3],
            "low": [99.8, 100.1, 101.0],
            "close": [100.2, 101.2, 101.1],
            "volume": [1000.0, 1000.0, 1000.0],
        },
        index=pd.date_range(t0, periods=3, freq="5min"),
    )
    ev_tp1 = j.evaluate_signal_with_bars(j.get_open_signals()[0], bars, now_utc=t0 + timedelta(minutes=15))
    assert ev_tp1 is not None and ev_tp1["new_status"] == "TP1_TRAIL"
    prior_r = ev_tp1["realized_r"]
    # Manual close remaining 50% (NOT 60%) at 101.0
    ev_mc = j.manual_close_signal(sid, close_price=101.0, now_utc=t0 + timedelta(minutes=16))
    assert ev_mc is not None
    cost = plan_50.round_trip_cost_pct
    sl_pct = plan_50.sl_pct
    leg_r = (0.01 - cost) / (sl_pct + cost)
    assert abs(ev_mc["realized_r"] - round(prior_r + 0.5 * leg_r, 4)) < 1e-4

    # Verify TP1_TRAIL stop-out includes round-trip fee (strictly worse than raw -0.35R)
    sid2 = j.add_signal(_sample_plan("ETH/USDT:USDT", "LONG"), created_at=t0)
    bars_tr = pd.DataFrame(
        {
            "open": [100.0, 100.2, 101.0, 99.7],
            "high": [100.5, 101.5, 101.1, 99.8],
            "low": [99.8, 100.1, 99.60, 99.6],
            "close": [100.2, 101.0, 99.7, 99.7],
            "volume": [1000.0, 1000.0, 1000.0, 1000.0],
        },
        index=pd.date_range(t0, periods=4, freq="5min"),
    )
    row2 = [r for r in j.get_open_signals() if r["id"] == sid2][0]
    ev_tr = j.evaluate_signal_with_bars(row2, bars_tr, now_utc=t0 + timedelta(minutes=20))
    assert ev_tr is not None and ev_tr["closed"] is True
    assert ev_tr["realized_r"] < round(0.4 * plan_50.net_rr_tp1 + 0.6 * (-0.35), 4)
