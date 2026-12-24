from __future__ import annotations

import ast
import asyncio
import logging
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.bot.telegram_app import ScalpTelegramBot
from src.config import Settings
from src.exchange.binance_client import BinanceFuturesClient
from src.exchange.demo_executor import (
    ALLOWED_DEMO_HOST,
    ALLOWED_LIVE_HOST,
    BinanceDemoExecutor,
)
from src.main import configure_logging
from src.risk.planner import TradePlan
from src.storage.journal import SignalJournal

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_plan(
    symbol: str = "SOL/USDT:USDT",
    direction: str = "LONG",
    entry: float = 100.0,
    sl: float = 98.0,
    tp: float = 104.0,
    notional: float = 50.0,
    leverage: int = 10,
) -> TradePlan:
    return TradePlan(
        symbol=symbol,
        direction=direction,  # type: ignore[arg-type]
        setup_type="ASIA_RANGE_BO",
        setup_name_tr="1s Asya Kırılımı",
        signal_tf="1h",
        score=88,
        entry_price=entry,
        entry_zone_low=entry * 0.998,
        entry_zone_high=entry * 1.002,
        stop_loss=sl,
        sl_after_tp1=entry,
        sl_pct=abs(entry - sl) / entry,
        tp1=tp,
        tp2=0.0,
        tp3=0.0,
        net_rr_tp1=2.0,
        net_rr_tp2=2.0,
        net_rr_tp3=2.0,
        round_trip_cost_pct=0.0013,
        recommended_leverage=leverage,
        risk_usdt=1.0,
        notional_usdt=notional,
        margin_usdt=notional / max(1, leverage),
        quantity_coin=notional / entry,
        tp_weights=(1.0, 0.0, 0.0),
        signal_bar_ts="2026-12-24T12:00:00+00:00",
    )


class _StatefulLiveExchange:
    """Faithful stateful exchange stub recording every mutating call for strict zero-side-effect assertions."""

    def __init__(
        self,
        *,
        host: str = ALLOWED_LIVE_HOST,
        mark_price: float = 100.0,
        free_usdt: float = 100.0,
        total_usdt: float = 100.0,
        dual_side: bool = False,
        dual_error: Exception | None = None,
        multi_assets: bool = False,
        multi_error: Exception | None = None,
        reject_sl: bool = False,
    ) -> None:
        self.urls: dict[str, Any] = {"api": {"fapiPrivate": f"https://{host}/fapi/v1"}}
        self.mark_price = mark_price
        self.free_usdt = free_usdt
        self.total_usdt = total_usdt
        self.dual_side = dual_side
        self.dual_error = dual_error
        self.multi_assets = multi_assets
        self.multi_error = multi_error
        self.reject_sl = reject_sl
        self.markets: dict[str, Any] = {
            "SOL/USDT:USDT": {
                "id": "SOLUSDT",
                "symbol": "SOL/USDT:USDT",
                "active": True,
                "swap": True,
                "quote": "USDT",
                "settle": "USDT",
                "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.01}},
            }
        }
        self.orders_created: list[dict[str, Any]] = []
        self.leverage_calls: list[tuple[int, str]] = []
        self.margin_mode_calls: list[tuple[str, str]] = []
        self.position_mode_calls: list[bool] = []
        self.cancelled_symbols: list[str] = []
        self._oid = 100

    async def load_markets(self) -> dict[str, Any]:
        return self.markets

    async def fetch_balance(self) -> dict[str, Any]:
        return {"USDT": {"total": self.total_usdt, "free": self.free_usdt}}

    async def fapiPrivateGetPositionSideDual(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.dual_error is not None:
            raise self.dual_error
        return {"dualSidePosition": self.dual_side}

    async def fapiPrivateGetMultiAssetsMargin(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.multi_error is not None:
            raise self.multi_error
        return {"multiAssetsMargin": self.multi_assets}

    async def set_position_mode(self, hedged: bool) -> None:
        self.position_mode_calls.append(bool(hedged))
        # Simulate exchange refusing to switch while open positions exist if dual_side stays True

    async def fetch_positions(self, symbols: list[str] | None = None) -> list[dict[str, Any]]:
        return []

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        return {"last": self.mark_price, "info": {"markPrice": str(self.mark_price)}}

    async def set_margin_mode(self, mode: str, symbol: str) -> None:
        self.margin_mode_calls.append((mode, symbol))

    async def set_leverage(self, leverage: int, symbol: str) -> None:
        self.leverage_calls.append((int(leverage), symbol))

    async def cancel_all_orders(self, symbol: str, params: dict[str, Any] | None = None) -> list[Any]:
        self.cancelled_symbols.append(symbol)
        return []

    async def fetch_open_orders(self, symbol: str | None = None, params: dict[str, Any] | None = None) -> list[Any]:
        return []

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.reject_sl and order_type == "STOP_MARKET":
            raise RuntimeError("SL rejected by exchange")
        self._oid += 1
        rec = {
            "id": str(self._oid),
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "filled": amount,
            "average": self.mark_price,
            "price": self.mark_price,
            "params": dict(params or {}),
        }
        self.orders_created.append(rec)
        return rec

    def amount_to_precision(self, symbol: str, qty: float) -> str:
        return f"{qty:.3f}"

    def price_to_precision(self, symbol: str, px: float) -> str:
        return f"{px:.4f}"

    async def close(self) -> None:
        return None


def _make_fake_update(user_id: int | None, chat_id: int = 999) -> tuple[Any, list[str]]:
    replies: list[str] = []

    async def _reply_text(text: str, **kwargs: Any) -> Any:
        replies.append(text)
        return SimpleNamespace(chat_id=chat_id, message_id=len(replies))

    msg = SimpleNamespace(chat_id=chat_id, message_id=1, reply_text=_reply_text)
    user = None if user_id is None else SimpleNamespace(id=user_id)
    chat = SimpleNamespace(id=chat_id)
    upd = SimpleNamespace(
        effective_user=user,
        effective_chat=chat,
        effective_message=msg,
        callback_query=None,
    )
    return upd, replies


# ---------------------------------------------------------------------------
# 1. Fail-closed Telegram Authorization (Fix #4)
# ---------------------------------------------------------------------------


def test_auth_fail_closed_when_allowlist_empty_or_unauthorized(tmp_path: Path) -> None:
    """Empty TELEGRAM_ALLOWED_USER_IDS MUST reject every user and never mutate state."""
    s_empty = Settings(
        _env_file=None,
        db_path=str(tmp_path / "empty_auth.db"),
        telegram_allowed_user_ids="",
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
    )
    bot = ScalpTelegramBot(s_empty)
    try:
        for uid in (12345, 0, -1, None):
            upd, replies = _make_fake_update(uid, chat_id=500)
            assert bot._is_authorized(upd) is False
            ok = asyncio.run(bot._guard(upd))
            assert ok is False
            assert replies and "yetkiniz yok" in replies[-1].lower()
            assert 500 not in bot._known_chats

        # Unauthorized caller attempting /risk MUST NOT mutate settings or DB
        upd_attack, _ = _make_fake_update(12345, chat_id=501)
        ctx = SimpleNamespace(args=["9999", "9.0"])
        asyncio.run(bot.cmd_risk(upd_attack, ctx))
        assert bot.settings.account_equity_usdt == 100.0
        assert bot.settings.risk_per_trade_pct == 1.0
        assert bot.journal.get_setting("account_equity_usdt") is None

        # Non-empty allowlist accepts ONLY listed IDs
        s_strict = Settings(
            _env_file=None,
            db_path=str(tmp_path / "strict_auth.db"),
            telegram_allowed_user_ids="111,222",
        )
        bot2 = ScalpTelegramBot(s_strict)
        try:
            u_ok, _ = _make_fake_update(111)
            u_ok2, _ = _make_fake_update(222)
            u_bad, _ = _make_fake_update(112)
            u_none, _ = _make_fake_update(None)
            assert bot2._is_authorized(u_ok) is True
            assert bot2._is_authorized(u_ok2) is True
            assert bot2._is_authorized(u_bad) is False
            assert bot2._is_authorized(u_none) is False
        finally:
            asyncio.run(bot2.demo.close())
            asyncio.run(bot2.client.close())
    finally:
        asyncio.run(bot.demo.close())
        asyncio.run(bot.client.close())


# ---------------------------------------------------------------------------
# 2. Live Pre-Connect Fail-Closed Gate + Hedge / Multi-Asset Rejection (Fix #1)
# ---------------------------------------------------------------------------


def test_live_fail_closed_before_connect_and_after_mode_rejections(tmp_path: Path) -> None:
    """Live orders & _demo_ready MUST stay hard-blocked until One-Way + Single-Asset connect() succeeds."""
    s_live = Settings(
        _env_file=None,
        trading_env="live",
        live_trading_enabled=True,
        binance_live_api_key="LIVE_KEY_TEST",
        binance_live_api_secret="LIVE_SEC_TEST",
        telegram_allowed_user_ids="777",
        demo_execution_mode="auto",
        live_db_path=str(tmp_path / "live_gate.db"),
        max_leverage=15,
    )
    bot = ScalpTelegramBot(s_live)
    try:
        # Before connect(): _demo_ready MUST be False even with valid keys & live_confirmed=True
        assert bot.demo.is_live is True
        assert bot.demo.is_live_confirmed is True
        assert bot.demo.is_connected is False
        assert bot._demo_ready(require_auto=False) is False
        assert bot._demo_ready(require_auto=True) is False
        assert "Kilitli" in bot._demo_status_label()

        # Case A: Hedge Mode active -> connect fails -> open_plan MUST stay blocked with 0 side effects
        ex_hedge = _StatefulLiveExchange(dual_side=True, multi_assets=False, free_usdt=200.0)
        asyncio.run(bot.demo.close())
        bot.demo.exchange = ex_hedge  # type: ignore[assignment]
        ok_h, msg_h = asyncio.run(bot.demo.connect())
        assert ok_h is False and "hedge" in msg_h.lower()
        assert bot.demo.is_connected is False
        assert bot._demo_ready() is False
        res_h = asyncio.run(bot.demo.open_plan(_make_plan()))
        assert res_h.ok is False and ex_hedge.orders_created == [] and ex_hedge.leverage_calls == []

        # Case B: Position-mode endpoint raises network error -> MUST fail closed on live
        ex_err = _StatefulLiveExchange(dual_error=RuntimeError("timeout"), free_usdt=200.0)
        bot.demo.exchange = ex_err  # type: ignore[assignment]
        ok_e, msg_e = asyncio.run(bot.demo.connect())
        assert ok_e is False and "one-way" in msg_e.lower()
        assert bot.demo.is_connected is False
        res_e = asyncio.run(bot.demo.open_plan(_make_plan()))
        assert res_e.ok is False and ex_err.orders_created == []

        # Case C: Multi-Asset Mode active -> connect fails -> open_plan MUST stay blocked
        ex_ma = _StatefulLiveExchange(dual_side=False, multi_assets=True, free_usdt=200.0)
        bot.demo.exchange = ex_ma  # type: ignore[assignment]
        ok_m, msg_m = asyncio.run(bot.demo.connect())
        assert ok_m is False and "multi-asset" in msg_m.lower()
        assert bot.demo.is_connected is False
        res_m = asyncio.run(bot.demo.open_plan(_make_plan()))
        assert res_m.ok is False and ex_ma.orders_created == []

        # Case D: Clean One-Way + Single-Asset -> connect succeeds -> _demo_ready becomes True -> order executes
        ex_ok = _StatefulLiveExchange(dual_side=False, multi_assets=False, free_usdt=100.0)
        bot.demo.exchange = ex_ok  # type: ignore[assignment]
        ok_c, _ = asyncio.run(bot.demo.connect())
        assert ok_c is True and bot.demo.is_connected is True
        assert bot._demo_ready(require_auto=True) is True
        res_ok = asyncio.run(bot.demo.open_plan(_make_plan(notional=50.0, leverage=10)))
        assert res_ok.ok is True and res_ok.receipt is not None
        assert len(ex_ok.orders_created) >= 2  # entry + SL (+ TP)
    finally:
        asyncio.run(bot.demo.close())
        asyncio.run(bot.client.close())


def test_live_double_lock_and_host_spoof_defense() -> None:
    """LIVE_TRADING_ENABLED=False and any spoofed/mismatched host MUST fail closed unconditionally."""
    # Unconfirmed live executor: even if _connected were forcibly set True, _assert_demo_only blocks it
    ex_unconf = BinanceDemoExecutor(
        "k", "s", allowed_user_ids={1}, is_live=True, live_confirmed=False
    )
    asyncio.run(ex_unconf.close())
    fake_live = _StatefulLiveExchange(host=ALLOWED_LIVE_HOST, free_usdt=500.0)
    ex_unconf.exchange = fake_live  # type: ignore[assignment]
    ex_unconf._connected = True
    r_unconf = asyncio.run(ex_unconf.open_plan(_make_plan()))
    assert r_unconf.ok is False and "LIVE_TRADING_ENABLED" in r_unconf.error_tr
    assert fake_live.orders_created == []

    # Host spoofing attacks (subdomain suffix, wrong env host, attacker domain)
    for is_live, spoof_host in [
        (True, ALLOWED_DEMO_HOST),
        (True, f"{ALLOWED_LIVE_HOST}.attacker.tld"),
        (True, "evil.example.com"),
        (False, ALLOWED_LIVE_HOST),
        (False, f"{ALLOWED_DEMO_HOST}.attacker.tld"),
    ]:
        ex = BinanceDemoExecutor(
            "TEST_API_KEY_1234",
            "TEST_API_SEC_5678",
            allowed_user_ids={1},
            is_live=is_live,
            live_confirmed=is_live,
        )
        asyncio.run(ex.close())
        spoof_ex = _StatefulLiveExchange(host=spoof_host, free_usdt=500.0)
        ex.exchange = spoof_ex  # type: ignore[assignment]
        ex._connected = True
        ok_c, msg_c = asyncio.run(ex.connect())
        assert ok_c is False and "güvenlik kilidi" in msg_c.lower()
        res = asyncio.run(ex.open_plan(_make_plan()))
        assert res.ok is False and "güvenlik kilidi" in res.error_tr.lower()
        assert spoof_ex.orders_created == []


def test_live_emergency_flatten_and_deviation_and_zero_notional_guards() -> None:
    """Live open_plan MUST reject <=0 notional & excessive price deviation with 0 orders, and emergency-flatten if SL fails."""
    ex = BinanceDemoExecutor(
        "TEST_API_KEY_1234",
        "TEST_API_SEC_5678",
        allowed_user_ids={1},
        is_live=True,
        live_confirmed=True,
        max_price_deviation_pct=0.005,
        max_notional_usdt=200.0,
        min_free_usdt=30.0,
        max_leverage=10,
    )
    asyncio.run(ex.close())
    fake_dev = _StatefulLiveExchange(mark_price=102.0, free_usdt=100.0)  # 2% away from entry=100
    ex.exchange = fake_dev  # type: ignore[assignment]
    ok_c, _ = asyncio.run(ex.connect())
    assert ok_c is True

    # Zero / negative notional rejected with zero exchange calls
    for bad_not in (0.0, -50.0, 200.01):
        r_bad = asyncio.run(ex.open_plan(_make_plan(notional=bad_not)))
        assert r_bad.ok is False and fake_dev.orders_created == []

    # Price deviation > 0.5% rejected with zero orders
    r_dev = asyncio.run(ex.open_plan(_make_plan(entry=100.0, notional=50.0)))
    assert r_dev.ok is False and "sapma" in r_dev.error_tr.lower() and fake_dev.orders_created == []

    # Mandatory SL failure MUST trigger immediate reduceOnly market emergency flatten
    fake_sl_fail = _StatefulLiveExchange(mark_price=100.0, free_usdt=100.0, reject_sl=True)
    ex.exchange = fake_sl_fail  # type: ignore[assignment]
    asyncio.run(ex.connect())
    r_emg = asyncio.run(ex.open_plan(_make_plan(entry=100.0, sl=98.0, tp=104.0, notional=50.0)))
    assert r_emg.ok is False and r_emg.emergency_closed is True
    assert len(fake_sl_fail.orders_created) == 2
    assert fake_sl_fail.orders_created[0]["side"] == "buy"
    assert fake_sl_fail.orders_created[1]["side"] == "sell"
    assert fake_sl_fail.orders_created[1]["params"].get("reduceOnly") is True


# ---------------------------------------------------------------------------
# 3. Post-Margin Reserve Floor Exact Boundary + Leverage Clamp Interaction (Fix #2 & #5)
# ---------------------------------------------------------------------------


def test_live_post_margin_reserve_exact_boundary_and_leverage_clamp() -> None:
    """Post-entry free balance (free_usdt - est_margin) MUST stay >= min_free_usdt using CLAMPED leverage."""
    ex = BinanceDemoExecutor(
        "k",
        "s",
        allowed_user_ids={1},
        is_live=True,
        live_confirmed=True,
        max_notional_usdt=200.0,
        min_free_usdt=30.0,
        max_leverage=10,
    )
    asyncio.run(ex.close())

    # Notional=$50, plan requests bogus 125x -> clamped to 10x -> real est_margin = $5.00
    # free_usdt = $34.99 -> post_free = $29.99 < $30.00 -> MUST REJECT with ZERO exchange mutations!
    fake_low = _StatefulLiveExchange(free_usdt=34.99, total_usdt=100.0)
    ex.exchange = fake_low  # type: ignore[assignment]
    ok_c, _ = asyncio.run(ex.connect())
    assert ok_c is True

    malicious_plan = _make_plan(notional=50.0, leverage=125)
    r_rej = asyncio.run(ex.open_plan(malicious_plan))
    assert r_rej.ok is False and "tampon" in r_rej.error_tr.lower()
    assert fake_low.orders_created == []
    assert fake_low.leverage_calls == []
    assert fake_low.margin_mode_calls == []

    # Exact boundary: free_usdt = $35.00 -> post_free = $35.00 - $5.00 = $30.00 >= $30.00 -> MUST SUCCEED
    # AND set_leverage + receipt.leverage MUST be clamped strictly to 10 (never 125)!
    fake_exact = _StatefulLiveExchange(free_usdt=35.00, total_usdt=100.0)
    ex.exchange = fake_exact  # type: ignore[assignment]
    ok_c2, _ = asyncio.run(ex.connect())
    assert ok_c2 is True

    r_ok = asyncio.run(ex.open_plan(malicious_plan))
    assert r_ok.ok is True and r_ok.receipt is not None
    assert fake_exact.leverage_calls == [(10, "SOL/USDT:USDT")]
    assert r_ok.receipt.leverage == 10

    # Zero / negative leverage in plan MUST clamp safely to 1x
    fake_min = _StatefulLiveExchange(free_usdt=100.0, total_usdt=100.0)
    ex.exchange = fake_min  # type: ignore[assignment]
    asyncio.run(ex.connect())
    r_min = asyncio.run(ex.open_plan(_make_plan(notional=20.0, leverage=0)))
    assert r_min.ok is True and r_min.receipt is not None
    assert fake_min.leverage_calls == [(1, "SOL/USDT:USDT")]
    assert r_min.receipt.leverage == 1


# ---------------------------------------------------------------------------
# 4. SQLite DB Permissions Strictly 0600 / 0700 (Fix #3)
# ---------------------------------------------------------------------------


def test_signal_journal_enforces_owner_only_permissions(tmp_path: Path) -> None:
    """Even under permissive umask 0022, SignalJournal MUST lock dir to 0700 and DB file to 0600."""
    old_umask = os.umask(0o022)
    try:
        db_dir = tmp_path / "sec_live_dir"
        db_file = db_dir / "live_signals.db"
        _ = SignalJournal(str(db_file))
        assert db_file.exists()
        assert stat.S_IMODE(db_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(db_dir.stat().st_mode) == 0o700
    finally:
        os.umask(old_umask)


# ---------------------------------------------------------------------------
# 5. Live /risk Hard Bounds & Tampered Persisted State Defense (Fix #5)
# ---------------------------------------------------------------------------


def test_live_cmd_risk_hard_bounds_and_persisted_clamp(tmp_path: Path) -> None:
    """Live /risk MUST reject >3% risk, <$10 or >$10k equity, NaN/Inf, and sync min_free_usdt on valid updates."""
    db_path = tmp_path / "live_risk.db"
    s_live = Settings(
        _env_file=None,
        trading_env="live",
        live_trading_enabled=True,
        binance_live_api_key="k",
        binance_live_api_secret="s",
        telegram_allowed_user_ids="777",
        live_db_path=str(db_path),
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        margin_reserve_pct=0.30,
    )
    bot = ScalpTelegramBot(s_live)
    try:
        invalid_pairs = [
            ("100", "3.01"),
            ("100", "10.0"),
            ("100", "0.05"),
            ("9.99", "1.0"),
            ("10000.01", "1.0"),
            ("-100", "1.0"),
            ("nan", "1.0"),
            ("inf", "1.0"),
            ("100", "nan"),
        ]
        for eq_s, rk_s in invalid_pairs:
            upd, replies = _make_fake_update(777)
            asyncio.run(bot.cmd_risk(upd, SimpleNamespace(args=[eq_s, rk_s])))
            assert replies and "geçersiz" in replies[-1].lower(), f"Expected rejection for ({eq_s}, {rk_s})"
            assert bot.settings.account_equity_usdt == 100.0
            assert bot.settings.risk_per_trade_pct == 1.0
            assert bot.demo.min_free_usdt == 30.0

        # Valid live update: boundary 3.0% and $200 equity -> persists AND recalculates min_free_usdt = $60.0
        upd_ok, replies_ok = _make_fake_update(777)
        asyncio.run(bot.cmd_risk(upd_ok, SimpleNamespace(args=["200", "3.0"])))
        assert replies_ok and "güncellendi" in replies_ok[-1].lower()
        assert bot.settings.account_equity_usdt == 200.0
        assert bot.settings.risk_per_trade_pct == 3.0
        assert bot.demo.min_free_usdt == 60.0

        # Tamper SQLite directly with dangerous values -> reloading bot MUST refuse out-of-bounds values
        bot.journal.set_setting("account_equity_usdt", "999999")
        bot.journal.set_setting("risk_per_trade_pct", "9.5")
    finally:
        asyncio.run(bot.demo.close())
        asyncio.run(bot.client.close())

    s_reload = Settings(
        _env_file=None,
        trading_env="live",
        live_trading_enabled=True,
        binance_live_api_key="k",
        binance_live_api_secret="s",
        telegram_allowed_user_ids="777",
        live_db_path=str(db_path),
        account_equity_usdt=100.0,
        risk_per_trade_pct=1.0,
        margin_reserve_pct=0.30,
    )
    bot_reloaded = ScalpTelegramBot(s_reload)
    try:
        assert bot_reloaded.settings.account_equity_usdt == 100.0
        assert bot_reloaded.settings.risk_per_trade_pct == 1.0
        assert bot_reloaded.demo.min_free_usdt == 30.0
    finally:
        asyncio.run(bot_reloaded.demo.close())
        asyncio.run(bot_reloaded.client.close())


# ---------------------------------------------------------------------------
# 6. Client HTTP Timeout & Bounded OHLCV Cache (Fix #6)
# ---------------------------------------------------------------------------


def test_binance_client_timeout_and_strict_cache_cap() -> None:
    """BinanceFuturesClient MUST enforce 15s timeout and keep _ohlcv_cache strictly bounded <= 500."""
    client = BinanceFuturesClient(cache_ttl_sec=30)
    try:
        assert client.exchange.timeout == 15000
        now = time.monotonic()
        dummy_df = pd.DataFrame({"close": [1.0]})

        # Insert 100 expired + 600 fresh entries (700 total)
        for i in range(100):
            client._ohlcv_cache[(f"OLD{i}/USDT:USDT", "5m", 100)] = (now - 120.0, dummy_df)
        for i in range(600):
            client._ohlcv_cache[(f"NEW{i}/USDT:USDT", "5m", 100)] = (now - (600 - i) * 0.01, dummy_df)

        client._prune_ohlcv_cache(now)
        assert len(client._ohlcv_cache) == 500
        # Zero expired keys remain, and oldest 100 fresh keys were evicted (keeping NEW100..NEW599)
        assert not any(k[0].startswith("OLD") for k in client._ohlcv_cache)
        assert ("NEW599/USDT:USDT", "5m", 100) in client._ohlcv_cache
        assert ("NEW0/USDT:USDT", "5m", 100) not in client._ohlcv_cache
    finally:
        asyncio.run(client.close())


# ---------------------------------------------------------------------------
# 7. Live UI Labels & Stale RSI Removal (Fix #7)
# ---------------------------------------------------------------------------


def test_live_ui_labels_and_status_reflect_active_config(tmp_path: Path) -> None:
    """Live UI MUST never say Demo on action/kill prompts and /durum MUST NOT show disabled RSI."""
    s_live = Settings(
        _env_file=None,
        trading_env="live",
        live_trading_enabled=True,
        binance_live_api_key="k",
        binance_live_api_secret="s",
        telegram_allowed_user_ids="777",
        live_db_path=str(tmp_path / "ui.db"),
        enable_setup_rsi_hook=False,
    )
    bot = ScalpTelegramBot(s_live)
    try:
        fake_ex = _StatefulLiveExchange(free_usdt=100.0)
        asyncio.run(bot.demo.close())
        bot.demo.exchange = fake_ex  # type: ignore[assignment]
        ok_c, _ = asyncio.run(bot.demo.connect())
        assert ok_c is True

        # Keyboard button MUST say Canlıda Aç, NEVER Demo
        kb = bot._plan_keyboard("abc123", "SOL/USDT:USDT", "1h")
        btn_texts = [b.text for row in kb.inline_keyboard for b in row]
        assert any("Canlıda Aç" in t for t in btn_texts)
        assert not any("Demo" in t for t in btn_texts)

        # /kill confirmation MUST warn about CANLI, NEVER demo
        upd_k, rep_k = _make_fake_update(777)
        asyncio.run(bot.cmd_kill(upd_k, SimpleNamespace(args=[])))
        assert rep_k
        assert "CANLI" in rep_k[-1]
        assert "demo" not in rep_k[-1].lower()

        # /durum MUST NOT falsely list disabled RSI setup and MUST show CANLI
        upd_s, rep_s = _make_fake_update(777)
        asyncio.run(bot.cmd_status(upd_s, SimpleNamespace(args=[])))
        assert rep_s
        status_txt = rep_s[-1]
        assert "CANLI" in status_txt
        assert "Demo Yürütme" not in status_txt
        assert "H:RSI" not in status_txt
        assert "Sıkışma/RSI" not in status_txt
    finally:
        asyncio.run(bot.demo.close())
        asyncio.run(bot.client.close())


# ---------------------------------------------------------------------------
# 8. Credential/Token Redaction & Log Hygiene (Fix #8)
# ---------------------------------------------------------------------------


def test_safe_err_redacts_all_secrets_headers_and_tokens() -> None:
    """safe_err() MUST scrub keys, secrets, HMAC signatures, X-MBX-APIKEY headers, and Telegram bot tokens."""
    secret_key = "BINANCE_REAL_API_KEY_999888"
    secret_val = "BINANCE_REAL_SECRET_777666"
    tg_tok = "1234567890:AAH_FakeTelegramBotTokenSecret1234567890"
    ex = BinanceDemoExecutor(secret_key, secret_val, allowed_user_ids={1})
    try:
        samples = [
            f"POST /fapi/v1/order?symbol=BTCUSDT&signature=abcdef0123456789fedcba&timestamp=1",
            f"Headers={{'X-MBX-APIKEY': '{secret_key}'}} err={secret_val}",
            "X-MBX-APIKEY: HEADER_LEAK_XYZ123 apiKey=QUERY_KEY_ABC999 secret=BODY_SEC_555",
            f"httpx error on https://api.telegram.org/bot{tg_tok}/sendMessage",
        ]
        for raw in samples:
            cleaned = ex.safe_err(RuntimeError(raw))
            for forbidden in (
                secret_key,
                secret_val,
                "abcdef0123456789fedcba",
                "HEADER_LEAK_XYZ123",
                "QUERY_KEY_ABC999",
                "BODY_SEC_555",
                tg_tok,
            ):
                assert forbidden not in cleaned, f"Leaked secret {forbidden!r} in {cleaned!r}"

        configure_logging()
        assert logging.getLogger("httpx").level >= logging.WARNING
        assert logging.getLogger("httpcore").level >= logging.WARNING
    finally:
        asyncio.run(ex.close())


# ---------------------------------------------------------------------------
# 9. Zero-Cheating Repo-Wide Static AST & Runtime Security Invariants
# ---------------------------------------------------------------------------


def test_static_ast_forbids_dangerous_calls_and_enforces_handler_guards() -> None:
    """Verifies across all src/ modules: zero dangerous exec/shell/pickle calls and 100% Telegram handler _guard coverage."""
    src_dir = PROJECT_ROOT / "src"
    py_files = sorted(src_dir.rglob("*.py"))
    assert len(py_files) >= 10

    forbidden_builtins = {"eval", "exec", "compile", "__import__"}
    forbidden_attrs = {
        ("os", "system"),
        ("os", "popen"),
        ("pickle", "load"),
        ("pickle", "loads"),
        ("yaml", "load"),
    }

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"Forbidden subprocess import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"Forbidden subprocess import in {py_file}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_builtins, (
                        f"Forbidden call {node.func.id}() in {py_file}:{node.lineno}"
                    )
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    assert pair not in forbidden_attrs, (
                        f"Forbidden call {pair[0]}.{pair[1]}() in {py_file}:{node.lineno}"
                    )

    # Verify EVERY Telegram handler registered in build_application() executes `await self._guard(update)` as its first check
    tg_file = src_dir / "bot" / "telegram_app.py"
    tg_tree = ast.parse(tg_file.read_text(encoding="utf-8"), filename=str(tg_file))
    bot_cls = next(
        n for n in tg_tree.body if isinstance(n, ast.ClassDef) and n.name == "ScalpTelegramBot"
    )
    methods = {
        n.name: n
        for n in bot_cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    build_app = methods["build_application"]
    registered_handlers: list[str] = []
    for node in ast.walk(build_app):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("CommandHandler", "CallbackQueryHandler", "MessageHandler")
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Attribute)
                    and isinstance(arg.value, ast.Name)
                    and arg.value.id == "self"
                ):
                    registered_handlers.append(arg.attr)

    assert len(registered_handlers) >= 15, "Unexpectedly few registered Telegram handlers"
    for h_name in registered_handlers:
        fn = methods[h_name]
        assert isinstance(fn, ast.AsyncFunctionDef), f"Handler {h_name} must be async"
        # Skip optional docstring to inspect first executable statement
        stmts = fn.body
        idx = 1 if (stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant)) else 0
        first_stmt = stmts[idx]
        assert isinstance(first_stmt, ast.If), f"Handler {h_name} must start with an authorization if-guard"
        # First if-test MUST await self._guard(update) and early-return when unauthorized
        has_guard_await = any(
            isinstance(n, ast.Await)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == "_guard"
            for n in ast.walk(first_stmt.test)
        )
        has_early_return = any(isinstance(n, ast.Return) for n in first_stmt.body)
        assert has_guard_await and has_early_return, (
            f"Handler {h_name} MUST fail-closed via `if not await self._guard(update): return` as its first statement"
        )


def test_runtime_defaults_and_on_disk_secret_permissions() -> None:
    """Enforces safe default Settings, immutable host constants, and owner-only permissions on live runtime files."""
    assert ALLOWED_DEMO_HOST == "demo-fapi.binance.com"
    assert ALLOWED_LIVE_HOST == "fapi.binance.com"

    s_def = Settings(_env_file=None)
    assert s_def.trading_env == "demo"
    assert s_def.live_trading_enabled is False
    assert s_def.is_live_requested is False
    assert s_def.is_live_enabled is False
    assert s_def.effective_db_path == "data/signals.db"
    assert s_def.live_max_notional_usdt <= 200.0
    assert s_def.enable_setup_rsi_hook is False
    assert s_def.max_leverage <= 20

    # Startup permission gate: if .env, data/, or SQLite DBs exist on disk, they MUST NOT be group/world readable
    for rel in (".env", "data", "data/signals.db", "data/live_signals.db"):
        p = PROJECT_ROOT / rel
        if p.exists():
            mode = stat.S_IMODE(p.stat().st_mode)
            assert (mode & 0o077) == 0, (
                f"Güvenlik ihlali: {rel} izinleri çok açık ({oct(mode)}). Owner-only (600/700) zorunlu!"
            )

    # If the user systemd unit exists on this host, verify the mandatory startup test gate & hardening directives remain intact
    unit_path = Path.home() / ".config" / "systemd" / "user" / "futures-scalp-copilot.service"
    if unit_path.exists():
        unit_txt = unit_path.read_text(encoding="utf-8")
        assert "ExecStartPre=" in unit_txt and "pytest" in unit_txt, "Systemd unit missing mandatory ExecStartPre pytest gate"
        assert "UMask=0077" in unit_txt, "Systemd unit missing UMask=0077"
        assert "NoNewPrivileges=true" in unit_txt, "Systemd unit missing NoNewPrivileges=true"
        assert "RestartPreventExitStatus=78" in unit_txt, "Systemd unit missing RestartPreventExitStatus=78"
