from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse

import pytest

from src.exchange.demo_executor import ALLOWED_DEMO_HOST, BinanceDemoExecutor
from src.risk.planner import TradePlan


def _sample_plan(symbol: str = "SOL/USDT:USDT", direction: str = "LONG", notional: float = 100.0) -> TradePlan:
    return TradePlan(
        symbol=symbol,
        direction=direction,  # type: ignore[arg-type]
        setup_type="TREND_PULLBACK",
        setup_name_tr="Test",
        signal_tf="5m",
        score=82,
        entry_price=100.0,
        entry_zone_low=99.8,
        entry_zone_high=100.2,
        stop_loss=98.0 if direction == "LONG" else 102.0,
        sl_after_tp1=99.3 if direction == "LONG" else 100.7,
        sl_pct=0.02,
        tp1=102.4 if direction == "LONG" else 97.6,
        tp2=104.0 if direction == "LONG" else 96.0,
        tp3=106.0 if direction == "LONG" else 94.0,
        net_rr_tp1=1.1,
        net_rr_tp2=1.8,
        net_rr_tp3=2.7,
        round_trip_cost_pct=0.0013,
        recommended_leverage=10,
        risk_usdt=2.0,
        notional_usdt=notional,
        margin_usdt=notional / 10.0,
        quantity_coin=notional / 100.0,
        tp_weights=(0.4, 0.4, 0.2),
    )


class _FakeDemoExchange:
    def __init__(self, fail_sl: bool = False, demo_price: float = 100.1) -> None:
        self.urls = {
            "api": {
                "fapiPrivate": f"https://{ALLOWED_DEMO_HOST}/fapi/v1",
                "fapiPrivateV2": f"https://{ALLOWED_DEMO_HOST}/fapi/v2",
                "fapiPrivateV3": f"https://{ALLOWED_DEMO_HOST}/fapi/v3",
            }
        }
        self.markets = {
            "SOL/USDT:USDT": {"limits": {"cost": {"min": 5.0}, "amount": {"min": 0.1}}},
            "ETH/USDT:USDT": {"limits": {"cost": {"min": 20.0}, "amount": {"min": 0.001}}},
        }
        self.fail_sl = fail_sl
        self.demo_price = demo_price
        self.orders_created: list[dict[str, Any]] = []
        self.cancel_all_calls: list[tuple[str, dict[str, Any]]] = []
        self.margin_mode_calls: list[tuple[str, str]] = []
        self.leverage_calls: list[tuple[int, str]] = []
        self.positions: list[dict[str, Any]] = []
        self._oid = 100

    async def load_markets(self) -> dict[str, Any]:
        return self.markets

    async def close(self) -> None:
        return None

    def amount_to_precision(self, symbol: str, qty: float) -> str:
        return f"{round(qty, 2):.2f}"

    def price_to_precision(self, symbol: str, price: float) -> str:
        return f"{round(price, 2):.2f}"

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        return {"last": self.demo_price, "mark": self.demo_price}

    async def fetch_positions(self, symbols: list[str] | None = None) -> list[dict[str, Any]]:
        if symbols is None:
            return list(self.positions)
        return [p for p in self.positions if p["symbol"] in symbols]

    async def fetch_open_orders(self, symbol: str | None = None, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return [{"symbol": "SOL/USDT:USDT", "id": "999"}] if self.positions else []

    async def set_margin_mode(self, mode: str, symbol: str) -> None:
        self.margin_mode_calls.append((mode, symbol))

    async def set_leverage(self, lev: int, symbol: str) -> None:
        self.leverage_calls.append((lev, symbol))

    async def cancel_order(self, order_id: str, symbol: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"id": order_id}

    async def cancel_all_orders(self, symbol: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.cancel_all_calls.append((symbol, dict(params or {})))
        return []

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float | None,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        self.orders_created.append(
            {"symbol": symbol, "type": order_type, "side": side, "amount": amount, "params": p}
        )
        if order_type == "STOP_MARKET" and self.fail_sl:
            raise RuntimeError("Simulated SL rejection (-4000)")
        self._oid += 1
        if order_type == "market":
            if p.get("reduceOnly"):
                self.positions = [x for x in self.positions if x["symbol"] != symbol]
            else:
                self.positions.append(
                    {"symbol": symbol, "side": "long" if side == "buy" else "short", "contracts": float(amount or 0)}
                )
            return {"id": str(self._oid), "filled": float(amount or 0), "average": self.demo_price}
        return {"id": "", "info": {"algoId": self._oid}}


def test_default_executor_hard_locks_to_demo_host() -> None:
    ex = BinanceDemoExecutor("k_secret_123", "s_secret_456", allowed_user_ids={12345})
    api_urls = ex.exchange.urls["api"]
    for key in ("fapiPrivate", "fapiPrivateV2", "fapiPrivateV3"):
        assert urlparse(api_urls[key]).hostname == ALLOWED_DEMO_HOST
    ex._assert_demo_only()
    asyncio.run(ex.close())


def test_security_lock_blocks_mainnet_legacy_spoof_and_empty_users() -> None:
    ex = BinanceDemoExecutor("MYKEY999", "MYSEC888", allowed_user_ids={1})
    for bad_host in ("fapi.binance.com", "testnet.binancefuture.com", "demo-fapi.binance.com.evil.com"):
        ex.exchange.urls["api"]["fapiPrivate"] = f"https://{bad_host}/fapi/v1"
        with pytest.raises(RuntimeError, match="Güvenlik kilidi"):
            ex._assert_demo_only()
    # Redaction check
    redacted = ex._safe_err(RuntimeError("failed with MYKEY999 and MYSEC888"))
    assert "MYKEY999" not in redacted and "MYSEC888" not in redacted and "***" in redacted
    asyncio.run(ex.close())

    # Empty allowed_user_ids -> fail closed
    ex_open = BinanceDemoExecutor("k", "s", allowed_user_ids=set())
    with pytest.raises(RuntimeError, match="TELEGRAM_ALLOWED_USER_IDS"):
        ex_open._assert_demo_only()
    asyncio.run(ex_open.close())


def test_open_plan_guards_deviation_and_notional_cap() -> None:
    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1}, max_price_deviation_pct=0.005, max_notional_usdt=500.0)
    asyncio.run(ex.close())
    fake = _FakeDemoExchange(demo_price=102.0)  # +2% > 0.5%
    ex.exchange = fake  # type: ignore[assignment]

    r_dev = asyncio.run(ex.open_plan(_sample_plan(notional=100.0)))
    assert not r_dev.ok and "sapma" in r_dev.error_tr.lower() and not fake.orders_created

    fake.demo_price = 100.0
    r_cap = asyncio.run(ex.open_plan(_sample_plan(notional=900.0)))
    assert not r_cap.ok and "tavan" in r_cap.error_tr.lower() and not fake.orders_created


def test_open_plan_places_isolated_sl_and_tp_legs() -> None:
    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    fake = _FakeDemoExchange(demo_price=100.0)
    ex.exchange = fake  # type: ignore[assignment]

    res = asyncio.run(ex.open_plan(_sample_plan(notional=100.0), client_tag="sol1"))
    assert res.ok and res.receipt is not None
    assert fake.margin_mode_calls == [("isolated", "SOL/USDT:USDT")]
    assert fake.leverage_calls == [(10, "SOL/USDT:USDT")]
    types = [o["type"] for o in fake.orders_created]
    assert types == ["market", "STOP_MARKET", "TAKE_PROFIT_MARKET", "TAKE_PROFIT_MARKET", "TAKE_PROFIT_MARKET"]
    sl_ord = fake.orders_created[1]
    assert sl_ord["params"]["closePosition"] is True
    assert sl_ord["params"]["workingType"] == "MARK_PRICE"
    assert sl_ord["params"]["triggerPrice"] == 98.0
    assert res.receipt.sl_order_id == "102"
    assert len(res.receipt.tp_order_ids) == 3
    # Both regular and trigger cancel_all called before opening
    assert ("SOL/USDT:USDT", {}) in fake.cancel_all_calls
    assert ("SOL/USDT:USDT", {"trigger": True}) in fake.cancel_all_calls


def test_open_plan_emergency_flattens_when_sl_fails() -> None:
    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    fake = _FakeDemoExchange(fail_sl=True, demo_price=100.0)
    ex.exchange = fake  # type: ignore[assignment]

    res = asyncio.run(ex.open_plan(_sample_plan(notional=100.0), client_tag="emg"))
    assert not res.ok
    assert res.emergency_closed is True
    assert fake.positions == []
    # Last order must be reduceOnly market sell
    last = fake.orders_created[-1]
    assert last["type"] == "market" and last["side"] == "sell" and last["params"].get("reduceOnly") is True


def test_kill_all_cancels_regular_and_trigger_and_closes_positions() -> None:
    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    fake = _FakeDemoExchange(demo_price=100.0)
    fake.positions = [
        {"symbol": "SOL/USDT:USDT", "side": "long", "contracts": 1.0},
        {"symbol": "ETH/USDT:USDT", "side": "short", "contracts": 0.5},
    ]
    ex.exchange = fake  # type: ignore[assignment]

    out = asyncio.run(ex.kill_all())
    assert out["cancelled_symbols"] == 2
    assert set(out["closed_positions"]) == {"SOL/USDT:USDT", "ETH/USDT:USDT"}
    assert fake.positions == []
    assert all(o["params"].get("reduceOnly") is True for o in fake.orders_created)


def test_replace_stop_loss_restores_old_sl_on_failure() -> None:
    class _SelectiveFailExchange(_FakeDemoExchange):
        def __init__(self, fail_prices: set[float]) -> None:
            super().__init__(demo_price=101.0)
            self.fail_prices = fail_prices
            self.positions = [{"symbol": "SOL/USDT:USDT", "side": "long", "contracts": 1.0}]

        async def create_order(self, symbol, order_type, side, amount, price=None, params=None):
            trig = float((params or {}).get("triggerPrice") or 0.0)
            if order_type == "STOP_MARKET" and trig in self.fail_prices:
                raise RuntimeError("Rejected SL")
            return await super().create_order(symbol, order_type, side, amount, price, params)

    # New SL (99.5) fails -> old SL (98.0) is restored
    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    ex.exchange = _SelectiveFailExchange({99.5})  # type: ignore[assignment]
    ok, rest_id, err = asyncio.run(
        ex.replace_stop_loss("SOL/USDT:USDT", "LONG", 99.5, old_sl_id="50", old_sl_price=98.0)
    )
    assert not ok and rest_id != "" and "geri yüklendi" in err

    # Both new and old SL fail -> KRİTİK alert
    ex.exchange = _SelectiveFailExchange({99.5, 98.0})  # type: ignore[assignment]
    ok2, rest_id2, err2 = asyncio.run(
        ex.replace_stop_loss("SOL/USDT:USDT", "LONG", 99.5, old_sl_id="50", old_sl_price=98.0)
    )
    assert not ok2 and rest_id2 == "" and "KRİTİK" in err2


def test_open_plan_emergency_flattens_on_unexpected_exception_after_entry() -> None:
    class _CrashAfterEntry(_FakeDemoExchange):
        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            # First call returns mark price before entry; second call (after market entry) crashes
            if any(o["type"] == "market" for o in self.orders_created):
                raise RuntimeError("Transient network drop after entry")
            return {"last": self.demo_price, "mark": self.demo_price}

    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    fake = _CrashAfterEntry(demo_price=100.0)
    ex.exchange = fake  # type: ignore[assignment]

    res = asyncio.run(ex.open_plan(_sample_plan("SOL/USDT:USDT", "LONG", notional=100.0), client_tag="t"))
    assert res.ok is False and res.emergency_closed is True
    assert fake.positions == []
    assert fake.orders_created[-1]["params"].get("reduceOnly") is True


def test_replace_stop_loss_cancels_stale_stop_orders_when_old_id_empty() -> None:
    class _StaleStopExchange(_FakeDemoExchange):
        def __init__(self) -> None:
            super().__init__(demo_price=103.0)
            self.positions = [{"symbol": "SOL/USDT:USDT", "side": "long", "contracts": 1.0}]
            self.cancelled_ids: list[str] = []

        async def fetch_open_orders(self, symbol: str | None = None, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            if (params or {}).get("trigger"):
                return [
                    {"id": "stale_sl_77", "info": {"orderType": "STOP_MARKET", "algoId": "stale_sl_77"}},
                    {"id": "keep_tp_88", "info": {"orderType": "TAKE_PROFIT_MARKET", "algoId": "keep_tp_88"}},
                ]
            return []

        async def cancel_order(self, order_id: str, symbol: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            self.cancelled_ids.append(order_id)
            return {"id": order_id}

    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    fake = _StaleStopExchange()
    ex.exchange = fake  # type: ignore[assignment]

    ok, new_id, err = asyncio.run(ex.replace_stop_loss("SOL/USDT:USDT", "LONG", 101.0, old_sl_id=""))
    assert ok is True and new_id != "" and err == ""
    assert fake.cancelled_ids == ["stale_sl_77"]


def test_kill_all_closes_first_keeps_sl_on_failure_and_uses_raw_endpoints() -> None:
    class _RawKillExchange(_FakeDemoExchange):
        def __init__(self) -> None:
            super().__init__(demo_price=100.0)
            self.markets = {
                "SOL/USDT:USDT": {"id": "SOLUSDT", "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.1}}},
                "ETH/USDT:USDT": {"id": "ETHUSDT", "limits": {"cost": {"min": 20.0}, "amount": {"min": 0.001}}},
            }
            self.markets_by_id = {
                "SOLUSDT": [{"symbol": "SOL/USDT:USDT"}],
                "ETHUSDT": [{"symbol": "ETH/USDT:USDT"}],
            }
            self.positions = [
                {"symbol": "SOL/USDT:USDT", "side": "long", "contracts": 1.0},
                {"symbol": "ETH/USDT:USDT", "side": "short", "contracts": 0.5},
            ]
            self.raw_calls: list[str] = []

        async def fapiPrivateGetOpenOrders(self, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            self.raw_calls.append("openOrders")
            return []

        async def fapiPrivateGetOpenAlgoOrders(self, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            self.raw_calls.append("openAlgoOrders")
            return [{"symbol": "SOLUSDT"}, {"symbol": "ETHUSDT"}]

        async def fetch_open_orders(self, symbol: str | None = None, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            raise AssertionError("kill_all must not call symbol-less fetch_open_orders when raw endpoints exist")

        async def create_order(self, symbol, order_type, side, amount, price=None, params=None):
            if symbol == "ETH/USDT:USDT" and order_type == "market":
                raise RuntimeError("Simulated close failure")
            return await super().create_order(symbol, order_type, side, amount, price, params)

    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1})
    asyncio.run(ex.close())
    fake = _RawKillExchange()
    ex.exchange = fake  # type: ignore[assignment]

    out = asyncio.run(ex.kill_all())
    assert fake.raw_calls == ["openOrders", "openAlgoOrders"]
    assert out["closed_positions"] == ["SOL/USDT:USDT"]
    assert out["failed_positions"] == ["ETH/USDT:USDT"]
    cancelled_syms = {sym for sym, _ in fake.cancel_all_calls}
    assert cancelled_syms == {"SOL/USDT:USDT"}


def test_open_plan_reanchors_sl_and_single_tp_to_fill_price() -> None:
    from dataclasses import replace

    ex = BinanceDemoExecutor("k", "s", allowed_user_ids={1}, max_price_deviation_pct=0.02)
    asyncio.run(ex.close())
    # Plan entry 100.0, SL 98.0 (dist 2.0), single TP 104.0 (dist 4.0)
    # Actual Demo fill at 100.4 -> SL must re-anchor to 98.4, TP to 104.4
    fake = _FakeDemoExchange(demo_price=100.4)
    ex.exchange = fake  # type: ignore[assignment]
    single_plan = replace(
        _sample_plan(notional=100.0),
        exit_mode="TBE",
        tp1=104.0,
        tp2=104.0,
        tp3=104.0,
        tp_weights=(1.0, 0.0, 0.0),
    )
    res = asyncio.run(ex.open_plan(single_plan, client_tag="rea"))
    assert res.ok and res.receipt is not None
    assert abs(res.receipt.sl_price - 98.4) < 1e-6
    assert abs(res.receipt.tp_price - 104.4) < 1e-6
    sl_ord = [o for o in fake.orders_created if o["type"] == "STOP_MARKET"][0]
    tp_ord = [o for o in fake.orders_created if o["type"] == "TAKE_PROFIT_MARKET"][0]
    assert abs(sl_ord["params"]["triggerPrice"] - 98.4) < 1e-6
    assert abs(tp_ord["params"]["triggerPrice"] - 104.4) < 1e-6


def test_safe_err_redacts_hmac_signature() -> None:
    ex = BinanceDemoExecutor("mykey123", "mysec456", allowed_user_ids={1})
    asyncio.run(ex.close())
    raw = RuntimeError(
        "GET https://demo-fapi.binance.com/fapi/v3/account?timestamp=1798018367053&signature=725f6d8336e06cc228a2acc0cce28db05bd4246163c7b182977c1f49c9ddc78d&recvWindow=10000"
    )
    cleaned = ex.safe_err(raw)
    assert "725f6d8336e06cc228a2acc0cce28db0" not in cleaned
    assert "signature=***" in cleaned
    assert "recvWindow=10000" in cleaned


def test_live_mode_requires_double_lock_and_correct_host() -> None:
    # Missing live_confirmed -> fail-closed
    ex_locked = BinanceDemoExecutor("k", "s", allowed_user_ids={1}, is_live=True, live_confirmed=False)
    asyncio.run(ex_locked.close())
    try:
        ex_locked._assert_demo_only()
        raise AssertionError("Expected LIVE_TRADING_ENABLED guard")
    except RuntimeError as exc:
        assert "LIVE_TRADING_ENABLED=true" in str(exc)

    # Double lock enabled -> must use fapi.binance.com and reject demo host
    ex_live = BinanceDemoExecutor("k", "s", allowed_user_ids={1}, is_live=True, live_confirmed=True)
    asyncio.run(ex_live.close())
    assert ex_live.is_live is True and ex_live.allowed_host == "fapi.binance.com"
    ex_live._assert_demo_only()
    ex_live.exchange.urls["api"]["fapiPrivate"] = "https://demo-fapi.binance.com/fapi/v1"
    try:
        ex_live._assert_demo_only()
        raise AssertionError("Expected host mismatch guard")
    except RuntimeError as exc:
        assert "demo-fapi.binance.com" in str(exc)


def test_live_connect_rejects_hedge_and_multi_asset_modes() -> None:
    class _ModeExchange(_FakeDemoExchange):
        def __init__(self, dual: bool, multi: bool) -> None:
            super().__init__()
            self._dual = dual
            self._multi = multi
            self.urls = {"api": {"fapiPrivate": "https://fapi.binance.com/fapi/v1"}}

        async def fetch_balance(self) -> dict[str, Any]:
            return {"USDT": {"total": 100.0, "free": 100.0}}

        async def fapiPrivateGetPositionSideDual(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"dualSidePosition": self._dual}

        async def set_position_mode(self, hedged: bool) -> None:
            raise RuntimeError("Cannot switch with open positions")

        async def fapiPrivateGetMultiAssetsMargin(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"multiAssetsMargin": self._multi}

    ex_h = BinanceDemoExecutor("k", "s", allowed_user_ids={1}, is_live=True, live_confirmed=True)
    asyncio.run(ex_h.close())
    ex_h.exchange = _ModeExchange(dual=True, multi=False)  # type: ignore[assignment]
    ok_h, msg_h = asyncio.run(ex_h.connect())
    assert not ok_h and "Hedge Mode" in msg_h

    ex_m = BinanceDemoExecutor("k", "s", allowed_user_ids={1}, is_live=True, live_confirmed=True)
    asyncio.run(ex_m.close())
    ex_m.exchange = _ModeExchange(dual=False, multi=True)  # type: ignore[assignment]
    ok_m, msg_m = asyncio.run(ex_m.connect())
    assert not ok_m and "Multi-Asset" in msg_m


def test_live_open_plan_blocks_below_reserve_floor_and_notional_cap() -> None:
    class _LowBalExchange(_FakeDemoExchange):
        def __init__(self) -> None:
            super().__init__(demo_price=100.0)
            self.urls = {"api": {"fapiPrivate": "https://fapi.binance.com/fapi/v1"}}

        async def fetch_balance(self) -> dict[str, Any]:
            return {"USDT": {"total": 100.0, "free": 25.0}}

        async def fapiPrivateGetPositionSideDual(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"dualSidePosition": False}

        async def fapiPrivateGetMultiAssetsMargin(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"multiAssetsMargin": False}

    ex = BinanceDemoExecutor(
        "k", "s", allowed_user_ids={1}, is_live=True, live_confirmed=True, max_notional_usdt=200.0, min_free_usdt=30.0
    )
    asyncio.run(ex.close())
    fake = _LowBalExchange()
    ex.exchange = fake  # type: ignore[assignment]

    # Before connect(), live open_plan MUST fail closed even if keys & live_confirmed are set
    r_unconn = asyncio.run(ex.open_plan(_sample_plan(notional=100.0)))
    assert not r_unconn.ok and "ön-kontrol" in r_unconn.error_tr.lower() and not fake.orders_created

    ok_c, _ = asyncio.run(ex.connect())
    assert ok_c and ex.is_connected

    r_cap = asyncio.run(ex.open_plan(_sample_plan(notional=250.0)))
    assert not r_cap.ok and "tavan" in r_cap.error_tr.lower() and not fake.orders_created

    r_bal = asyncio.run(ex.open_plan(_sample_plan(notional=100.0)))
    assert not r_bal.ok and "tampon" in r_bal.error_tr.lower() and not fake.orders_created


def test_live_settings_uses_separate_live_db_path() -> None:
    from src.config import Settings

    s_demo = Settings(_env_file=None, trading_env="demo")
    assert s_demo.is_live_requested is False and s_demo.is_live_enabled is False
    assert s_demo.effective_db_path == "data/signals.db"

    s_live_half = Settings(_env_file=None, trading_env="live", live_trading_enabled=False)
    assert s_live_half.is_live_requested is True and s_live_half.is_live_enabled is False
    assert s_live_half.effective_db_path == "data/live_signals.db"

    s_live = Settings(_env_file=None, trading_env="live", live_trading_enabled=True)
    assert s_live.is_live_enabled is True and s_live.live_max_notional_usdt == 200.0
    assert s_live.effective_db_path == "data/live_signals.db"
