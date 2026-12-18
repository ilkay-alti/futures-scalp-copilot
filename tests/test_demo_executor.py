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
