from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import re
from typing import Any
from urllib.parse import urlparse
import uuid

import ccxt.async_support as ccxt

from src.risk.planner import TradePlan

ALLOWED_DEMO_HOST = "demo-fapi.binance.com"
ALLOWED_LIVE_HOST = "fapi.binance.com"
_CID_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]")
_SIG_RE = re.compile(r"(signature=)[^&\s\"']+", re.IGNORECASE)
_CRED_RE = re.compile(r"((?:apiKey|api_key|secret|X-MBX-APIKEY)[\"']?\s*[:=]\s*[\"']?)[^&\s\"',}]+", re.IGNORECASE)
_TG_TOK_RE = re.compile(r"(bot)?\d{8,12}:[A-Za-z0-9_-]{30,}")


@dataclass
class DemoOrderReceipt:
    symbol: str
    direction: str
    entry_order_id: str
    filled_qty: float
    avg_price: float
    sl_order_id: str
    sl_price: float
    tp_order_ids: list[str] = field(default_factory=list)
    leverage: int = 1
    notional_usdt: float = 0.0
    warnings_tr: list[str] = field(default_factory=list)
    tp_price: float = 0.0


@dataclass
class DemoExecutionResult:
    ok: bool
    receipt: DemoOrderReceipt | None = None
    error_tr: str = ""
    emergency_closed: bool = False


@dataclass
class DemoPosition:
    symbol: str
    direction: str
    contracts: float
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    leverage: int
    margin_mode: str


@dataclass
class DemoAccountSnapshot:
    usdt_total: float = 0.0
    usdt_free: float = 0.0
    positions: list[DemoPosition] = field(default_factory=list)
    open_orders_count: int = 0
    open_trigger_orders_count: int = 0


def _make_client_id(tag: str) -> str:
    clean = _CID_SAFE_RE.sub("", tag)[:18] or "ord"
    suffix = uuid.uuid4().hex[:6]
    return f"fsc_{clean}_{suffix}"[:32]


def _extract_order_id(order: dict[str, Any] | None) -> str:
    if not isinstance(order, dict):
        return ""
    raw_id = order.get("id")
    if raw_id:
        return str(raw_id)
    info = order.get("info")
    if isinstance(info, dict):
        for k in ("algoId", "orderId", "clientAlgoId", "clientOrderId"):
            if info.get(k):
                return str(info[k])
    return ""


class BinanceDemoExecutor:
    """Strictly demo-only Binance USDT-M Futures order executor.

    Hard-locked to https://demo-fapi.binance.com via CCXT enable_demo_trading(True)
    and explicit hostname assertions prior to every private API call.
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        allowed_user_ids: set[int],
        max_price_deviation_pct: float = 0.005,
        max_notional_usdt: float = 2000.0,
        is_live: bool = False,
        live_confirmed: bool = False,
        min_free_usdt: float = 0.0,
        max_leverage: int = 20,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._api_secret = (api_secret or "").strip()
        self._allowed_user_ids = set(allowed_user_ids)
        self.max_price_deviation_pct = max(0.001, float(max_price_deviation_pct))
        self.max_notional_usdt = max(10.0, float(max_notional_usdt))
        self._is_live = bool(is_live)
        self._live_confirmed = bool(live_confirmed)
        self.min_free_usdt = max(0.0, float(min_free_usdt))
        self.max_leverage = max(1, min(125, int(max_leverage)))
        self._lock = asyncio.Lock()
        self._markets_loaded = False
        self._connected = False
        self.last_error_tr: str = ""

        self.exchange = ccxt.binanceusdm(
            {
                "apiKey": self._api_key,
                "secret": self._api_secret,
                "enableRateLimit": True,
                "timeout": 15000,
                "options": {
                    "defaultType": "future",
                    "adjustForTimeDifference": True,
                },
            }
        )
        # Default stays strictly locked to Binance Demo Trading (demo-fapi.binance.com)
        if not self._is_live:
            self.exchange.enable_demo_trading(True)

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def is_live_confirmed(self) -> bool:
        return self._live_confirmed

    @property
    def allowed_host(self) -> str:
        return ALLOWED_LIVE_HOST if self._is_live else ALLOWED_DEMO_HOST

    @property
    def env_label(self) -> str:
        return "Canlı" if self._is_live else "Demo"

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_secret)

    @property
    def has_allowed_users(self) -> bool:
        return bool(self._allowed_user_ids)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _safe_err(self, exc: Exception) -> str:
        msg = str(exc) or exc.__class__.__name__
        if self._api_key:
            msg = msg.replace(self._api_key, "***")
        if self._api_secret:
            msg = msg.replace(self._api_secret, "***")
        msg = _SIG_RE.sub(r"\1***", msg)
        msg = _CRED_RE.sub(r"\1***", msg)
        msg = _TG_TOK_RE.sub(r"\1***", msg)
        return msg.replace("\n", " ").strip()[:240]

    def safe_err(self, exc: Exception) -> str:
        return self._safe_err(exc)

    def _assert_demo_only(self) -> None:
        """Fail-closed security gate enforcing allowed host, live double-lock, and Telegram allowlist."""
        if not self.is_configured:
            raise RuntimeError(f"{self.env_label} API anahtarları tanımlı değil.")
        if self._is_live and not self._live_confirmed:
            raise RuntimeError("Güvenlik kilidi: Canlı işlem için LIVE_TRADING_ENABLED=true zorunludur.")
        if not self._allowed_user_ids:
            raise RuntimeError(f"Güvenlik kilidi: TELEGRAM_ALLOWED_USER_IDS boşken {self.env_label.lower()} emir yürütme kapalıdır.")
        api_urls = self.exchange.urls.get("api")
        if not isinstance(api_urls, dict):
            raise RuntimeError("Güvenlik kilidi: Geçersiz borsa API URL yapısı.")
        expected_host = self.allowed_host
        checked = 0
        for key in ("fapiPrivate", "fapiPrivateV2", "fapiPrivateV3"):
            raw = api_urls.get(key)
            if not raw:
                continue
            parsed = urlparse(str(raw))
            if parsed.scheme != "https" or parsed.hostname != expected_host:
                raise RuntimeError(
                    f"Güvenlik kilidi: Yetkisiz uç nokta engellendi ({key}={parsed.hostname}, beklenen={expected_host})."
                )
            checked += 1
        if checked == 0:
            raise RuntimeError("Güvenlik kilidi: fapiPrivate URL bulunamadı.")

    async def connect(self) -> tuple[bool, str]:
        if not self.is_configured:
            return False, f"{self.env_label} API anahtarları ayarlı değil."
        try:
            self._assert_demo_only()
            async with self._lock:
                if not self._markets_loaded:
                    await self.exchange.load_markets()
                    self._markets_loaded = True
                # Verify key validity with lightweight balance read
                bal = await self.exchange.fetch_balance()
                # Enforce One-Way position mode (fail-closed on Mainnet if Hedge Mode remains active or check fails)
                dual_fn = getattr(self.exchange, "fapiPrivateGetPositionSideDual", None)
                if callable(dual_fn):
                    try:
                        dual = await dual_fn({})
                    except Exception as exc:
                        if self._is_live:
                            self._connected = False
                            msg = f"Güvenlik kilidi: One-Way pozisyon modu doğrulanamadı ({self._safe_err(exc)})."
                            self.last_error_tr = msg
                            return False, msg
                        dual = None
                    if isinstance(dual, dict) and bool(dual.get("dualSidePosition")):
                        try:
                            await self.exchange.set_position_mode(False)
                        except Exception:
                            pass
                        try:
                            dual_chk = await dual_fn({})
                        except Exception:
                            dual_chk = dual
                        if isinstance(dual_chk, dict) and bool(dual_chk.get("dualSidePosition")):
                            if self._is_live:
                                self._connected = False
                                msg = "Güvenlik kilidi: Hedge Mode aktif — Binance Futures hesabını Tek Yönlü (One-Way) moda alın."
                                self.last_error_tr = msg
                                return False, msg
                elif self._is_live:
                    self._connected = False
                    msg = "Güvenlik kilidi: One-Way pozisyon modu kontrol uç noktası bulunamadı."
                    self.last_error_tr = msg
                    return False, msg
                else:
                    try:
                        await self.exchange.set_position_mode(False)
                    except Exception:
                        pass
                # Enforce Single-Asset margin mode on Mainnet (isolated margin fails in Multi-Asset Mode)
                if self._is_live:
                    ma_fn = getattr(self.exchange, "fapiPrivateGetMultiAssetsMargin", None)
                    if not callable(ma_fn):
                        self._connected = False
                        msg = "Güvenlik kilidi: Single-Asset marjin kontrol uç noktası bulunamadı."
                        self.last_error_tr = msg
                        return False, msg
                    ma = await ma_fn({})
                    if isinstance(ma, dict) and bool(ma.get("multiAssetsMargin")):
                        self._connected = False
                        msg = "Güvenlik kilidi: Multi-Asset Mode aktif — izole marjin için Single-Asset moda alın."
                        self.last_error_tr = msg
                        return False, msg
                self._connected = True
                self.last_error_tr = ""
                usdt = float((bal.get("USDT") or {}).get("total") or 0.0)
                return True, f"{self.env_label} bağlı ({self.allowed_host} | USDT: ${usdt:,.2f})"
        except Exception as exc:
            self._connected = False
            self.last_error_tr = self._safe_err(exc)
            return False, self.last_error_tr

    async def close(self) -> None:
        self._connected = False
        try:
            await self.exchange.close()
        except Exception:
            pass

    def _round_qty(self, symbol: str, qty: float) -> float:
        if qty <= 0:
            return 0.0
        try:
            return float(self.exchange.amount_to_precision(symbol, qty))
        except Exception:
            return 0.0

    def round_price(self, symbol: str, price: float) -> float:
        """Public wrapper for exchange price precision rounding."""
        return self._round_price(symbol, price)

    def _round_price(self, symbol: str, price: float) -> float:
        if price <= 0:
            return 0.0
        try:
            return float(self.exchange.price_to_precision(symbol, price))
        except Exception:
            return 0.0

    def _min_notional(self, symbol: str, price: float) -> float:
        mkt = self.exchange.markets.get(symbol, {})
        limits = mkt.get("limits", {})
        min_cost = float((limits.get("cost") or {}).get("min") or 5.0)
        min_amt = float((limits.get("amount") or {}).get("min") or 0.0)
        return max(5.0, min_cost, (min_amt * price) if (price > 0 and min_amt > 0) else 0.0)

    async def _get_mark_price(self, symbol: str) -> float:
        tk = await self.exchange.fetch_ticker(symbol)
        info = tk.get("info") if isinstance(tk.get("info"), dict) else {}
        return float(tk.get("mark") or info.get("markPrice") or tk.get("last") or 0.0)

    def supported_symbols(self) -> set[str]:
        """Returns active USDT-M perp symbols on Demo (empty if markets not yet loaded)."""
        if not self._markets_loaded or not self.exchange.markets:
            return set()
        return {
            sym
            for sym, m in self.exchange.markets.items()
            if m.get("swap") and m.get("quote") == "USDT" and m.get("active")
        }

    @staticmethod
    def _infer_leverage(pos: dict[str, Any], info: dict[str, Any]) -> int:
        raw = pos.get("leverage") or info.get("leverage")
        if raw:
            return max(1, int(round(float(raw))))
        notional = abs(float(pos.get("notional") or info.get("notional") or 0.0))
        init_m = float(pos.get("initialMargin") or info.get("positionInitialMargin") or info.get("initialMargin") or 0.0)
        if notional > 0 and init_m > 0:
            return max(1, int(round(notional / init_m)))
        return 1

    async def _get_position_info(self, symbol: str) -> tuple[float, str, float, int]:
        """Returns (abs_contracts, 'LONG'|'SHORT'|'', entry_price, leverage). Caller holds self._lock."""
        positions = await self.exchange.fetch_positions([symbol])
        for pos in positions:
            if pos.get("symbol") != symbol:
                continue
            contracts = abs(float(pos.get("contracts") or 0.0))
            if contracts <= 0:
                continue
            info = pos.get("info") if isinstance(pos.get("info"), dict) else {}
            side_raw = str(pos.get("side") or "").lower()
            direction = "LONG" if side_raw == "long" else ("SHORT" if side_raw == "short" else "")
            if not direction:
                amt = float(info.get("positionAmt") or 0.0)
                direction = "LONG" if amt > 0 else "SHORT"
            entry_px = float(pos.get("entryPrice") or info.get("entryPrice") or 0.0)
            lev = self._infer_leverage(pos, info)
            return contracts, direction, entry_px, lev
        return 0.0, "", 0.0, 1

    async def _get_position_size(self, symbol: str) -> tuple[float, str]:
        """Returns (abs_contracts, 'LONG'|'SHORT'|''). Caller holds self._lock."""
        qty, direction, _, _ = await self._get_position_info(symbol)
        return qty, direction

    async def _cancel_symbol_orders_unlocked(self, symbol: str) -> int:
        cancelled = 0
        for params in ({}, {"trigger": True}):
            try:
                res = await self.exchange.cancel_all_orders(symbol, params=params)
                if isinstance(res, list):
                    cancelled += len(res)
                else:
                    cancelled += 1
            except Exception:
                pass
        return cancelled

    async def cancel_symbol_orders(self, symbol: str, only_if_flat: bool = False) -> int:
        """Cancels open regular & trigger orders. When only_if_flat=True, refuses if a position is still open."""
        self._assert_demo_only()
        async with self._lock:
            if not self._markets_loaded:
                await self.exchange.load_markets()
                self._markets_loaded = True
            if only_if_flat:
                qty, _ = await self._get_position_size(symbol)
                if qty > 0:
                    return 0
            return await self._cancel_symbol_orders_unlocked(symbol)

    async def fetch_symbol_open_trigger_orders(self, symbol: str) -> list[dict[str, Any]] | None:
        """Returns open trigger/algo orders for symbol, or None on transient fetch error."""
        self._assert_demo_only()
        async with self._lock:
            if not self._markets_loaded:
                await self.exchange.load_markets()
                self._markets_loaded = True
            try:
                res = await self.exchange.fetch_open_orders(symbol, params={"trigger": True})
                return res if isinstance(res, list) else []
            except Exception:
                return None

    async def ensure_stop_loss(
        self,
        symbol: str,
        direction: str,
        sl_price: float,
        qty: float,
        client_tag: str = "slr",
    ) -> tuple[bool, str, float, str]:
        """Re-attaches a missing server-side STOP_MARKET if an open position has no valid SL."""
        try:
            self._assert_demo_only()
        except Exception as exc:
            return False, "", 0.0, self._safe_err(exc)
        async with self._lock:
            try:
                if not self._markets_loaded:
                    await self.exchange.load_markets()
                    self._markets_loaded = True
                live_qty, live_dir = await self._get_position_size(symbol)
                if live_qty <= 0:
                    return False, "", 0.0, "Açık pozisyon bulunamadı."
                use_dir = live_dir or direction
                cur_mark = await self._get_mark_price(symbol)
                if cur_mark > 0:
                    valid = (sl_price < cur_mark) if use_dir == "LONG" else (sl_price > cur_mark)
                    if not valid:
                        return False, "", 0.0, f"SL ({sl_price}) anlık mark ({cur_mark}) tersinde."
                sl_id, placed_px, err = await self._place_stop_loss_unlocked(
                    symbol, use_dir, sl_price, live_qty or qty, client_tag
                )
                return (not err), sl_id, placed_px, err
            except Exception as exc:
                return False, "", 0.0, self._safe_err(exc)

    async def _place_take_profit_close_pos_unlocked(
        self,
        symbol: str,
        direction: str,
        tp_price: float,
        qty: float,
        tag: str,
    ) -> tuple[str, float, str]:
        """Places server-side MARK_PRICE TAKE_PROFIT_MARKET (closePosition=True so Binance Positions UI shows TP/SL)."""
        exit_side = "sell" if direction == "LONG" else "buy"
        rounded_tp = self._round_price(symbol, tp_price)
        if rounded_tp <= 0:
            return "", 0.0, "Geçersiz TP fiyatı"
        params_cp = {
            "triggerPrice": rounded_tp,
            "closePosition": True,
            "workingType": "MARK_PRICE",
            "priceProtect": True,
            "clientOrderId": _make_client_id(f"{tag}_tp"),
        }
        try:
            ord_ = await self.exchange.create_order(symbol, "TAKE_PROFIT_MARKET", exit_side, None, None, params_cp)
            return _extract_order_id(ord_), rounded_tp, ""
        except Exception as exc1:
            if qty <= 0:
                return "", rounded_tp, self._safe_err(exc1)
            params_ro = {
                "triggerPrice": rounded_tp,
                "reduceOnly": True,
                "workingType": "MARK_PRICE",
                "clientOrderId": _make_client_id(f"{tag}_tpr"),
            }
            try:
                ord_ = await self.exchange.create_order(symbol, "TAKE_PROFIT_MARKET", exit_side, qty, None, params_ro)
                return _extract_order_id(ord_), rounded_tp, ""
            except Exception as exc2:
                return "", rounded_tp, f"{self._safe_err(exc1)} | fallback: {self._safe_err(exc2)}"

    async def ensure_take_profit(
        self,
        symbol: str,
        direction: str,
        tp_price: float,
        qty: float,
        client_tag: str = "tpr",
    ) -> tuple[bool, str, float, str]:
        """Attaches a missing server-side closePosition TAKE_PROFIT_MARKET on an open Demo position."""
        try:
            self._assert_demo_only()
        except Exception as exc:
            return False, "", 0.0, self._safe_err(exc)
        async with self._lock:
            try:
                if not self._markets_loaded:
                    await self.exchange.load_markets()
                    self._markets_loaded = True
                live_qty, live_dir = await self._get_position_size(symbol)
                if live_qty <= 0:
                    return False, "", 0.0, "Açık pozisyon bulunamadı."
                use_dir = live_dir or direction
                cur_mark = await self._get_mark_price(symbol)
                if cur_mark > 0:
                    valid = (tp_price > cur_mark) if use_dir == "LONG" else (tp_price < cur_mark)
                    if not valid:
                        return False, "", 0.0, f"TP ({tp_price}) anlık mark ({cur_mark}) gerisinde."
                tp_id, placed_px, err = await self._place_take_profit_close_pos_unlocked(
                    symbol, use_dir, tp_price, live_qty or qty, client_tag
                )
                return (not err), tp_id, placed_px, err
            except Exception as exc:
                return False, "", 0.0, self._safe_err(exc)

    async def fetch_symbol_realized_pnl(self, symbol: str, since_ms: int) -> tuple[float | None, float | None]:
        """Returns (net_realized_usdt, last_fill_price) for symbol since since_ms via Demo income/trades."""
        self._assert_demo_only()
        async with self._lock:
            if not self._markets_loaded:
                await self.exchange.load_markets()
                self._markets_loaded = True
            mkt = (self.exchange.markets or {}).get(symbol)
            market_id = str(mkt.get("id") or "") if isinstance(mkt, dict) else symbol.split(":")[0].replace("/", "")
            net_pnl: float | None = None
            has_realized = False
            try:
                rows = await self.exchange.fapiPrivateGetIncome(
                    {"symbol": market_id, "startTime": max(0, int(since_ms)), "limit": 100}
                )
                if isinstance(rows, list):
                    total = 0.0
                    for r in rows:
                        itype = str(r.get("incomeType") or "")
                        if itype in ("REALIZED_PNL", "COMMISSION", "FUNDING_FEE"):
                            total += float(r.get("income") or 0.0)
                            if itype == "REALIZED_PNL":
                                has_realized = True
                    if has_realized:
                        net_pnl = total
            except Exception:
                pass
            last_px: float | None = None
            try:
                trades = await self.exchange.fetch_my_trades(symbol, since=max(0, int(since_ms)), limit=20)
                if isinstance(trades, list) and trades:
                    px = float(trades[-1].get("price") or 0.0)
                    if px > 0:
                        last_px = px
            except Exception:
                pass
            return net_pnl, last_px

    async def _place_stop_loss_unlocked(
        self,
        symbol: str,
        direction: str,
        sl_price: float,
        qty: float,
        tag: str,
    ) -> tuple[str, float, str]:
        """Places server-side MARK_PRICE STOP_MARKET (closePosition, fallback reduceOnly)."""
        exit_side = "sell" if direction == "LONG" else "buy"
        sl_px = self._round_price(symbol, sl_price)
        if sl_px <= 0:
            return "", 0.0, "Geçersiz SL fiyatı"

        last_err = ""
        # Primary: closePosition=True protects entire symbol position regardless of partial fills
        try:
            order = await self.exchange.create_order(
                symbol,
                "STOP_MARKET",
                exit_side,
                None,
                None,
                {
                    "triggerPrice": sl_px,
                    "closePosition": True,
                    "workingType": "MARK_PRICE",
                    "priceProtect": True,
                    "clientOrderId": _make_client_id(f"{tag}_sl"),
                },
            )
            return _extract_order_id(order), sl_px, ""
        except Exception as exc:
            last_err = self._safe_err(exc)

        # Fallback: reduceOnly=True with explicit qty
        if qty > 0:
            try:
                order = await self.exchange.create_order(
                    symbol,
                    "STOP_MARKET",
                    exit_side,
                    qty,
                    None,
                    {
                        "triggerPrice": sl_px,
                        "reduceOnly": True,
                        "workingType": "MARK_PRICE",
                        "clientOrderId": _make_client_id(f"{tag}_slr"),
                    },
                )
                return _extract_order_id(order), sl_px, ""
            except Exception as exc:
                last_err = self._safe_err(exc)

        return "", sl_px, last_err

    async def _emergency_flatten_unlocked(self, symbol: str, direction: str, qty: float, tag: str) -> bool:
        exit_side = "sell" if direction == "LONG" else "buy"
        try:
            await self._cancel_symbol_orders_unlocked(symbol)
            live_qty, live_dir = await self._get_position_size(symbol)
            close_qty = live_qty if live_qty > 0 else qty
            if close_qty <= 0:
                return True
            if live_dir:
                exit_side = "sell" if live_dir == "LONG" else "buy"
            await self.exchange.create_order(
                symbol,
                "market",
                exit_side,
                close_qty,
                None,
                {"reduceOnly": True, "clientOrderId": _make_client_id(f"{tag}_emg")},
            )
            return True
        except Exception:
            return False

    async def open_plan(self, plan: TradePlan, client_tag: str = "sig") -> DemoExecutionResult:
        """Executes a TradePlan on Binance Demo/Live with isolated margin, mandatory SL, and TP legs."""
        try:
            self._assert_demo_only()
        except Exception as exc:
            return DemoExecutionResult(ok=False, error_tr=self._safe_err(exc))

        if self._is_live and not self._connected:
            return DemoExecutionResult(
                ok=False,
                error_tr="Güvenlik kilidi: Canlı hesap ön-kontrolleri (One-Way/Single-Asset) doğrulanmadan emir açılamaz.",
            )

        if plan.notional_usdt <= 0 or plan.notional_usdt > self.max_notional_usdt:
            return DemoExecutionResult(
                ok=False,
                error_tr=f"Güvenlik kilidi: Pozisyon tutarı (${plan.notional_usdt:.1f}) tavanı (${self.max_notional_usdt:.0f}) aşıyor.",
            )

        async with self._lock:
            entry_filled_qty = 0.0
            sl_attached = False
            try:
                if not self._markets_loaded:
                    await self.exchange.load_markets()
                    self._markets_loaded = True
                if plan.symbol not in self.exchange.markets:
                    return DemoExecutionResult(ok=False, error_tr=f"{plan.symbol} {self.env_label.lower()} borsada aktif değil.")

                existing_qty, _ = await self._get_position_size(plan.symbol)
                if existing_qty > 0:
                    return DemoExecutionResult(ok=False, error_tr=f"{plan.symbol} için {self.env_label.lower()} hesapta zaten açık pozisyon var.")

                demo_px = await self._get_mark_price(plan.symbol)
                if demo_px <= 0:
                    return DemoExecutionResult(ok=False, error_tr=f"{self.env_label} anlık fiyatı alınamadı.")

                dev = abs(demo_px - plan.entry_price) / max(1e-9, plan.entry_price)
                if dev > self.max_price_deviation_pct:
                    return DemoExecutionResult(
                        ok=False,
                        error_tr=(
                            f"Fiyat sapma kilidi: {self.env_label} ({demo_px}) referans ({plan.entry_price}) "
                            f"farkı %{dev * 100:.2f} > %{self.max_price_deviation_pct * 100:.2f}"
                        ),
                    )

                min_not = self._min_notional(plan.symbol, demo_px)
                qty = self._round_qty(plan.symbol, plan.notional_usdt / demo_px)
                if qty <= 0 or qty * demo_px < min_not:
                    return DemoExecutionResult(
                        ok=False,
                        error_tr=f"{self.env_label} miktar/tutar ({qty} ≈ ${qty * demo_px:.2f}) minimum sınır (${min_not:.2f}) altında.",
                    )

                lev = max(1, min(self.max_leverage, int(plan.recommended_leverage)))

                if self._is_live and self.min_free_usdt > 0:
                    bal = await self.exchange.fetch_balance()
                    free_u = float((bal.get("USDT") or {}).get("free") or 0.0)
                    est_margin = (qty * demo_px) / max(1, lev)
                    post_free = free_u - est_margin
                    if free_u < self.min_free_usdt or post_free < self.min_free_usdt:
                        return DemoExecutionResult(
                            ok=False,
                            error_tr=(
                                f"Güvenlik kilidi: Serbest bakiye (${free_u:.2f}) - tahmini marjin (${est_margin:.2f}) = "
                                f"${post_free:.2f} < dokunulmaz tampon (${self.min_free_usdt:.2f})."
                            ),
                        )

                # Isolate margin and set safe leverage before entering
                try:
                    await self.exchange.set_margin_mode("isolated", plan.symbol)
                except Exception as exc:
                    if "-4046" not in str(exc) and "No need to change margin type" not in str(exc):
                        return DemoExecutionResult(ok=False, error_tr=f"İzole marjin ayarlanamadı: {self._safe_err(exc)}")
                await self.exchange.set_leverage(lev, plan.symbol)

                # Clean any stale orders on this symbol before opening
                await self._cancel_symbol_orders_unlocked(plan.symbol)

                entry_side = "buy" if plan.direction == "LONG" else "sell"
                entry_order = await self.exchange.create_order(
                    plan.symbol,
                    "market",
                    entry_side,
                    qty,
                    None,
                    {"clientOrderId": _make_client_id(f"{client_tag}_ent")},
                )
                entry_filled_qty = qty
                entry_id = _extract_order_id(entry_order)
                filled = float(entry_order.get("filled") or 0.0)
                avg_px = float(entry_order.get("average") or entry_order.get("price") or 0.0)
                if filled <= 0 or avg_px <= 0:
                    live_qty, _, live_entry, _ = await self._get_position_info(plan.symbol)
                    if filled <= 0 and live_qty > 0:
                        filled = live_qty
                    if avg_px <= 0 and live_entry > 0:
                        avg_px = live_entry
                if avg_px <= 0 and entry_id:
                    try:
                        fetched = await self.exchange.fetch_order(entry_id, plan.symbol)
                        avg_px = float(fetched.get("average") or fetched.get("price") or 0.0)
                        if filled <= 0:
                            filled = float(fetched.get("filled") or 0.0)
                    except Exception:
                        pass
                if filled <= 0:
                    filled = qty
                if avg_px <= 0:
                    avg_px = demo_px
                filled = self._round_qty(plan.symbol, filled) or qty
                entry_filled_qty = filled

                # Re-anchor SL & TP to actual fill price (avg_px) to preserve exact 1R/2R geometry
                cur_mark = await self._get_mark_price(plan.symbol) or avg_px
                orig_sl_dist = abs(plan.entry_price - plan.stop_loss)
                if orig_sl_dist > 0 and avg_px > 0:
                    sl_target = (avg_px - orig_sl_dist) if plan.direction == "LONG" else (avg_px + orig_sl_dist)
                else:
                    sl_target = plan.stop_loss
                sl_valid = (sl_target < cur_mark) if plan.direction == "LONG" else (sl_target > cur_mark)
                if not sl_valid:
                    fl = await self._emergency_flatten_unlocked(plan.symbol, plan.direction, filled, client_tag)
                    return DemoExecutionResult(
                        ok=False,
                        error_tr="SL seviyesi anlık fiyatın tersinde kaldı; pozisyon güvenlik için acil kapatıldı.",
                        emergency_closed=fl,
                    )

                sl_id, sl_px, sl_err = await self._place_stop_loss_unlocked(
                    plan.symbol, plan.direction, sl_target, filled, client_tag
                )
                if sl_err:
                    fl = await self._emergency_flatten_unlocked(plan.symbol, plan.direction, filled, client_tag)
                    return DemoExecutionResult(
                        ok=False,
                        error_tr=f"Stop Loss kurulamadı ({sl_err}); pozisyon acil kapatıldı={fl}.",
                        emergency_closed=fl,
                    )
                sl_attached = True

                # Attach TP legs (best effort; position is already protected by server-side SL)
                warnings: list[str] = []
                tp_ids: list[str] = []
                placed_tp_px = 0.0
                exit_side = "sell" if plan.direction == "LONG" else "buy"
                legs = [
                    ("tp1", plan.tp_weights[0], plan.tp1),
                    ("tp2", plan.tp_weights[1], plan.tp2),
                    ("tp3", plan.tp_weights[2], plan.tp3),
                ]
                active_legs = [(lbl, w, px) for lbl, w, px in legs if w > 0 and px > 0]
                if len(active_legs) == 1:
                    lbl, _, raw_px = active_legs[0]
                    orig_tp_dist = abs(raw_px - plan.entry_price)
                    if orig_tp_dist > 0 and avg_px > 0:
                        tp_raw = (avg_px + orig_tp_dist) if plan.direction == "LONG" else max(1e-9, avg_px - orig_tp_dist)
                    else:
                        tp_raw = raw_px
                    tp_px = self._round_price(plan.symbol, tp_raw)
                    tp_side_ok = (tp_px > cur_mark) if plan.direction == "LONG" else (tp_px < cur_mark)
                    if not tp_side_ok:
                        warnings.append(f"{lbl.upper()} fiyat geçti, atlandı")
                    else:
                        tp_id, _, tp_err = await self._place_take_profit_close_pos_unlocked(
                            plan.symbol, plan.direction, tp_px, filled, client_tag
                        )
                        if tp_id:
                            tp_ids.append(tp_id)
                            placed_tp_px = tp_px
                        elif tp_err:
                            warnings.append(f"{lbl.upper()} kurulamadı: {tp_err[:80]}")
                else:
                    delta = (avg_px - plan.entry_price) if avg_px > 0 else 0.0
                    rem_qty = filled
                    for idx, (lbl, w, raw_px) in enumerate(active_legs):
                        tp_px = self._round_price(plan.symbol, max(1e-9, raw_px + delta))
                        is_last = idx == len(active_legs) - 1
                        leg_qty = self._round_qty(plan.symbol, rem_qty if is_last else filled * w)
                        if leg_qty <= 0 or leg_qty * tp_px < min_not:
                            warnings.append(f"{lbl.upper()} min. sınır altında, atlandı")
                            continue
                        tp_side_ok = (tp_px > cur_mark) if plan.direction == "LONG" else (tp_px < cur_mark)
                        if not tp_side_ok:
                            warnings.append(f"{lbl.upper()} fiyat geçti, atlandı")
                            continue
                        try:
                            tp_ord = await self.exchange.create_order(
                                plan.symbol,
                                "TAKE_PROFIT_MARKET",
                                exit_side,
                                leg_qty,
                                None,
                                {
                                    "triggerPrice": tp_px,
                                    "reduceOnly": True,
                                    "workingType": "MARK_PRICE",
                                    "clientOrderId": _make_client_id(f"{client_tag}_{lbl}"),
                                },
                            )
                            tp_ids.append(_extract_order_id(tp_ord))
                            rem_qty = max(0.0, rem_qty - leg_qty)
                        except Exception as exc:
                            warnings.append(f"{lbl.upper()} kurulamadı: {self._safe_err(exc)[:80]}")

                return DemoExecutionResult(
                    ok=True,
                    receipt=DemoOrderReceipt(
                        symbol=plan.symbol,
                        direction=plan.direction,
                        entry_order_id=entry_id,
                        filled_qty=filled,
                        avg_price=avg_px,
                        sl_order_id=sl_id,
                        sl_price=sl_px,
                        tp_order_ids=tp_ids,
                        leverage=lev,
                        notional_usdt=filled * avg_px,
                        warnings_tr=warnings,
                        tp_price=placed_tp_px,
                    ),
                )
            except Exception as exc:
                if entry_filled_qty > 0 and not sl_attached:
                    fl = await self._emergency_flatten_unlocked(plan.symbol, plan.direction, entry_filled_qty, client_tag)
                    return DemoExecutionResult(
                        ok=False,
                        error_tr=f"Beklenmeyen hata ({self._safe_err(exc)}); pozisyon güvenlik için acil kapatıldı={fl}.",
                        emergency_closed=fl,
                    )
                return DemoExecutionResult(ok=False, error_tr=self._safe_err(exc))

    async def replace_stop_loss(
        self,
        symbol: str,
        direction: str,
        new_sl: float,
        old_sl_id: str = "",
        client_tag: str = "trl",
        old_sl_price: float = 0.0,
    ) -> tuple[bool, str, str]:
        """Cancels old SL trigger order and places a tighter SL; restores old_sl_price if replacement fails."""
        try:
            self._assert_demo_only()
        except Exception as exc:
            return False, "", self._safe_err(exc)

        async with self._lock:
            try:
                if not self._markets_loaded:
                    await self.exchange.load_markets()
                    self._markets_loaded = True
                qty, _ = await self._get_position_size(symbol)
                if qty <= 0:
                    return False, "", "Açık demo pozisyon yok"
                mark = await self._get_mark_price(symbol)
                if mark > 0 and ((direction == "LONG" and new_sl >= mark) or (direction == "SHORT" and new_sl <= mark)):
                    return False, "", "Yeni SL anlık mark fiyatını geçmiş; taşınmadı"
                cancelled_old = False
                if old_sl_id:
                    try:
                        await self.exchange.cancel_order(old_sl_id, symbol, params={"trigger": True})
                        cancelled_old = True
                    except Exception:
                        pass
                # Discover & cancel any remaining open STOP trigger orders to prevent Binance -4130
                try:
                    existing_trgs = await self.exchange.fetch_open_orders(symbol, params={"trigger": True})
                    for o in existing_trgs or []:
                        info = o.get("info") if isinstance(o.get("info"), dict) else {}
                        otype = str(info.get("orderType") or o.get("type") or info.get("type") or "").upper()
                        if "STOP" not in otype or "TAKE_PROFIT" in otype:
                            continue
                        oid = str(o.get("id") or info.get("algoId") or info.get("orderId") or "")
                        if oid:
                            try:
                                await self.exchange.cancel_order(oid, symbol, params={"trigger": True})
                                cancelled_old = True
                            except Exception:
                                pass
                except Exception:
                    pass
                sl_id, _, err = await self._place_stop_loss_unlocked(symbol, direction, new_sl, qty, client_tag)
                if err:
                    if cancelled_old and old_sl_price > 0:
                        rest_id, _, rest_err = await self._place_stop_loss_unlocked(
                            symbol, direction, old_sl_price, qty, f"{client_tag}r"
                        )
                        if not rest_err:
                            return False, rest_id, f"Yeni SL kurulamadı ({err}); eski SL geri yüklendi."
                        return (
                            False,
                            "",
                            f"KRİTİK: Eski SL iptal edildi, yeni ({err}) ve eski ({rest_err}) SL kurulamadı! Pozisyonu kontrol edin.",
                        )
                    if cancelled_old:
                        return False, "", f"KRİTİK: Eski SL iptal edildi, yeni SL kurulamadı ({err})! Pozisyonu kontrol edin."
                    return False, "", err
                return True, sl_id, ""
            except Exception as exc:
                return False, "", self._safe_err(exc)

    async def close_symbol_position(self, symbol: str, client_tag: str = "cls") -> tuple[bool, float, str]:
        """Cancels all regular/trigger orders for symbol and market-closes any open position."""
        try:
            self._assert_demo_only()
        except Exception as exc:
            return False, 0.0, self._safe_err(exc)

        async with self._lock:
            try:
                if not self._markets_loaded:
                    await self.exchange.load_markets()
                    self._markets_loaded = True
                qty, direction = await self._get_position_size(symbol)
                if qty <= 0:
                    await self._cancel_symbol_orders_unlocked(symbol)
                    return True, 0.0, ""
                exit_side = "sell" if direction == "LONG" else "buy"
                # Close position FIRST while SL remains armed; cancel leftover orders only after flatten succeeds
                order = await self.exchange.create_order(
                    symbol,
                    "market",
                    exit_side,
                    qty,
                    None,
                    {"reduceOnly": True, "clientOrderId": _make_client_id(f"{client_tag}_cls")},
                )
                avg_px = float(order.get("average") or order.get("price") or 0.0)
                oid = _extract_order_id(order)
                if avg_px <= 0 and oid:
                    try:
                        fetched = await self.exchange.fetch_order(oid, symbol)
                        avg_px = float(fetched.get("average") or fetched.get("price") or 0.0)
                    except Exception:
                        pass
                await self._cancel_symbol_orders_unlocked(symbol)
                return True, avg_px, ""
            except Exception as exc:
                return False, 0.0, self._safe_err(exc)

    async def fetch_account_snapshot(self) -> DemoAccountSnapshot:
        self._assert_demo_only()
        async with self._lock:
            if not self._markets_loaded:
                await self.exchange.load_markets()
                self._markets_loaded = True
            bal = await self.exchange.fetch_balance()
            usdt = bal.get("USDT") or {}
            total = float(usdt.get("total") or 0.0)
            free = float(usdt.get("free") or 0.0)

            raw_pos = await self.exchange.fetch_positions()
            positions: list[DemoPosition] = []
            for p in raw_pos:
                contracts = abs(float(p.get("contracts") or 0.0))
                if contracts <= 0:
                    continue
                info = p.get("info") if isinstance(p.get("info"), dict) else {}
                side_raw = str(p.get("side") or "").lower()
                direction = "LONG" if side_raw == "long" else "SHORT"
                positions.append(
                    DemoPosition(
                        symbol=str(p.get("symbol") or ""),
                        direction=direction,
                        contracts=contracts,
                        entry_price=float(p.get("entryPrice") or info.get("entryPrice") or 0.0),
                        mark_price=float(p.get("markPrice") or info.get("markPrice") or 0.0),
                        unrealized_pnl=float(p.get("unrealizedPnl") or info.get("unRealizedProfit") or 0.0),
                        leverage=self._infer_leverage(p, info),
                        margin_mode=str(p.get("marginMode") or info.get("marginType") or "isolated"),
                    )
                )

            reg_cnt = 0
            trg_cnt = 0
            for pos_item in positions:
                try:
                    reg = await self.exchange.fetch_open_orders(pos_item.symbol)
                    reg_cnt += len(reg) if isinstance(reg, list) else 0
                except Exception:
                    pass
                try:
                    trg = await self.exchange.fetch_open_orders(pos_item.symbol, params={"trigger": True})
                    trg_cnt += len(trg) if isinstance(trg, list) else 0
                except Exception:
                    pass

            return DemoAccountSnapshot(
                usdt_total=total,
                usdt_free=free,
                positions=positions,
                open_orders_count=reg_cnt,
                open_trigger_orders_count=trg_cnt,
            )

    async def kill_all(self) -> dict[str, Any]:
        """Emergency panic routine: cancels all regular/trigger orders and flattens every open position."""
        self._assert_demo_only()
        async with self._lock:
            if not self._markets_loaded:
                await self.exchange.load_markets()
                self._markets_loaded = True
            symbols: set[str] = set()
            open_pos: list[tuple[str, str, float]] = []
            errors: list[str] = []

            id_to_sym: dict[str, str] = {}
            markets_by_id = getattr(self.exchange, "markets_by_id", None) or {}
            if isinstance(markets_by_id, dict):
                for mid, entry in markets_by_id.items():
                    if isinstance(entry, list) and entry:
                        id_to_sym[str(mid)] = str(entry[0].get("symbol") or "")
                    elif isinstance(entry, dict):
                        id_to_sym[str(mid)] = str(entry.get("symbol") or "")
            for sym_k, mkt_v in (self.exchange.markets or {}).items():
                if isinstance(mkt_v, dict) and mkt_v.get("id"):
                    id_to_sym.setdefault(str(mkt_v["id"]), str(sym_k))

            raw_open_fn = getattr(self.exchange, "fapiPrivateGetOpenOrders", None)
            raw_algo_fn = getattr(self.exchange, "fapiPrivateGetOpenAlgoOrders", None)
            if callable(raw_open_fn) or callable(raw_algo_fn):
                for fn in (raw_open_fn, raw_algo_fn):
                    if not callable(fn):
                        continue
                    try:
                        ords = await fn({})
                        for o in ords or []:
                            mid = str(o.get("symbol") or "")
                            if not mid:
                                continue
                            mapped = id_to_sym.get(mid, mid if "/" in mid else "")
                            if mapped:
                                symbols.add(mapped)
                    except Exception as exc:
                        errors.append(self._safe_err(exc))
            else:
                for params in ({}, {"trigger": True}):
                    try:
                        ords = await self.exchange.fetch_open_orders(params=params)
                        for o in ords or []:
                            if o.get("symbol"):
                                symbols.add(str(o["symbol"]))
                    except Exception as exc:
                        errors.append(self._safe_err(exc))

            try:
                raw_pos = await self.exchange.fetch_positions()
                for p in raw_pos or []:
                    c = abs(float(p.get("contracts") or 0.0))
                    if c > 0 and p.get("symbol"):
                        sym = str(p["symbol"])
                        symbols.add(sym)
                        d = "LONG" if str(p.get("side") or "").lower() == "long" else "SHORT"
                        open_pos.append((sym, d, c))
            except Exception as exc:
                errors.append(self._safe_err(exc))

            # Close positions FIRST so server-side SL remains armed if a market close fails
            closed_syms: list[str] = []
            failed_syms: set[str] = set()
            for sym, direction, qty in open_pos:
                exit_side = "sell" if direction == "LONG" else "buy"
                try:
                    await self.exchange.create_order(
                        sym,
                        "market",
                        exit_side,
                        qty,
                        None,
                        {"reduceOnly": True, "clientOrderId": _make_client_id("kill")},
                    )
                    closed_syms.append(sym)
                except Exception as exc:
                    failed_syms.add(sym)
                    errors.append(f"{sym}: {self._safe_err(exc)}")

            cancelled_syms = 0
            for sym in sorted(symbols - failed_syms):
                await self._cancel_symbol_orders_unlocked(sym)
                cancelled_syms += 1

            return {
                "cancelled_symbols": cancelled_syms,
                "closed_positions": closed_syms,
                "failed_positions": sorted(failed_syms),
                "errors": errors,
            }
