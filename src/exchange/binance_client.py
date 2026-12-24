from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import ccxt.async_support as ccxt
import pandas as pd

from src.analysis.scorer import DerivativesSnapshot

STABLECOIN_BASES = {
    "USDC",
    "FDUSD",
    "BUSD",
    "TUSD",
    "USDE",
    "DAI",
    "USDP",
    "USTC",
    "PYUSD",
    "EUR",
}

TIMEFRAME_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}


@dataclass
class PairSnapshot:
    symbol: str
    market_id: str
    quote_volume: float
    last_price: float
    mark_price: float
    funding_rate: float
    bid: float
    ask: float
    spread_pct: float
    min_notional: float = 5.0


class BinanceFuturesClient:
    """Async Binance USDT-M perpetual futures market data client."""

    def __init__(self, cache_ttl_sec: int = 30, max_concurrency: int = 10) -> None:
        self.exchange = ccxt.binanceusdm(
            {
                "enableRateLimit": True,
                "timeout": 15000,
                "options": {"defaultType": "future"},
            }
        )
        self._cache_ttl_sec = cache_ttl_sec
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._ohlcv_cache: dict[tuple[str, str, int], tuple[float, pd.DataFrame]] = {}
        self._markets_loaded = False

    async def connect(self) -> None:
        if not self._markets_loaded:
            try:
                await self.exchange.load_markets()
            except (ccxt.NetworkError, ccxt.RequestTimeout):
                await asyncio.sleep(1.0)
                await self.exchange.load_markets()
            self._markets_loaded = True

    async def close(self) -> None:
        await self.exchange.close()

    def get_min_notional(self, symbol: str, last_price: float = 0.0) -> float:
        mkt = self.exchange.markets.get(symbol, {}) if self._markets_loaded else {}
        limits = mkt.get("limits", {})
        min_cost = float((limits.get("cost") or {}).get("min") or 5.0)
        min_amt = float((limits.get("amount") or {}).get("min") or 0.0)
        if last_price > 0 and min_amt > 0:
            return max(min_cost, min_amt * last_price)
        return max(5.0, min_cost)

    def _is_active_usdt_perp(self, market: dict[str, Any]) -> bool:
        if not market.get("active", False):
            return False
        if not market.get("swap", False):
            return False
        if market.get("quote") != "USDT" or market.get("settle") != "USDT":
            return False
        contract_type = market.get("info", {}).get("contractType")
        if contract_type and contract_type != "PERPETUAL":
            return False
        return True

    def resolve_symbol(self, query: str) -> str | None:
        """Normalizes inputs like BTC, btcusdt, BTC/USDT, BTC/USDT:USDT to valid perp symbol."""
        if not self._markets_loaded:
            return None
        cleaned = query.strip().upper().replace("-", "/")
        if not cleaned:
            return None

        # Exact match first
        if cleaned in self.exchange.markets and self._is_active_usdt_perp(self.exchange.markets[cleaned]):
            return cleaned

        # Strip :USDT or /USDT suffixes to get base or market id
        if ":" in cleaned:
            cleaned_base = cleaned.split(":")[0]
        else:
            cleaned_base = cleaned

        if "/" in cleaned_base:
            base, quote = cleaned_base.split("/", 1)
            candidate = f"{base}/{quote}:USDT"
            if candidate in self.exchange.markets and self._is_active_usdt_perp(self.exchange.markets[candidate]):
                return candidate

        raw_no_slash = cleaned_base.replace("/", "")
        if raw_no_slash.endswith("USDT"):
            base = raw_no_slash[:-4]
        else:
            base = raw_no_slash

        candidate = f"{base}/USDT:USDT"
        if candidate in self.exchange.markets and self._is_active_usdt_perp(self.exchange.markets[candidate]):
            return candidate

        # Fallback match against Binance market id (e.g. BTCUSDT)
        for sym, mkt in self.exchange.markets.items():
            if self._is_active_usdt_perp(mkt) and mkt.get("id") == raw_no_slash:
                return sym
        return None

    async def fetch_universe_snapshot(
        self,
        top_n: int = 60,
        min_quote_volume_usdt: float = 0.0,
    ) -> list[PairSnapshot]:
        """Stage 1 bulk discovery using 3 REST calls."""
        await self.connect()

        async def _bulk() -> tuple[Any, Any, Any]:
            return await asyncio.gather(
                self.exchange.fetch_tickers(),
                self.exchange.fapiPublicGetPremiumIndex(),
                self.exchange.fapiPublicGetTickerBookTicker(),
            )

        try:
            tickers, premium_list, book_list = await _bulk()
        except (ccxt.NetworkError, ccxt.RequestTimeout):
            await asyncio.sleep(1.0)
            tickers, premium_list, book_list = await _bulk()

        premium_by_id: dict[str, dict[str, Any]] = {}
        if isinstance(premium_list, list):
            for item in premium_list:
                if "symbol" in item:
                    premium_by_id[item["symbol"]] = item

        book_by_id: dict[str, dict[str, Any]] = {}
        if isinstance(book_list, list):
            for item in book_list:
                if "symbol" in item:
                    book_by_id[item["symbol"]] = item

        candidates: list[PairSnapshot] = []
        btc_snapshot: PairSnapshot | None = None

        for sym, mkt in self.exchange.markets.items():
            if not self._is_active_usdt_perp(mkt):
                continue
            base = str(mkt.get("base", "")).upper()
            if base in STABLECOIN_BASES:
                continue

            ticker = tickers.get(sym)
            if not ticker:
                continue
            quote_vol = float(ticker.get("quoteVolume") or 0.0)
            last_price = float(ticker.get("last") or ticker.get("close") or 0.0)
            if last_price <= 0:
                continue

            market_id = str(mkt.get("id", ""))
            prem = premium_by_id.get(market_id, {})
            book = book_by_id.get(market_id, {})

            mark_price = float(prem.get("markPrice") or last_price)
            funding_rate = float(prem.get("lastFundingRate") or 0.0)
            bid = float(book.get("bidPrice") or ticker.get("bid") or last_price)
            ask = float(book.get("askPrice") or ticker.get("ask") or last_price)
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last_price
            spread_pct = max(0.0, (ask - bid) / mid) if mid > 0 else 0.0

            snap = PairSnapshot(
                symbol=sym,
                market_id=market_id,
                quote_volume=quote_vol,
                last_price=last_price,
                mark_price=mark_price,
                funding_rate=funding_rate,
                bid=bid,
                ask=ask,
                spread_pct=spread_pct,
                min_notional=self.get_min_notional(sym, last_price),
            )
            if sym == "BTC/USDT:USDT":
                btc_snapshot = snap
            if quote_vol < min_quote_volume_usdt and sym != "BTC/USDT:USDT":
                continue
            candidates.append(snap)

        candidates.sort(key=lambda x: x.quote_volume, reverse=True)
        selected = candidates[:top_n]
        if btc_snapshot and all(s.symbol != "BTC/USDT:USDT" for s in selected):
            selected.insert(0, btc_snapshot)
            selected = selected[:top_n]
        return selected

    async def fetch_pair_snapshot(self, symbol: str) -> PairSnapshot | None:
        """Fetch Stage 1 snapshot for a single resolved symbol."""
        await self.connect()
        mkt = self.exchange.markets.get(symbol)
        if not mkt or not self._is_active_usdt_perp(mkt):
            return None
        market_id = str(mkt.get("id", ""))
        async def _snap_calls() -> tuple[Any, Any, Any]:
            return await asyncio.gather(
                self.exchange.fetch_ticker(symbol),
                self.exchange.fapiPublicGetPremiumIndex({"symbol": market_id}),
                self.exchange.fapiPublicGetTickerBookTicker({"symbol": market_id}),
            )

        try:
            ticker, prem, book = await _snap_calls()
        except (ccxt.NetworkError, ccxt.RequestTimeout):
            await asyncio.sleep(1.0)
            ticker, prem, book = await _snap_calls()

        last_price = float(ticker.get("last") or ticker.get("close") or 0.0)
        mark_price = float(prem.get("markPrice") or last_price)
        funding_rate = float(prem.get("lastFundingRate") or 0.0)
        bid = float(book.get("bidPrice") or ticker.get("bid") or last_price)
        ask = float(book.get("askPrice") or ticker.get("ask") or last_price)
        mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last_price
        spread_pct = max(0.0, (ask - bid) / mid) if mid > 0 else 0.0

        return PairSnapshot(
            symbol=symbol,
            market_id=market_id,
            quote_volume=float(ticker.get("quoteVolume") or 0.0),
            last_price=last_price,
            mark_price=mark_price,
            funding_rate=funding_rate,
            bid=bid,
            ask=ask,
            spread_pct=spread_pct,
            min_notional=self.get_min_notional(symbol, last_price),
        )

    @staticmethod
    def _rows_to_df(rows: list[list[float]]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype("float64")
        return df

    async def fetch_ohlcv_df(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 250,
        since: int | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Stage 2 throttled OHLCV fetch with TTL cache."""
        await self.connect()
        cache_key = (symbol, timeframe, limit)
        now = time.monotonic()
        if use_cache and since is None and cache_key in self._ohlcv_cache:
            ts, cached_df = self._ohlcv_cache[cache_key]
            if now - ts < self._cache_ttl_sec:
                return cached_df.copy()

        async with self._semaphore:
            try:
                rows = await self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
            except (ccxt.NetworkError, ccxt.RequestTimeout):
                await asyncio.sleep(1.0)
                rows = await self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        df = self._rows_to_df(rows)
        if use_cache and since is None and not df.empty:
            self._ohlcv_cache[cache_key] = (now, df)
            self._prune_ohlcv_cache(now)
        return df.copy()

    def _prune_ohlcv_cache(self, now: float | None = None) -> None:
        if len(self._ohlcv_cache) <= 250:
            return
        ts_now = time.monotonic() if now is None else now
        expired = [k for k, (ts, _) in self._ohlcv_cache.items() if ts_now - ts >= self._cache_ttl_sec]
        for k in expired:
            self._ohlcv_cache.pop(k, None)
        if len(self._ohlcv_cache) > 500:
            oldest = sorted(self._ohlcv_cache.items(), key=lambda x: x[1][0])[: len(self._ohlcv_cache) - 500]
            for k, _ in oldest:
                self._ohlcv_cache.pop(k, None)

    async def fetch_ohlcv_paginated(self, symbol: str, timeframe: str, total_bars: int) -> pd.DataFrame:
        """Fetches >1000 historical OHLCV bars cleanly in batches (Binance caps since-queries at 1000)."""
        await self.connect()
        if total_bars <= 1000:
            return await self.fetch_ohlcv_df(symbol, timeframe, limit=total_bars, use_cache=False)

        tf_ms = TIMEFRAME_MS[timeframe]
        now_ms = int(time.time() * 1000)
        since_ms = now_ms - (total_bars + 20) * tf_ms
        all_rows: list[list[float]] = []
        max_iters = (total_bars // 900) + 5

        for _ in range(max_iters):
            if since_ms >= now_ms:
                break
            async with self._semaphore:
                batch = await self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=1000)
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = int(batch[-1][0])
            if last_ts < since_ms or last_ts >= now_ms - tf_ms:
                break
            since_ms = last_ts + tf_ms

        df = self._rows_to_df(all_rows)
        if len(df) > total_bars:
            df = df.iloc[-total_bars:]
        return df

    async def fetch_derivatives_context(
        self,
        symbol: str,
        market_id: str,
        funding_rate: float,
        spread_pct: float,
    ) -> DerivativesSnapshot:
        """Stage 3 targeted coin-denominated OI delta, taker ratio & orderbook imbalance."""
        await self.connect()
        oi_15m: float | None = None
        oi_1h: float | None = None
        oi_3h: float | None = None
        taker_ratio_1h: float | None = None
        ob_imb: float | None = None

        async def _get_oi_5m() -> None:
            nonlocal oi_15m, oi_1h
            try:
                async with self._semaphore:
                    hist = await self.exchange.fapiDataGetOpenInterestHist(
                        {"symbol": market_id, "period": "5m", "limit": 13}
                    )
                if isinstance(hist, list) and len(hist) >= 4:
                    vals = [
                        float(item.get("sumOpenInterest") or item.get("sumOpenInterestValue") or 0.0)
                        for item in hist
                    ]
                    latest = vals[-1]
                    if latest > 0 and vals[-4] > 0:
                        oi_15m = ((latest - vals[-4]) / vals[-4]) * 100.0
                    if latest > 0 and len(vals) >= 13 and vals[0] > 0 and oi_1h is None:
                        oi_1h = ((latest - vals[0]) / vals[0]) * 100.0
            except Exception:
                pass

        async def _get_oi_1h() -> None:
            nonlocal oi_1h, oi_3h
            try:
                async with self._semaphore:
                    hist = await self.exchange.fapiDataGetOpenInterestHist(
                        {"symbol": market_id, "period": "1h", "limit": 5}
                    )
                if isinstance(hist, list) and len(hist) >= 2:
                    vals = [
                        float(item.get("sumOpenInterest") or item.get("sumOpenInterestValue") or 0.0)
                        for item in hist
                    ]
                    latest = vals[-1]
                    if latest > 0 and vals[-2] > 0:
                        oi_1h = ((latest - vals[-2]) / vals[-2]) * 100.0
                    if latest > 0 and len(vals) >= 4 and vals[-4] > 0:
                        oi_3h = ((latest - vals[-4]) / vals[-4]) * 100.0
            except Exception:
                pass

        async def _get_taker_1h() -> None:
            nonlocal taker_ratio_1h
            try:
                async with self._semaphore:
                    rows = await self.exchange.fapiDataGetTakerlongshortRatio(
                        {"symbol": market_id, "period": "1h", "limit": 2}
                    )
                if isinstance(rows, list) and rows:
                    val = float(rows[-1].get("buySellRatio") or 0.0)
                    if val > 0:
                        taker_ratio_1h = val
            except Exception:
                pass

        async def _get_ob() -> None:
            nonlocal ob_imb
            try:
                async with self._semaphore:
                    ob = await self.exchange.fetch_order_book(symbol, limit=20)
                bid_val = sum(float(p) * float(q) for p, q in ob.get("bids", [])[:20])
                ask_val = sum(float(p) * float(q) for p, q in ob.get("asks", [])[:20])
                total = bid_val + ask_val
                if total > 0:
                    ob_imb = (bid_val - ask_val) / total
            except Exception:
                pass

        await asyncio.gather(_get_oi_5m(), _get_oi_1h(), _get_taker_1h(), _get_ob())
        return DerivativesSnapshot(
            funding_rate=funding_rate,
            spread_pct=spread_pct,
            oi_delta_15m_pct=oi_15m,
            oi_delta_1h_pct=oi_1h,
            oi_delta_3h_pct=oi_3h,
            taker_buy_sell_ratio_1h=taker_ratio_1h,
            orderbook_imbalance=ob_imb,
        )

    def format_amount(self, symbol: str, amount: float) -> str:
        try:
            if self._markets_loaded and symbol in self.exchange.markets and amount > 0:
                return str(self.exchange.amount_to_precision(symbol, amount))
        except Exception:
            pass
        if amount >= 100:
            return f"{amount:.1f}"
        if amount >= 1:
            return f"{amount:.3f}"
        return f"{amount:.5f}"

    def format_price(self, symbol: str, price: float) -> str:
        try:
            if self._markets_loaded and symbol in self.exchange.markets:
                return str(self.exchange.price_to_precision(symbol, price))
        except Exception:
            pass
        if price >= 100:
            return f"{price:.2f}"
        if price >= 1:
            return f"{price:.4f}"
        return f"{price:.6f}"
