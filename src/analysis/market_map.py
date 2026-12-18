from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import time
from typing import Literal

import numpy as np
import pandas as pd

LIQ_WS_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"
LEVERAGE_TIERS: tuple[tuple[int, float], ...] = ((10, 0.8), (25, 1.2), (50, 1.0))


@dataclass
class RsiHeatmapEntry:
    symbol: str
    rsi_1h: float
    rsi_1h_pct: float
    rsi_15m: float
    rsi_15m_pct: float

    @property
    def spread(self) -> float:
        return self.rsi_1h_pct - self.rsi_15m_pct


@dataclass
class RsiHeatmap:
    entries: dict[str, RsiHeatmapEntry] = field(default_factory=dict)
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    total_pairs: int = 0

    def get(self, symbol: str) -> RsiHeatmapEntry | None:
        return self.entries.get(symbol)

    def hottest(self, n: int = 6) -> list[RsiHeatmapEntry]:
        return sorted(self.entries.values(), key=lambda e: e.rsi_1h, reverse=True)[:n]

    def coldest(self, n: int = 6) -> list[RsiHeatmapEntry]:
        return sorted(self.entries.values(), key=lambda e: e.rsi_1h)[:n]

    def leader_pullbacks(
        self,
        min_1h_pct: float = 60.0,
        max_15m_pct: float = 55.0,
        limit: int = 6,
    ) -> tuple[list[RsiHeatmapEntry], list[RsiHeatmapEntry]]:
        longs = [
            e for e in self.entries.values() if e.rsi_1h_pct >= min_1h_pct and e.rsi_15m_pct <= max_15m_pct
        ]
        shorts = [
            e
            for e in self.entries.values()
            if e.rsi_1h_pct <= (100.0 - min_1h_pct) and e.rsi_15m_pct >= (100.0 - max_15m_pct)
        ]
        longs.sort(key=lambda e: e.spread, reverse=True)
        shorts.sort(key=lambda e: e.spread)
        return longs[:limit], shorts[:limit]


def compute_rsi_heatmap(
    e1h_map: dict[str, pd.DataFrame],
    e15_map: dict[str, pd.DataFrame],
) -> RsiHeatmap:
    """Computes cross-sectional 1h and 15m RSI14 percentile ranks (0-100) from closed bars."""
    r1h_vals: dict[str, float] = {}
    r15_vals: dict[str, float] = {}
    for sym in set(e1h_map) & set(e15_map):
        df1h = e1h_map[sym]
        df15 = e15_map[sym]
        if df1h.empty or df15.empty or "rsi14" not in df1h.columns or "rsi14" not in df15.columns:
            continue
        v1 = df1h["rsi14"].iloc[-1]
        v15 = df15["rsi14"].iloc[-1]
        if pd.notna(v1) and pd.notna(v15):
            r1h_vals[sym] = float(v1)
            r15_vals[sym] = float(v15)

    if not r1h_vals:
        return RsiHeatmap()

    s1h = pd.Series(r1h_vals).rank(pct=True) * 100.0
    s15 = pd.Series(r15_vals).rank(pct=True) * 100.0
    entries = {
        sym: RsiHeatmapEntry(
            symbol=sym,
            rsi_1h=r1h_vals[sym],
            rsi_1h_pct=float(s1h[sym]),
            rsi_15m=r15_vals[sym],
            rsi_15m_pct=float(s15[sym]),
        )
        for sym in r1h_vals
    }
    return RsiHeatmap(entries=entries, updated_at=datetime.now(timezone.utc), total_pairs=len(entries))


@dataclass
class LiquidationZone:
    price: float
    weight: float
    side: Literal["LONG_LIQ", "SHORT_LIQ"]


@dataclass
class LiquidationMap:
    long_zones: list[LiquidationZone] = field(default_factory=list)
    short_zones: list[LiquidationZone] = field(default_factory=list)

    def nearest_trap(
        self,
        direction: Literal["LONG", "SHORT"],
        entry: float,
        sl_dist: float,
    ) -> LiquidationZone | None:
        if entry <= 0 or sl_dist <= 0:
            return None
        if direction == "LONG":
            lo_b, hi_b = entry - 1.5 * sl_dist, entry - 0.3 * sl_dist
            hits = [z for z in self.long_zones if lo_b <= z.price <= hi_b]
        else:
            lo_b, hi_b = entry + 0.3 * sl_dist, entry + 1.5 * sl_dist
            hits = [z for z in self.short_zones if lo_b <= z.price <= hi_b]
        if not hits:
            return None
        return max(hits, key=lambda z: z.weight)

    def nearest_magnet(
        self,
        direction: Literal["LONG", "SHORT"],
        entry: float,
        sl_dist: float,
    ) -> LiquidationZone | None:
        if entry <= 0 or sl_dist <= 0:
            return None
        if direction == "LONG":
            lo_b, hi_b = entry + 0.5 * sl_dist, entry + 3.5 * sl_dist
            hits = [z for z in self.short_zones if lo_b <= z.price <= hi_b]
        else:
            lo_b, hi_b = entry - 3.5 * sl_dist, entry - 0.5 * sl_dist
            hits = [z for z in self.long_zones if lo_b <= z.price <= hi_b]
        if not hits:
            return None
        return max(hits, key=lambda z: z.weight)


def _bin_levels(
    raw: list[tuple[float, float]],
    side: Literal["LONG_LIQ", "SHORT_LIQ"],
    bin_pct: float = 0.0045,
    min_weight: float = 1.2,
    max_zones: int = 5,
) -> list[LiquidationZone]:
    if not raw:
        return []
    raw.sort(key=lambda x: x[0])
    clusters: list[tuple[float, float]] = []
    cur_w_sum = raw[0][1]
    cur_pw_sum = raw[0][0] * raw[0][1]
    anchor = raw[0][0]
    for price, weight in raw[1:]:
        if anchor > 0 and (price - anchor) / anchor <= bin_pct:
            cur_w_sum += weight
            cur_pw_sum += price * weight
        else:
            clusters.append((cur_pw_sum / cur_w_sum, cur_w_sum))
            anchor = price
            cur_w_sum = weight
            cur_pw_sum = price * weight
    clusters.append((cur_pw_sum / cur_w_sum, cur_w_sum))
    zones = [LiquidationZone(price=p, weight=w, side=side) for p, w in clusters if w >= min_weight]
    zones.sort(key=lambda z: z.weight, reverse=True)
    return zones[:max_zones]


def estimate_liquidation_map(
    df_1h: pd.DataFrame,
    current_price: float,
    lookback: int = 72,
    bin_pct: float = 0.0045,
) -> LiquidationMap:
    """Zero-lookahead local estimated liquidation map from confirmed 1h pivots & leverage tiers."""
    n = len(df_1h)
    if n < 5 or current_price <= 0:
        return LiquidationMap()

    start = max(1, n - 1 - lookback)
    hi = df_1h["high"].to_numpy(dtype=float)
    lo = df_1h["low"].to_numpy(dtype=float)
    vol = df_1h["volume"].to_numpy(dtype=float)
    med_vol = float(np.median(vol[start:n])) if n > start else 0.0
    if med_vol <= 0:
        return LiquidationMap()

    raw_long: list[tuple[float, float]] = []
    raw_short: list[tuple[float, float]] = []
    # Pivots confirmed strictly by bar k+1 <= n-1
    for k in range(start + 1, n - 1):
        rel_vol = vol[k] / med_vol
        if rel_vol < 0.9:
            continue
        w_base = min(3.5, rel_vol)
        if lo[k] < lo[k - 1] and lo[k] <= lo[k + 1]:
            for lev, t_w in LEVERAGE_TIERS:
                lvl = lo[k] * (1.0 - 0.9 / lev)
                if 0 < lvl < current_price:
                    raw_long.append((lvl, w_base * t_w))
        if hi[k] > hi[k - 1] and hi[k] >= hi[k + 1]:
            for lev, t_w in LEVERAGE_TIERS:
                lvl = hi[k] * (1.0 + 0.9 / lev)
                if lvl > current_price:
                    raw_short.append((lvl, w_base * t_w))

    return LiquidationMap(
        long_zones=_bin_levels(raw_long, "LONG_LIQ", bin_pct=bin_pct),
        short_zones=_bin_levels(raw_short, "SHORT_LIQ", bin_pct=bin_pct),
    )


@dataclass
class LiveLiqStats:
    long_15m_usd: float = 0.0
    short_15m_usd: float = 0.0
    long_1h_usd: float = 0.0
    short_1h_usd: float = 0.0
    connected: bool = False


class LiveLiquidationTracker:
    """Read-only rolling listener for Binance Futures public !forceOrder@arr stream."""

    def __init__(self, max_window_sec: int = 3600) -> None:
        self._max_window = max_window_sec
        self._events: dict[str, deque[tuple[float, str, float]]] = {}
        self.connected: bool = False
        self._task: asyncio.Task[None] | None = None

    def record_event(self, market_id: str, side: str, usd_val: float, now_ts: float | None = None) -> None:
        if usd_val <= 0:
            return
        ts = now_ts if now_ts is not None else time.time()
        # Binance forceOrder side: SELL = long liquidated, BUY = short liquidated
        liq_side = "LONG" if side.upper() == "SELL" else "SHORT"
        q = self._events.setdefault(market_id.upper(), deque())
        q.append((ts, liq_side, usd_val))
        self._prune_deque(q, ts)

    def _prune_deque(self, q: deque[tuple[float, str, float]], now_ts: float) -> None:
        cutoff = now_ts - self._max_window
        while q and q[0][0] < cutoff:
            q.popleft()

    def get_stats(self, market_id: str, now_ts: float | None = None) -> LiveLiqStats:
        ts = now_ts if now_ts is not None else time.time()
        q = self._events.get(market_id.upper())
        if not q:
            return LiveLiqStats(connected=self.connected)
        self._prune_deque(q, ts)
        cut_15m = ts - 900
        l15 = s15 = l1h = s1h = 0.0
        for ev_ts, liq_side, usd in q:
            if liq_side == "LONG":
                l1h += usd
                if ev_ts >= cut_15m:
                    l15 += usd
            else:
                s1h += usd
                if ev_ts >= cut_15m:
                    s15 += usd
        return LiveLiqStats(
            long_15m_usd=l15,
            short_15m_usd=s15,
            long_1h_usd=l1h,
            short_1h_usd=s1h,
            connected=self.connected,
        )

    def top_liquidated(self, window_sec: int = 3600, n: int = 5, now_ts: float | None = None) -> list[tuple[str, float, float]]:
        """Returns [(market_id, long_usd, short_usd)] sorted by total USD descending."""
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - window_sec
        totals: list[tuple[str, float, float]] = []
        for mid, q in list(self._events.items()):
            self._prune_deque(q, ts)
            if not q:
                self._events.pop(mid, None)
                continue
            lu = sum(u for t, s, u in q if t >= cutoff and s == "LONG")
            su = sum(u for t, s, u in q if t >= cutoff and s == "SHORT")
            if lu + su > 0:
                totals.append((mid, lu, su))
        totals.sort(key=lambda x: x[1] + x[2], reverse=True)
        return totals[:n]

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self.connected = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _run_loop(self) -> None:
        import aiohttp

        backoff = 2.0
        while True:
            try:
                timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=90)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.ws_connect(LIQ_WS_URL, heartbeat=30) as ws:
                        self.connected = True
                        backoff = 2.0
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            payload = json.loads(msg.data)
                            order = payload.get("o") if isinstance(payload, dict) else None
                            if not isinstance(order, dict):
                                continue
                            mid = str(order.get("s", ""))
                            side = str(order.get("S", ""))
                            qty = float(order.get("l") or order.get("z") or order.get("q") or 0.0)
                            price = float(order.get("ap") or order.get("p") or 0.0)
                            if mid and side and qty > 0 and price > 0:
                                self.record_event(mid, side, qty * price)
            except asyncio.CancelledError:
                self.connected = False
                raise
            except Exception:
                self.connected = False
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)
