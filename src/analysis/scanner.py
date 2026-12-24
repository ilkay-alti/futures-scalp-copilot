from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import pandas as pd

from src.analysis.indicators import enrich_indicators
from src.analysis.market_map import (
    LiveLiquidationTracker,
    RsiHeatmap,
    RsiHeatmapEntry,
    compute_rsi_heatmap,
    estimate_liquidation_map,
)
from src.analysis.scorer import (
    BtcRegime,
    DerivativesSnapshot,
    Direction,
    SetupSignal,
    evaluate_btc_regime,
    evaluate_symbol_setup,
    has_1h_alpha_candidate,
    has_1h_oi_candidate,
)
from src.config import Settings
from src.exchange.binance_client import BinanceFuturesClient, PairSnapshot
from src.risk.planner import TradePlan, build_trade_plan

ProgressCallback = Callable[[int, int], Awaitable[None]]


@dataclass
class UniverseScanOutput:
    btc_regime: BtcRegime
    scanned_count: int
    plans: list[TradePlan] = field(default_factory=list)
    near_misses_tr: list[str] = field(default_factory=list)
    heatmap: RsiHeatmap | None = None


@dataclass
class SingleScanOutput:
    symbol: str | None
    btc_regime: BtcRegime | None
    plan: TradePlan | None
    df_5m: pd.DataFrame | None = None
    diagnostics_tr: list[str] = field(default_factory=list)


def _is_5m_session_blocked(btc_5m: pd.DataFrame, settings: Settings) -> bool:
    if len(btc_5m) < 2 or not isinstance(btc_5m.index, pd.DatetimeIndex):
        return False
    last_ts = btc_5m.index[-2]
    utc_ts = last_ts.tz_convert("UTC") if last_ts.tz is not None else last_ts.tz_localize("UTC")
    close_hour = (utc_ts + pd.Timedelta(minutes=5)).hour
    if settings.block_vwap_reset_hours and close_hour in (0, 1):
        return True
    if settings.enable_session_filter and not (settings.session_start_utc <= close_hour <= settings.session_end_utc):
        return True
    return False


def _expected_sl_dist(sig: SetupSignal) -> float:
    if sig.setup_type == "EXTREME_REVERSAL":
        return 1.8 * sig.atr_15m
    if sig.signal_tf == "1h":
        return 2.0 * sig.atr_1h
    return 2.0 * sig.atr_5m


def _compute_rs72_vs_btc(symbol: str, e1h: pd.DataFrame, ebtc1h: pd.DataFrame) -> float | None:
    """Zero-lookahead 72h relative return of symbol vs BTC using strictly closed 1h bars."""
    if symbol == "BTC/USDT:USDT":
        return 0.0
    if e1h.empty or ebtc1h.empty or len(e1h) < 73 or len(ebtc1h) < 73:
        return None
    try:
        c_now = float(e1h["close"].iloc[-1])
        c_prev = float(e1h["close"].iloc[-73])
        b_now = float(ebtc1h["close"].iloc[-1])
        b_prev = float(ebtc1h["close"].iloc[-73])
        if c_prev <= 0 or b_prev <= 0 or c_now <= 0 or b_now <= 0:
            return None
        return (c_now / c_prev - 1.0) - (b_now / b_prev - 1.0)
    except Exception:
        return None


def sort_plans_by_priority(plans: list[TradePlan], enable_rs72: bool = True) -> list[TradePlan]:
    """Ranks candidate plans by directional 72h RS vs BTC (when enabled), falling back to score."""
    if enable_rs72:
        plans.sort(
            key=lambda p: (
                0 if p.rs72_vs_btc is not None else 1,
                -(p.rs72_vs_btc * (1.0 if p.direction == "LONG" else -1.0)) if p.rs72_vs_btc is not None else 0.0,
                -p.score,
                p.symbol,
            )
        )
    else:
        plans.sort(
            key=lambda p: (
                -p.score,
                -abs((p.rsi_1h_pct if p.rsi_1h_pct is not None else 50.0) - (p.rsi_15m_pct if p.rsi_15m_pct is not None else 50.0)),
                p.symbol,
            )
        )
    return plans


def _apply_liq_map_and_evaluate(
    symbol: str,
    e5: pd.DataFrame,
    e15: pd.DataFrame,
    e1h: pd.DataFrame,
    live_price: float,
    btc_regime: BtcRegime,
    deriv: DerivativesSnapshot,
    settings: Settings,
    drop_live_bar: bool = True,
):
    """Two-pass exact evaluation: identifies winning setup/dir/tf first, then attaches liq trap/magnet."""
    probe = evaluate_symbol_setup(
        symbol=symbol,
        df_5m=e5,
        df_15m=e15,
        df_1h=e1h,
        live_price=live_price,
        btc_regime=btc_regime,
        deriv=deriv,
        settings=settings,
        drop_live_bar=drop_live_bar,
        precomputed=True,
    )
    if probe.signal is None:
        return probe

    sig = probe.signal
    entry = live_price if live_price > 0 else sig.signal_close
    sl_dist = _expected_sl_dist(sig)
    lmap = estimate_liquidation_map(e1h, entry, lookback=72)
    trap = lmap.nearest_trap(sig.direction, entry, sl_dist)
    magnet = lmap.nearest_magnet(sig.direction, entry, sl_dist)
    if trap is None and magnet is None:
        return probe

    deriv.liq_trap_price = trap.price if trap is not None else None
    deriv.liq_magnet_price = magnet.price if magnet is not None else None
    return evaluate_symbol_setup(
        symbol=symbol,
        df_5m=e5,
        df_15m=e15,
        df_1h=e1h,
        live_price=live_price,
        btc_regime=btc_regime,
        deriv=deriv,
        settings=settings,
        drop_live_bar=drop_live_bar,
        precomputed=True,
    )


def _needs_5m_ac(
    pair: PairSnapshot,
    e1h: pd.DataFrame,
    e15: pd.DataFrame,
    btc_regime: BtcRegime,
    hm_entry: RsiHeatmapEntry | None,
    settings: Settings,
) -> bool:
    """Fast 1h/15m + heatmap pre-filter to skip unnecessary 5m OHLCV fetches on ~80% of pairs."""
    if len(e1h) < 210 or len(e15) < 210:
        return False
    if settings.enable_setup_b_reversal:
        return True
    r1h = e1h.iloc[-1]
    r15 = e15.iloc[-1]
    c1h, e50_1h, e200_1h = float(r1h["close"]), float(r1h["ema50"]), float(r1h["ema200"])
    c15, e20_15, e50_15, e200_15 = float(r15["close"]), float(r15["ema20"]), float(r15["ema50"]), float(r15["ema200"])
    adx15 = float(r15["adx14"]) if pd.notna(r15["adx14"]) else 0.0
    only_setup_a = not settings.enable_setup_c_breakout
    if only_setup_a and adx15 < 22.0:
        return False
    is_btc = pair.symbol == "BTC/USDT:USDT"

    for direction in ("LONG", "SHORT"):
        if direction == "LONG":
            m15_ok = (c15 > e20_15 > e50_15 > e200_15) if only_setup_a else (c15 >= e50_15)
            if not (c1h > e50_1h > e200_1h and m15_ok):
                continue
            if settings.require_btc_1h_trend and btc_regime.macro_1h_bias != "BULLISH":
                continue
            if not is_btc and (btc_regime.bias == "BEARISH" or btc_regime.shock == "DUMP"):
                continue
            if pair.funding_rate > 0.0005:
                continue
            if settings.enable_rsi_heatmap_filter and hm_entry is not None:
                if not (
                    hm_entry.rsi_1h_pct >= settings.rsi_heatmap_1h_min_pct
                    and hm_entry.rsi_15m_pct <= settings.rsi_heatmap_15m_max_pct
                ):
                    continue
            return True
        else:
            m15_ok = (c15 < e20_15 < e50_15 < e200_15) if only_setup_a else (c15 <= e50_15)
            if not (c1h < e50_1h < e200_1h and m15_ok):
                continue
            if settings.require_btc_1h_trend and btc_regime.macro_1h_bias != "BEARISH":
                continue
            if not is_btc and (btc_regime.bias == "BULLISH" or btc_regime.shock == "PUMP"):
                continue
            if pair.funding_rate < -0.0005:
                continue
            if settings.enable_rsi_heatmap_filter and hm_entry is not None:
                if not (
                    hm_entry.rsi_1h_pct <= (100.0 - settings.rsi_heatmap_1h_min_pct)
                    and hm_entry.rsi_15m_pct >= (100.0 - settings.rsi_heatmap_15m_max_pct)
                ):
                    continue
            return True
    return False


async def build_market_heatmap(
    client: BinanceFuturesClient,
    settings: Settings,
    progress_cb: ProgressCallback | None = None,
) -> tuple[RsiHeatmap, BtcRegime, int]:
    """Fetches 1h/15m bars for Top-N liquid pairs and computes the cross-sectional RSI heatmap."""
    universe = await client.fetch_universe_snapshot(
        top_n=settings.top_n_pairs,
        min_quote_volume_usdt=settings.min_quote_volume_usdt,
    )
    total = len(universe)
    btc_5m, btc_15m, btc_1h = await asyncio.gather(
        client.fetch_ohlcv_df("BTC/USDT:USDT", "5m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "15m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "1h", limit=250),
    )
    ebtc15 = enrich_indicators(btc_15m, drop_live_bar=True)
    ebtc1h = enrich_indicators(btc_1h, drop_live_bar=True)
    btc_regime = evaluate_btc_regime(btc_5m, ebtc15, btc_1h=ebtc1h, drop_live_bar=True)

    e1h_map: dict[str, pd.DataFrame] = {}
    e15_map: dict[str, pd.DataFrame] = {}
    done = 0
    lock = asyncio.Lock()

    async def _fetch_pair(pair: PairSnapshot) -> None:
        nonlocal done
        try:
            if pair.symbol == "BTC/USDT:USDT":
                e15_map[pair.symbol] = ebtc15
                e1h_map[pair.symbol] = ebtc1h
                return
            df15, df1h = await asyncio.gather(
                client.fetch_ohlcv_df(pair.symbol, "15m", limit=250),
                client.fetch_ohlcv_df(pair.symbol, "1h", limit=320),
            )
            if len(df15) >= 30 and len(df1h) >= 30:
                e15_map[pair.symbol] = enrich_indicators(df15, drop_live_bar=True)
                e1h_map[pair.symbol] = enrich_indicators(df1h, drop_live_bar=True)
        except Exception:
            pass
        finally:
            async with lock:
                done += 1
                if progress_cb and (done % 10 == 0 or done == total):
                    await progress_cb(done, total)

    await asyncio.gather(*(_fetch_pair(p) for p in universe))
    return compute_rsi_heatmap(e1h_map, e15_map), btc_regime, total


async def scan_universe(
    client: BinanceFuturesClient,
    settings: Settings,
    progress_cb: ProgressCallback | None = None,
    liq_tracker: LiveLiquidationTracker | None = None,
    allowed_symbols: set[str] | None = None,
) -> UniverseScanOutput:
    """Fast 3-stage scanner: Stage 1 bulk -> Stage 2a 1h/15m RSI heatmap -> Stage 2b selective 5m -> Stage 3 OI/liq."""
    universe = await client.fetch_universe_snapshot(
        top_n=settings.top_n_pairs,
        min_quote_volume_usdt=settings.min_quote_volume_usdt,
    )
    if allowed_symbols:
        universe = [p for p in universe if p.symbol in allowed_symbols or p.symbol == "BTC/USDT:USDT"]
    total = len(universe)

    btc_5m, btc_15m, btc_1h = await asyncio.gather(
        client.fetch_ohlcv_df("BTC/USDT:USDT", "5m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "15m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "1h", limit=320),
    )
    ebtc5 = enrich_indicators(btc_5m, drop_live_bar=True)
    ebtc15 = enrich_indicators(btc_15m, drop_live_bar=True)
    ebtc1h = enrich_indicators(btc_1h, drop_live_bar=True)
    btc_regime = evaluate_btc_regime(ebtc5, ebtc15, btc_1h=ebtc1h, drop_live_bar=True)
    session_blocked = _is_5m_session_blocked(btc_5m, settings)

    # Stage 2a: 1h & 15m fetch for all pairs (for RSI heatmap + fast trend & 1h-OI pre-filter)
    e1h_map: dict[str, pd.DataFrame] = {}
    e15_map: dict[str, pd.DataFrame] = {}
    done_count = 0
    done_lock = asyncio.Lock()
    market_pulse: list[tuple[float, str]] = []

    async def _fetch_2a(pair: PairSnapshot) -> None:
        nonlocal done_count
        try:
            if pair.spread_pct > settings.max_spread_pct and pair.symbol != "BTC/USDT:USDT":
                return
            if pair.symbol == "BTC/USDT:USDT":
                e15_map[pair.symbol] = ebtc15
                e1h_map[pair.symbol] = ebtc1h
                return
            df15, df1h = await asyncio.gather(
                client.fetch_ohlcv_df(pair.symbol, "15m", limit=250),
                client.fetch_ohlcv_df(pair.symbol, "1h", limit=320),
            )
            if len(df15) >= 30 and len(df1h) >= 30:
                e15 = enrich_indicators(df15, drop_live_bar=True)
                e1h = enrich_indicators(df1h, drop_live_bar=True)
                e15_map[pair.symbol] = e15
                e1h_map[pair.symbol] = e1h
                if len(e15) >= 50:
                    adx15 = float(e15["adx14"].iloc[-1])
                    rsi1h = float(e1h["rsi14"].iloc[-1])
                    if pd.notna(adx15) and pd.notna(rsi1h):
                        heat = adx15 + abs(rsi1h - 50.0) * 0.5
                        market_pulse.append((heat, f"{pair.symbol} (1s RSI: {rsi1h:.1f} | 15d ADX: {adx15:.1f})"))
        except Exception:
            pass
        finally:
            async with done_lock:
                done_count += 1
                if progress_cb and (done_count % 10 == 0 or done_count == total):
                    await progress_cb(done_count, total)

    await asyncio.gather(*(_fetch_2a(p) for p in universe))
    heatmap = compute_rsi_heatmap(e1h_map, e15_map)

    # Stage 2b: Selective 5m fetch ONLY for pre-filtered A/C or 1h D/E/F candidates
    stage2_settings = settings.model_copy(
        update={"min_signal_score": max(40, settings.min_signal_score - 18)}
    )
    pair_by_sym = {p.symbol: p for p in universe}
    # (priority_key, pair, e5, e15, e1h)
    ShortlistItem = tuple[tuple[int, int, float], PairSnapshot, pd.DataFrame, pd.DataFrame, pd.DataFrame]

    any_5m_enabled = (
        settings.enable_setup_a_pullback
        or settings.enable_setup_b_reversal
        or settings.enable_setup_c_breakout
    )

    async def _eval_2b(sym: str) -> ShortlistItem | None:
        if allowed_symbols and sym not in allowed_symbols:
            return None
        pair = pair_by_sym.get(sym)
        if pair is None or pair.spread_pct > settings.max_spread_pct:
            return None
        e1h = e1h_map[sym]
        e15 = e15_map[sym]
        if len(e1h) < 210:
            return None
        hm_entry = heatmap.get(sym)
        needs_ac = (
            any_5m_enabled
            and len(e15) >= 210
            and (not session_blocked)
            and _needs_5m_ac(pair, e1h, e15, btc_regime, hm_entry, settings)
        )
        alpha_dirs: list[Direction] = has_1h_alpha_candidate(
            e1h, btc_regime, settings, is_btc=(sym == "BTC/USDT:USDT")
        )
        oi_dirs: list[Direction] = has_1h_oi_candidate(e1h, settings)
        if not needs_ac and not alpha_dirs and not oi_dirs:
            return None

        e5 = pd.DataFrame()
        if needs_ac:
            try:
                if sym == "BTC/USDT:USDT":
                    e5 = ebtc5
                else:
                    df5 = await client.fetch_ohlcv_df(sym, "5m", limit=250)
                    if len(df5) < 215:
                        needs_ac = False
                    else:
                        e5 = enrich_indicators(df5, drop_live_bar=True)
            except Exception:
                needs_ac = False

        spread_mag = abs(hm_entry.spread) if hm_entry is not None else 0.0
        vol_mag = float(e1h["vol_ratio"].iloc[-1]) if pd.notna(e1h["vol_ratio"].iloc[-1]) else 1.0
        ac_score = -1
        if needs_ac and not e5.empty:
            base_deriv = DerivativesSnapshot(
                funding_rate=pair.funding_rate,
                spread_pct=pair.spread_pct,
                rsi_1h_pct=hm_entry.rsi_1h_pct if hm_entry else None,
                rsi_15m_pct=hm_entry.rsi_15m_pct if hm_entry else None,
            )
            res = evaluate_symbol_setup(
                symbol=sym,
                df_5m=e5,
                df_15m=e15,
                df_1h=e1h,
                live_price=pair.last_price,
                btc_regime=btc_regime,
                deriv=base_deriv,
                settings=stage2_settings,
                drop_live_bar=True,
                precomputed=True,
            )
            if res.signal is not None:
                ac_score = res.signal.score

        if ac_score < 0 and not alpha_dirs and not oi_dirs:
            return None
        base_prio = max(ac_score, 84 if alpha_dirs else 0, 80 if oi_dirs else 0)
        prio = (1 if (alpha_dirs or ac_score >= 0) else 0, base_prio, vol_mag + spread_mag * 0.05)
        return (prio, pair, e5, e15, e1h)

    raw_2b = await asyncio.gather(*(_eval_2b(sym) for sym in e1h_map))
    shortlist = [item for item in raw_2b if item is not None]
    shortlist.sort(key=lambda x: x[0], reverse=True)
    shortlist = shortlist[:24]

    # Stage 3: Targeted coin-OI + taker + orderbook + local estimated liquidation map
    async def _enrich_stage3(item: ShortlistItem) -> tuple[TradePlan | None, str | None]:
        _, pair, e5, e15, e1h = item
        deriv = await client.fetch_derivatives_context(
            symbol=pair.symbol,
            market_id=pair.market_id,
            funding_rate=pair.funding_rate,
            spread_pct=pair.spread_pct,
        )
        hm_entry = heatmap.get(pair.symbol)
        if hm_entry is not None:
            deriv.rsi_1h_pct = hm_entry.rsi_1h_pct
            deriv.rsi_15m_pct = hm_entry.rsi_15m_pct
        if liq_tracker is not None:
            lstats = liq_tracker.get_stats(pair.market_id)
            if lstats.connected:
                deriv.liq_long_1h_usd = lstats.long_1h_usd
                deriv.liq_short_1h_usd = lstats.short_1h_usd

        res = _apply_liq_map_and_evaluate(
            symbol=pair.symbol,
            e5=e5,
            e15=e15,
            e1h=e1h,
            live_price=pair.last_price,
            btc_regime=btc_regime,
            deriv=deriv,
            settings=settings,
            drop_live_bar=True,
        )
        if res.signal is None:
            reason = res.rejection_reasons_tr[0] if res.rejection_reasons_tr else "Skor eşiği altında"
            return None, f"{pair.symbol}: {reason}"
        plan, risk_err = build_trade_plan(res.signal, settings, min_notional=pair.min_notional)
        if plan is None:
            return None, f"{pair.symbol}: {risk_err}"
        plan.rs72_vs_btc = _compute_rs72_vs_btc(pair.symbol, e1h, ebtc1h)
        return plan, None

    stage3_results = await asyncio.gather(*(_enrich_stage3(item) for item in shortlist))
    plans: list[TradePlan] = []
    near_misses: list[str] = []
    for plan, err in stage3_results:
        if plan is not None:
            plans.append(plan)
        elif err:
            near_misses.append(err)

    sort_plans_by_priority(plans, enable_rs72=settings.enable_rs72_ranking)
    if not plans and not near_misses and market_pulse:
        market_pulse.sort(key=lambda x: x[0], reverse=True)
        near_misses = [item[1] for item in market_pulse[:3]]
    return UniverseScanOutput(
        btc_regime=btc_regime,
        scanned_count=total,
        plans=plans,
        near_misses_tr=near_misses[:5],
        heatmap=heatmap,
    )


async def scan_single_symbol(
    client: BinanceFuturesClient,
    query: str,
    settings: Settings,
    heatmap: RsiHeatmap | None = None,
    liq_tracker: LiveLiquidationTracker | None = None,
) -> SingleScanOutput:
    """Deep MTF + coin-OI + taker + local liquidation map diagnostic scan for a single pair."""
    await client.connect()
    symbol = client.resolve_symbol(query)
    if not symbol:
        return SingleScanOutput(
            symbol=None,
            btc_regime=None,
            plan=None,
            diagnostics_tr=[f"'{query}' için aktif Binance USDT-M vadeli paritesi bulunamadı."],
        )

    pair, btc_5m, btc_15m, btc_1h, df5, df15, df1h = await asyncio.gather(
        client.fetch_pair_snapshot(symbol),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "5m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "15m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "1h", limit=320),
        client.fetch_ohlcv_df(symbol, "5m", limit=250),
        client.fetch_ohlcv_df(symbol, "15m", limit=250),
        client.fetch_ohlcv_df(symbol, "1h", limit=320),
    )
    btc_regime = evaluate_btc_regime(btc_5m, btc_15m, btc_1h=btc_1h, drop_live_bar=True)
    if pair is None:
        return SingleScanOutput(
            symbol=symbol,
            btc_regime=btc_regime,
            plan=None,
            df_5m=df5,
            diagnostics_tr=["Parite anlık piyasa verisi alınamadı."],
        )

    deriv = await client.fetch_derivatives_context(
        symbol=pair.symbol,
        market_id=pair.market_id,
        funding_rate=pair.funding_rate,
        spread_pct=pair.spread_pct,
    )
    if heatmap is not None:
        hm_entry = heatmap.get(pair.symbol)
        if hm_entry is not None:
            deriv.rsi_1h_pct = hm_entry.rsi_1h_pct
            deriv.rsi_15m_pct = hm_entry.rsi_15m_pct
    if liq_tracker is not None:
        lstats = liq_tracker.get_stats(pair.market_id)
        if lstats.connected:
            deriv.liq_long_1h_usd = lstats.long_1h_usd
            deriv.liq_short_1h_usd = lstats.short_1h_usd

    e5 = enrich_indicators(df5, drop_live_bar=True)
    e15 = enrich_indicators(df15, drop_live_bar=True)
    e1h = enrich_indicators(df1h, drop_live_bar=True)
    ebtc1h = enrich_indicators(btc_1h, drop_live_bar=True)
    res = _apply_liq_map_and_evaluate(
        symbol=pair.symbol,
        e5=e5,
        e15=e15,
        e1h=e1h,
        live_price=pair.last_price,
        btc_regime=btc_regime,
        deriv=deriv,
        settings=settings,
        drop_live_bar=True,
    )
    if res.signal is None:
        return SingleScanOutput(
            symbol=symbol,
            btc_regime=btc_regime,
            plan=None,
            df_5m=df5,
            diagnostics_tr=res.rejection_reasons_tr or ["Uygun kurulum bulunamadı."],
        )

    plan, risk_err = build_trade_plan(res.signal, settings, min_notional=pair.min_notional)
    if plan is None:
        return SingleScanOutput(
            symbol=symbol,
            btc_regime=btc_regime,
            plan=None,
            df_5m=df5,
            diagnostics_tr=[risk_err or "Risk parametreleri karşılanmadı."],
        )
    plan.rs72_vs_btc = _compute_rs72_vs_btc(pair.symbol, e1h, ebtc1h)
    return SingleScanOutput(symbol=symbol, btc_regime=btc_regime, plan=plan, df_5m=df5)
