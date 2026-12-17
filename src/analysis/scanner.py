from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import pandas as pd

from src.analysis.indicators import enrich_indicators
from src.analysis.scorer import (
    BtcRegime,
    DerivativesSnapshot,
    SetupSignal,
    evaluate_btc_regime,
    evaluate_symbol_setup,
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


@dataclass
class SingleScanOutput:
    symbol: str | None
    btc_regime: BtcRegime | None
    plan: TradePlan | None
    df_5m: pd.DataFrame | None = None
    diagnostics_tr: list[str] = field(default_factory=list)


async def scan_universe(
    client: BinanceFuturesClient,
    settings: Settings,
    progress_cb: ProgressCallback | None = None,
) -> UniverseScanOutput:
    """3-stage async scanner: bulk discovery -> throttled MTF OHLCV -> targeted OI/OB enrichment."""
    universe = await client.fetch_universe_snapshot(top_n=settings.top_n_pairs)
    total = len(universe)

    btc_5m, btc_15m, btc_1h = await asyncio.gather(
        client.fetch_ohlcv_df("BTC/USDT:USDT", "5m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "15m", limit=250),
        client.fetch_ohlcv_df("BTC/USDT:USDT", "1h", limit=250),
    )
    btc_regime = evaluate_btc_regime(btc_5m, btc_15m, btc_1h=btc_1h, drop_live_bar=True)

    # Relax score threshold slightly in Stage 2 before OI/OB bonus points are added
    stage2_settings = settings.model_copy(update={"min_signal_score": max(40, settings.min_signal_score - 12)})

    done_count = 0
    done_lock = asyncio.Lock()
    market_pulse: list[tuple[float, str]] = []

    async def _eval_stage2(pair: PairSnapshot) -> tuple[PairSnapshot, pd.DataFrame, pd.DataFrame, pd.DataFrame, SetupSignal] | None:
        nonlocal done_count
        try:
            if pair.spread_pct > settings.max_spread_pct:
                return None
            if pair.symbol == "BTC/USDT:USDT":
                df5, df15, df1h = btc_5m, btc_15m, btc_1h
            else:
                df5, df15, df1h = await asyncio.gather(
                    client.fetch_ohlcv_df(pair.symbol, "5m", limit=250),
                    client.fetch_ohlcv_df(pair.symbol, "15m", limit=250),
                    client.fetch_ohlcv_df(pair.symbol, "1h", limit=250),
                )
            base_deriv = DerivativesSnapshot(funding_rate=pair.funding_rate, spread_pct=pair.spread_pct)
            res = evaluate_symbol_setup(
                symbol=pair.symbol,
                df_5m=df5,
                df_15m=df15,
                df_1h=df1h,
                live_price=pair.last_price,
                btc_regime=btc_regime,
                deriv=base_deriv,
                settings=stage2_settings,
                drop_live_bar=True,
            )
            if len(df15) >= 210:
                e15_tmp = enrich_indicators(df15, drop_live_bar=True)
                adx15 = float(e15_tmp["adx14"].iloc[-1])
                vwap_d = float(e15_tmp["vwap_dist_atr"].iloc[-1]) if pd.notna(e15_tmp["vwap_dist_atr"].iloc[-1]) else 0.0
                heat = adx15 + abs(vwap_d) * 5.0
                market_pulse.append((heat, f"{pair.symbol} (15d ADX: {adx15:.1f} | VWAP sapma: {vwap_d:+.2f}x ATR)"))
            if res.signal is not None:
                return (pair, df5, df15, df1h, res.signal)
            return None
        except Exception:
            return None
        finally:
            async with done_lock:
                done_count += 1
                if progress_cb and (done_count % 5 == 0 or done_count == total):
                    await progress_cb(done_count, total)

    stage2_raw = await asyncio.gather(*(_eval_stage2(p) for p in universe))
    shortlist = [item for item in stage2_raw if item is not None]
    shortlist.sort(key=lambda x: x[4].score, reverse=True)
    shortlist = shortlist[:8]

    async def _enrich_stage3(
        item: tuple[PairSnapshot, pd.DataFrame, pd.DataFrame, pd.DataFrame, SetupSignal]
    ) -> tuple[TradePlan | None, str | None]:
        pair, df5, df15, df1h, _ = item
        deriv = await client.fetch_derivatives_context(
            symbol=pair.symbol,
            market_id=pair.market_id,
            funding_rate=pair.funding_rate,
            spread_pct=pair.spread_pct,
        )
        res = evaluate_symbol_setup(
            symbol=pair.symbol,
            df_5m=df5,
            df_15m=df15,
            df_1h=df1h,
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
        return plan, None

    stage3_results = await asyncio.gather(*(_enrich_stage3(item) for item in shortlist))
    plans: list[TradePlan] = []
    near_misses: list[str] = []
    for plan, err in stage3_results:
        if plan is not None:
            plans.append(plan)
        elif err:
            near_misses.append(err)

    plans.sort(key=lambda p: p.score, reverse=True)
    if not plans and not near_misses and market_pulse:
        market_pulse.sort(key=lambda x: x[0], reverse=True)
        near_misses = [item[1] for item in market_pulse[:3]]
    return UniverseScanOutput(
        btc_regime=btc_regime,
        scanned_count=total,
        plans=plans,
        near_misses_tr=near_misses[:5],
    )


async def scan_single_symbol(
    client: BinanceFuturesClient,
    query: str,
    settings: Settings,
) -> SingleScanOutput:
    """Deep MTF + derivatives diagnostic scan for a single pair."""
    await client.connect()
    symbol = client.resolve_symbol(query)
    if not symbol:
        return SingleScanOutput(
            symbol=None,
            btc_regime=None,
            plan=None,
            diagnostics_tr=[f"'{query}' için aktif Binance USDT-M vadeli paritesi bulunamadı."],
        )

    pair_task = client.fetch_pair_snapshot(symbol)
    btc5_task = client.fetch_ohlcv_df("BTC/USDT:USDT", "5m", limit=250)
    btc15_task = client.fetch_ohlcv_df("BTC/USDT:USDT", "15m", limit=250)
    btc1h_task = client.fetch_ohlcv_df("BTC/USDT:USDT", "1h", limit=250)
    df5_task = client.fetch_ohlcv_df(symbol, "5m", limit=250)
    df15_task = client.fetch_ohlcv_df(symbol, "15m", limit=250)
    df1h_task = client.fetch_ohlcv_df(symbol, "1h", limit=250)

    pair, btc_5m, btc_15m, btc_1h, df5, df15, df1h = await asyncio.gather(
        pair_task, btc5_task, btc15_task, btc1h_task, df5_task, df15_task, df1h_task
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
    res = evaluate_symbol_setup(
        symbol=pair.symbol,
        df_5m=df5,
        df_15m=df15,
        df_1h=df1h,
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
            diagnostics_tr=res.rejection_reasons_tr or ["Uygun scalp kurulumu bulunamadı."],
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

    return SingleScanOutput(symbol=symbol, btc_regime=btc_regime, plan=plan, df_5m=df5)
