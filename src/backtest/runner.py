from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.indicators import enrich_indicators
from src.analysis.scorer import (
    SETUP_NAMES_TR,
    DerivativesSnapshot,
    evaluate_btc_regime,
    evaluate_symbol_setup,
)
from src.config import Settings
from src.risk.planner import build_trade_plan

SETUP_ALIAS_MAP = {
    "ALL": None,
    "A": "TREND_PULLBACK",
    "TREND_PULLBACK": "TREND_PULLBACK",
    "B": "EXTREME_REVERSAL",
    "EXTREME_REVERSAL": "EXTREME_REVERSAL",
    "C": "MOMENTUM_BREAKOUT",
    "MOMENTUM_BREAKOUT": "MOMENTUM_BREAKOUT",
    "D": "CROWDED_SQUEEZE",
    "CROWDED_SQUEEZE": "CROWDED_SQUEEZE",
    "E": "LONG_LIQ_FLUSH",
    "LONG_LIQ_FLUSH": "LONG_LIQ_FLUSH",
    "F": "OI_EXPANSION_BREAKOUT",
    "OI_EXPANSION_BREAKOUT": "OI_EXPANSION_BREAKOUT",
}


@dataclass
class BacktestTrade:
    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: str
    setup_type: str
    score: int
    entry_price: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    outcome: str
    realized_r: float
    is_first_half: bool


@dataclass
class BacktestReport:
    symbol: str
    bars_5m: int
    trades: list[BacktestTrade] = field(default_factory=list)
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    breakeven: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_r: float = 0.0
    expectancy_r: float = 0.0
    max_drawdown_r: float = 0.0
    h1_trades: int = 0
    h1_total_r: float = 0.0
    h2_trades: int = 0
    h2_total_r: float = 0.0
    by_setup: dict[str, dict[str, Any]] = field(default_factory=dict)


def _close_ns(index: pd.DatetimeIndex, delta_minutes: int) -> np.ndarray:
    ts = index.tz_convert("UTC") if index.tz is not None else index.tz_localize("UTC")
    return (ts + pd.Timedelta(minutes=delta_minutes)).as_unit("ns").asi8


def run_backtest_on_dfs(
    symbol: str,
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    btc_5m: pd.DataFrame,
    btc_15m: pd.DataFrame,
    settings: Settings,
    setup_filter: str = "all",
    min_notional: float = 5.0,
    btc_1h: pd.DataFrame | None = None,
    rsi_1h_pct_series: pd.Series | None = None,
    rsi_15m_pct_series: pd.Series | None = None,
    enable_liq_map: bool = False,
) -> BacktestReport:
    """Runs fast zero-lookahead historical replay on preloaded 5m/15m/1h DataFrames."""
    e5 = enrich_indicators(df_5m, drop_live_bar=False)
    e15 = enrich_indicators(df_15m, drop_live_bar=False)
    e1h = enrich_indicators(df_1h, drop_live_bar=False)
    ebtc5 = enrich_indicators(btc_5m, drop_live_bar=False)
    ebtc15 = enrich_indicators(btc_15m, drop_live_bar=False)
    ebtc1h = enrich_indicators(btc_1h, drop_live_bar=False) if btc_1h is not None else None

    if len(e5) < 220 or len(e15) < 215 or len(e1h) < 215:
        return BacktestReport(symbol=symbol, bars_5m=len(e5))

    target_setup = SETUP_ALIAS_MAP.get(setup_filter.upper(), None)

    close_5m_ns = _close_ns(e5.index, 5)
    close_15m_ns = _close_ns(e15.index, 15)
    close_1h_ns = _close_ns(e1h.index, 60)
    close_btc5_ns = _close_ns(ebtc5.index, 5)
    close_btc15_ns = _close_ns(ebtc15.index, 15)
    close_btc1h_ns = _close_ns(ebtc1h.index, 60) if ebtc1h is not None else None

    # Vectorized pre-filter: skip bars that cannot trigger Setup A, B, or C
    idx15_all = np.searchsorted(close_15m_ns, close_5m_ns, side="right") - 1
    vr5 = e5["vol_ratio"].to_numpy()
    cl5 = e5["close"].to_numpy()
    dhi5 = e5["don_hi20"].to_numpy()
    dlo5 = e5["don_lo20"].to_numpy()
    e20_5 = e5["ema20"].to_numpy()
    lo5 = e5["low"].to_numpy()
    hi5 = e5["high"].to_numpy()

    setup_a_or_c = (vr5 >= 1.2) & (
        (lo5 <= e20_5 * 1.001) | (hi5 >= e20_5 * 0.999) | (cl5 > dhi5) | (cl5 < dlo5)
    )
    vr15 = e15["vol_ratio"].to_numpy()
    valid_15 = idx15_all >= 209
    safe_idx15 = np.where(valid_15, idx15_all, 0)
    setup_b_15 = valid_15 & (vr15[safe_idx15] >= 1.4)
    cand_indices = np.where(setup_a_or_c | setup_b_15)[0]

    trades: list[BacktestTrade] = []
    expiry_bars = max(12, int(settings.signal_expiry_hours * 12))
    r1h_pct_arr = (
        rsi_1h_pct_series.reindex(e1h.index).to_numpy(dtype=float) if rsi_1h_pct_series is not None else None
    )
    r15_pct_arr = (
        rsi_15m_pct_series.reindex(e15.index).to_numpy(dtype=float) if rsi_15m_pct_series is not None else None
    )
    if enable_liq_map:
        from src.analysis.market_map import estimate_liquidation_map

    n = len(e5)
    half_idx = n // 2
    busy_until = -1

    for i_np in cand_indices:
        i = int(i_np)
        if i < 210 or i >= n - 2 or i <= busy_until:
            continue

        idx15 = int(idx15_all[i])
        t_close = close_5m_ns[i]
        idx1h = int(np.searchsorted(close_1h_ns, t_close, side="right") - 1)
        idx_btc5 = int(np.searchsorted(close_btc5_ns, t_close, side="right") - 1)
        idx_btc15 = int(np.searchsorted(close_btc15_ns, t_close, side="right") - 1)

        if idx15 < 209 or idx1h < 209 or idx_btc5 < 10 or idx_btc15 < 10:
            continue

        btc1h_slice: pd.DataFrame | None = None
        if ebtc1h is not None and close_btc1h_ns is not None:
            idx_btc1h = int(np.searchsorted(close_btc1h_ns, t_close, side="right") - 1)
            if idx_btc1h >= 200:
                btc1h_slice = ebtc1h.iloc[max(0, idx_btc1h - 205) : idx_btc1h + 1]

        btc_regime = evaluate_btc_regime(
            ebtc5.iloc[max(0, idx_btc5 - 10) : idx_btc5 + 1],
            ebtc15.iloc[max(0, idx_btc15 - 10) : idx_btc15 + 1],
            btc_1h=btc1h_slice,
            drop_live_bar=False,
        )

        win5 = e5.iloc[max(0, i - 210) : i + 1]
        win15 = e15.iloc[max(0, idx15 - 210) : idx15 + 1]
        win1h = e1h.iloc[max(0, idx1h - 210) : idx1h + 1]
        entry_close = float(cl5[i])
        rp1h = float(r1h_pct_arr[idx1h]) if r1h_pct_arr is not None and not np.isnan(r1h_pct_arr[idx1h]) else None
        rp15 = float(r15_pct_arr[idx15]) if r15_pct_arr is not None and not np.isnan(r15_pct_arr[idx15]) else None
        trap_price: float | None = None
        if enable_liq_map:
            atr5_cur = float(win5["atr14"].iloc[-1])
            if atr5_cur > 0:
                lmap = estimate_liquidation_map(win1h, entry_close, lookback=72)
                guess_dir = "LONG" if float(win15["close"].iloc[-1]) >= float(win15["ema50"].iloc[-1]) else "SHORT"
                tz = lmap.nearest_trap(guess_dir, entry_close, 2.0 * atr5_cur)
                if tz is not None:
                    trap_price = tz.price
        deriv = DerivativesSnapshot(
            funding_rate=0.0,
            spread_pct=0.0002,
            rsi_1h_pct=rp1h,
            rsi_15m_pct=rp15,
            liq_trap_price=trap_price,
        )

        scan = evaluate_symbol_setup(
            symbol=symbol,
            df_5m=win5,
            df_15m=win15,
            df_1h=win1h,
            live_price=entry_close,
            btc_regime=btc_regime,
            deriv=deriv,
            settings=settings,
            drop_live_bar=False,
            precomputed=True,
        )
        if scan.signal is None:
            continue
        if target_setup and scan.signal.setup_type != target_setup:
            continue

        plan, _ = build_trade_plan(scan.signal, settings, min_notional=min_notional)
        if plan is None:
            continue

        # Simulate forward execution bar-by-bar with adaptive TP weights & conservative SL-first tie-break
        w1, w2, w3 = plan.tp_weights
        be_sl = (
            plan.entry_price * (1.0 + plan.round_trip_cost_pct)
            if plan.direction == "LONG"
            else plan.entry_price * (1.0 - plan.round_trip_cost_pct)
        )
        active_sl = plan.stop_loss
        status = "OPEN"
        realized_r = 0.0
        exit_idx = min(n - 1, i + expiry_bars)

        for j in range(i + 1, min(n, i + expiry_bars + 1)):
            high = float(hi5[j])
            low = float(lo5[j])
            sl_hit = (low <= active_sl) if plan.direction == "LONG" else (high >= active_sl)
            if sl_hit:
                if status == "OPEN":
                    status = "SL"
                    realized_r = -1.0
                elif status == "TP1_TRAIL":
                    denom = plan.sl_pct + plan.round_trip_cost_pct
                    trail_r = -(0.35 * plan.sl_pct + plan.round_trip_cost_pct) / denom if denom > 0 else -0.35
                    realized_r = round(w1 * plan.net_rr_tp1 + (1.0 - w1) * trail_r, 4)
                elif status == "TP2_BE":
                    realized_r = round(w1 * plan.net_rr_tp1 + w2 * plan.net_rr_tp2, 4)
                exit_idx = j
                break

            tp1_hit = (high >= plan.tp1) if plan.direction == "LONG" else (low <= plan.tp1)
            tp2_hit = (high >= plan.tp2) if plan.direction == "LONG" else (low <= plan.tp2)
            tp3_hit = (high >= plan.tp3) if plan.direction == "LONG" else (low <= plan.tp3)

            if status == "OPEN" and w1 > 0 and tp1_hit:
                status = "TP1_TRAIL"
                realized_r = round(w1 * plan.net_rr_tp1, 4)
                active_sl = plan.sl_after_tp1
            if (status == "TP1_TRAIL" or (status == "OPEN" and w1 == 0)) and w2 > 0 and tp2_hit:
                status = "TP2_BE"
                realized_r = round(w1 * plan.net_rr_tp1 + w2 * plan.net_rr_tp2, 4)
                if w3 <= 0:
                    exit_idx = j
                    break
                active_sl = be_sl
            if status == "TP2_BE" and w3 > 0 and tp3_hit:
                status = "TP3"
                realized_r = round(w1 * plan.net_rr_tp1 + w2 * plan.net_rr_tp2 + w3 * plan.net_rr_tp3, 4)
                exit_idx = j
                break
        else:
            last_close = float(cl5[exit_idx])
            move_pct = (
                (last_close - plan.entry_price) / plan.entry_price
                if plan.direction == "LONG"
                else (plan.entry_price - last_close) / plan.entry_price
            )
            denom = plan.sl_pct + plan.round_trip_cost_pct
            leg_r = (move_pct - plan.round_trip_cost_pct) / denom if denom > 0 else 0.0
            if status == "OPEN":
                status = "EXPIRED"
                rem_w = 1.0
            elif status == "TP1_TRAIL":
                rem_w = 1.0 - w1
            else:
                rem_w = w3
            realized_r = round(realized_r + rem_w * leg_r, 4)

        trades.append(
            BacktestTrade(
                symbol=symbol,
                entry_time=e5.index[i],
                exit_time=e5.index[exit_idx],
                direction=plan.direction,
                setup_type=plan.setup_type,
                score=plan.score,
                entry_price=plan.entry_price,
                sl=plan.stop_loss,
                tp1=plan.tp1,
                tp2=plan.tp2,
                tp3=plan.tp3,
                outcome=status,
                realized_r=realized_r,
                is_first_half=(i < half_idx),
            )
        )
        busy_until = exit_idx

    return _summarize_report(symbol, len(e5), trades)


def _summarize_report(symbol: str, bars_5m: int, trades: list[BacktestTrade]) -> BacktestReport:
    total = len(trades)
    wins = sum(1 for t in trades if t.realized_r > 0)
    losses = sum(1 for t in trades if t.realized_r < 0)
    breakeven = sum(1 for t in trades if t.realized_r == 0)
    win_rate = (wins / total * 100.0) if total else 0.0

    gross_pos = sum(t.realized_r for t in trades if t.realized_r > 0)
    gross_neg = abs(sum(t.realized_r for t in trades if t.realized_r < 0))
    if gross_neg > 0:
        profit_factor = gross_pos / gross_neg
    elif gross_pos > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    total_r = sum(t.realized_r for t in trades)
    expectancy_r = (total_r / total) if total else 0.0

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        equity += t.realized_r
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd

    h1 = [t for t in trades if t.is_first_half]
    h2 = [t for t in trades if not t.is_first_half]

    by_setup: dict[str, dict[str, Any]] = {}
    for t in trades:
        b = by_setup.setdefault(t.setup_type, {"total": 0, "wins": 0, "total_r": 0.0})
        b["total"] += 1
        if t.realized_r > 0:
            b["wins"] += 1
        b["total_r"] += t.realized_r

    return BacktestReport(
        symbol=symbol,
        bars_5m=bars_5m,
        trades=trades,
        total_trades=total,
        wins=wins,
        losses=losses,
        breakeven=breakeven,
        win_rate=win_rate,
        profit_factor=profit_factor,
        total_r=total_r,
        expectancy_r=expectancy_r,
        max_drawdown_r=max_dd,
        h1_trades=len(h1),
        h1_total_r=sum(t.realized_r for t in h1),
        h2_trades=len(h2),
        h2_total_r=sum(t.realized_r for t in h2),
        by_setup=by_setup,
    )


def simulate_portfolio_equity(
    reports: list[BacktestReport],
    initial_equity: float,
    risk_pct: float,
    max_open: int = 3,
    max_same_dir: int = 2,
) -> dict[str, Any]:
    """Chronologically simulates exit-time compounding USDT portfolio enforcing open/correlation caps."""
    all_trades = [t for r in reports for t in r.trades]
    all_trades.sort(key=lambda t: (t.entry_time, -t.score, t.symbol))

    equity = initial_equity
    peak = initial_equity
    max_dd_usdt = 0.0
    max_dd_pct = 0.0
    active: list[tuple[pd.Timestamp, str, float]] = []
    taken: list[BacktestTrade] = []
    skipped_corr = 0

    def _settle(pnl_usd: float) -> None:
        nonlocal equity, peak, max_dd_usdt, max_dd_pct
        equity += pnl_usd
        if equity > peak:
            peak = equity
        dd_usd = peak - equity
        dd_pct = (dd_usd / peak * 100.0) if peak > 0 else 0.0
        max_dd_usdt = max(max_dd_usdt, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_pct)

    for t in all_trades:
        closed_now = sorted([a for a in active if a[0] <= t.entry_time], key=lambda a: a[0])
        for _, _, pnl_usd in closed_now:
            _settle(pnl_usd)
        active = [a for a in active if a[0] > t.entry_time]

        same_dir = sum(1 for a in active if a[1] == t.direction)
        if (max_open > 0 and len(active) >= max_open) or (max_same_dir > 0 and same_dir >= max_same_dir):
            skipped_corr += 1
            continue

        risk_usd = equity * (risk_pct / 100.0)
        active.append((t.exit_time, t.direction, risk_usd * t.realized_r))
        taken.append(t)

    for _, _, pnl_usd in sorted(active, key=lambda a: a[0]):
        _settle(pnl_usd)

    wins = sum(1 for t in taken if t.realized_r > 0)
    gross_pos = sum(t.realized_r for t in taken if t.realized_r > 0)
    gross_neg = abs(sum(t.realized_r for t in taken if t.realized_r < 0))
    if gross_neg > 0:
        pf = gross_pos / gross_neg
    elif gross_pos > 0:
        pf = float("inf")
    else:
        pf = 0.0

    net_pnl = equity - initial_equity
    return_pct = (net_pnl / initial_equity * 100.0) if initial_equity > 0 else 0.0
    return {
        "initial_equity": initial_equity,
        "final_equity": equity,
        "net_pnl_usdt": net_pnl,
        "return_pct": return_pct,
        "taken_trades": len(taken),
        "skipped_corr": skipped_corr,
        "win_rate": (wins / len(taken) * 100.0) if taken else 0.0,
        "profit_factor": pf,
        "total_r": sum(t.realized_r for t in taken),
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_usdt": max_dd_usdt,
    }


async def run_backtest(
    client: Any,
    symbols: list[str],
    bars_5m: int,
    settings: Settings,
    setup_filter: str = "all",
) -> list[BacktestReport]:
    """Fetches historical MTF bars from Binance and runs backtests across symbols."""
    await client.connect()
    bars_15m = max(300, bars_5m // 3 + 220)
    bars_1h = max(300, bars_5m // 12 + 220)

    btc_5m, btc_15m, btc_1h = await asyncio.gather(
        client.fetch_ohlcv_paginated("BTC/USDT:USDT", "5m", bars_5m),
        client.fetch_ohlcv_paginated("BTC/USDT:USDT", "15m", bars_15m),
        client.fetch_ohlcv_paginated("BTC/USDT:USDT", "1h", bars_1h),
    )

    reports: list[BacktestReport] = []
    for raw_sym in symbols:
        sym = client.resolve_symbol(raw_sym)
        if not sym:
            continue
        last_price = float(btc_5m["close"].iloc[-1]) if sym == "BTC/USDT:USDT" and not btc_5m.empty else 0.0
        if sym == "BTC/USDT:USDT":
            df5, df15, df1h = btc_5m, btc_15m, btc_1h
        else:
            df5, df15, df1h = await asyncio.gather(
                client.fetch_ohlcv_paginated(sym, "5m", bars_5m),
                client.fetch_ohlcv_paginated(sym, "15m", bars_15m),
                client.fetch_ohlcv_paginated(sym, "1h", bars_1h),
            )
            if not df5.empty:
                last_price = float(df5["close"].iloc[-1])
        min_notional = client.get_min_notional(sym, last_price)
        reports.append(
            run_backtest_on_dfs(
                sym,
                df5,
                df15,
                df1h,
                btc_5m,
                btc_15m,
                settings,
                setup_filter=setup_filter,
                min_notional=min_notional,
                btc_1h=btc_1h,
            )
        )

    return reports


def _fmt_pf(pf: float) -> str:
    return "∞" if np.isinf(pf) else f"{pf:.2f}"


def format_backtest_report_tr(
    reports: list[BacktestReport],
    settings: Settings | None = None,
) -> str:
    if not reports:
        return "Geçerli sembol bulunamadığı için backtest çalıştırılamadı."

    lines = ["=== GERİYE DÖNÜK TEST RAPORU (KOMİSYON + KAYMA DAHİL) ==="]
    all_trades: list[BacktestTrade] = []
    total_bars = 0
    for r in reports:
        all_trades.extend(r.trades)
        total_bars = max(total_bars, r.bars_5m)
        lines.append(
            f"\n[{r.symbol}] ({r.bars_5m} adet 5d bar)"
            f"\n  İşlem: {r.total_trades} | Kazanç: {r.wins} | Zarar: {r.losses} | Başabaş/Süre: {r.breakeven}"
            f"\n  Kazanma Oranı: %{r.win_rate:.1f} | Profit Factor: {_fmt_pf(r.profit_factor)} | "
            f"Net R: {r.total_r:+.2f}R | İşlem Başı Beklenti: {r.expectancy_r:+.3f}R | Maks Düşüş: -{r.max_drawdown_r:.2f}R"
            f"\n  İlk Yarı (H1): {r.h1_trades} işlem ({r.h1_total_r:+.2f}R) | İkinci Yarı (H2 - Out-of-Sample): {r.h2_trades} işlem ({r.h2_total_r:+.2f}R)"
        )
        for st, stat in r.by_setup.items():
            wr = (stat["wins"] / stat["total"] * 100.0) if stat["total"] else 0.0
            name_tr = SETUP_NAMES_TR.get(st, st)  # type: ignore[arg-type]
            lines.append(f"    - {name_tr}: {stat['total']} işlem | %{wr:.1f} başarı | {stat['total_r']:+.2f}R")

    if len(reports) > 1:
        agg = _summarize_report("TOPLAM", total_bars, all_trades)
        lines.append(
            f"\n--- TOPLAM PORTFÖY ÖZETİ ---"
            f"\n  Toplam İşlem: {agg.total_trades} | Kazanma Oranı: %{agg.win_rate:.1f}"
            f"\n  Profit Factor: {_fmt_pf(agg.profit_factor)} | Toplam Net R: {agg.total_r:+.2f}R | "
            f"Beklenti: {agg.expectancy_r:+.3f}R | Maks Düşüş: -{agg.max_drawdown_r:.2f}R"
            f"\n  Dönem Tutarlılığı -> H1: {agg.h1_trades} işlem ({agg.h1_total_r:+.2f}R) | H2: {agg.h2_trades} işlem ({agg.h2_total_r:+.2f}R)"
        )
        for st, stat in agg.by_setup.items():
            wr = (stat["wins"] / stat["total"] * 100.0) if stat["total"] else 0.0
            name_tr = SETUP_NAMES_TR.get(st, st)  # type: ignore[arg-type]
            lines.append(f"    - {name_tr}: {stat['total']} işlem | %{wr:.1f} başarı | {stat['total_r']:+.2f}R")

    if settings is not None:
        sim = simulate_portfolio_equity(
            reports,
            initial_equity=settings.account_equity_usdt,
            risk_pct=settings.risk_per_trade_pct,
            max_open=settings.max_open_positions,
            max_same_dir=settings.max_same_direction_positions,
        )
        lines.append(
            f"\n--- GERÇEK KASA SİMÜLASYONU (${sim['initial_equity']:,.2f} | İşlem Riski %{settings.risk_per_trade_pct:.2f} | "
            f"Maks Açık: {settings.max_open_positions} | Aynı Yön Maks: {settings.max_same_direction_positions}) ---"
            f"\n  Açılan İşlem: {sim['taken_trades']} (Korelasyon/Limit Elendi: {sim['skipped_corr']}) | Kazanma Oranı: %{sim['win_rate']:.1f}"
            f"\n  Profit Factor: {_fmt_pf(sim['profit_factor'])} | Net R: {sim['total_r']:+.2f}R"
            f"\n  Bitiş Kasası: ${sim['final_equity']:,.2f} ({sim['net_pnl_usdt']:+,.2f}$ / %{sim['return_pct']:+.2f}) | "
            f"Maks Düşüş: -{sim['max_drawdown_usdt']:,.2f}$ (-%{sim['max_drawdown_pct']:.2f})"
        )

    return "\n".join(lines)
