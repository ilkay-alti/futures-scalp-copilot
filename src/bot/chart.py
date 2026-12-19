from __future__ import annotations

from io import BytesIO

import matplotlib
matplotlib.use("Agg")

import mplfinance as mpf
import pandas as pd

from src.analysis.indicators import enrich_indicators
from src.risk.planner import TradePlan


def render_signal_chart(df: pd.DataFrame, plan: TradePlan) -> BytesIO:
    """Renders dark candlestick chart (5m or 15m) with EMA20, VWAP, and labeled Entry/SL/TP levels."""
    enriched = enrich_indicators(df, drop_live_bar=True)
    plot_df = enriched.tail(60).copy()
    if plot_df.empty:
        plot_df = df.tail(60).copy()
        plot_df["ema20"] = plot_df["close"]
        plot_df["vwap"] = plot_df["close"]

    if isinstance(plot_df.index, pd.DatetimeIndex) and plot_df.index.tz is not None:
        plot_df.index = plot_df.index.tz_convert("UTC").tz_localize(None)

    if plan.signal_tf == "1h" and "ema50" in plot_df.columns:
        addplots = [
            mpf.make_addplot(plot_df["ema20"], color="#38bdf8", width=1.2),
            mpf.make_addplot(plot_df["ema50"], color="#f59e0b", width=1.2, linestyle="--"),
        ]
    else:
        addplots = [
            mpf.make_addplot(plot_df["ema20"], color="#38bdf8", width=1.2),
            mpf.make_addplot(plot_df["vwap"], color="#f59e0b", width=1.2, linestyle="--"),
        ]

    is_single_tp = plan.exit_mode in ("TBE", "FIXED") or (plan.tp_weights[1] <= 0 and plan.tp_weights[2] <= 0)
    if is_single_tp:
        line_prices = [plan.stop_loss, plan.entry_price, plan.tp1]
        line_colors = ["#ef4444", "#e5e7eb", "#22c55e"]
        line_styles = ["-", "--", "-"]
        line_widths = [1.4, 1.2, 1.3]
        tp_labels: list[tuple[str, float, str]] = [("TP", plan.tp1, "#22c55e")]
        if plan.exit_mode == "TBE" and plan.be_trigger_price > 0:
            line_prices.append(plan.be_trigger_price)
            line_colors.append("#f59e0b")
            line_styles.append(":")
            line_widths.append(1.1)
            tp_labels.append(("+1R Kilit", plan.be_trigger_price, "#f59e0b"))
    else:
        line_prices = [plan.stop_loss, plan.entry_price, plan.tp1, plan.tp2, plan.tp3]
        line_colors = ["#ef4444", "#e5e7eb", "#22c55e", "#10b981", "#059669"]
        line_styles = ["-", "--", ":", ":", "-."]
        line_widths = [1.4, 1.2, 1.1, 1.2, 1.2]
        tp_labels = [
            ("TP1", plan.tp1, "#22c55e"),
            ("TP2", plan.tp2, "#10b981"),
            ("TP3", plan.tp3, "#059669"),
        ]
    extra_labels: list[tuple[str, float, str]] = []
    if plan.entry_price > 0:
        if plan.liq_trap_price and 0.85 * plan.entry_price <= plan.liq_trap_price <= 1.15 * plan.entry_price:
            line_prices.append(plan.liq_trap_price)
            line_colors.append("#e879f9")
            line_styles.append("--")
            line_widths.append(1.1)
            extra_labels.append(("Liq Tuzak", plan.liq_trap_price, "#e879f9"))
        if plan.liq_magnet_price and 0.85 * plan.entry_price <= plan.liq_magnet_price <= 1.15 * plan.entry_price:
            line_prices.append(plan.liq_magnet_price)
            line_colors.append("#22d3ee")
            line_styles.append(":")
            line_widths.append(1.1)
            extra_labels.append(("Liq Hedef", plan.liq_magnet_price, "#22d3ee"))

    hlines = dict(
        hlines=line_prices,
        colors=line_colors,
        linestyle=line_styles,
        linewidths=line_widths,
    )

    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        rc={"font.size": 8},
    )

    direction_tr = "LONG (AL)" if plan.direction == "LONG" else "SHORT (SAT)"
    tf_tr = {"5m": "5d", "15m": "15d", "1h": "1s"}.get(plan.signal_tf, plan.signal_tf)
    title = f"{plan.symbol} | {tf_tr} | {direction_tr} | Skor: {plan.score}/100"

    buf = BytesIO()
    fig, axlist = mpf.plot(
        plot_df[["open", "high", "low", "close", "volume"]],
        type="candle",
        volume=True,
        style=style,
        addplot=addplots,
        hlines=hlines,
        title=title,
        ylabel="Fiyat (USDT)",
        ylabel_lower="Hacim",
        figsize=(10, 6),
        returnfig=True,
    )

    # Annotate price levels on the right edge of the main price axis
    ax_main = axlist[0]
    x_pos = len(plot_df) - 1
    levels = [
        ("SL", plan.stop_loss, "#ef4444"),
        ("Giriş", plan.entry_price, "#e5e7eb"),
    ] + tp_labels + extra_labels
    for label, price, color in levels:
        ax_main.text(
            x_pos + 0.4,
            price,
            f" {label}",
            color=color,
            fontsize=7.5,
            fontweight="bold",
            va="center",
            ha="left",
            clip_on=False,
        )

    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    buf.seek(0)
    return buf
