from __future__ import annotations

import asyncio
from dataclasses import replace as dc_replace
from datetime import datetime, timedelta, timezone
import html
import json
import math
import time
import uuid
from typing import Any, Callable

from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonCommands,
    ReplyKeyboardMarkup,
    Update,
)
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.analysis.indicators import enrich_indicators
from src.analysis.market_map import LiveLiquidationTracker, RsiHeatmap
from src.analysis.scanner import build_market_heatmap, scan_single_symbol, scan_universe
from src.analysis.scorer import SETUP_NAMES_TR
from src.bot.chart import render_signal_chart
from src.config import Settings
from src.exchange.binance_client import BinanceFuturesClient
from src.exchange.demo_executor import BinanceDemoExecutor, DemoOrderReceipt
from src.risk.planner import TradePlan
from src.storage.journal import SignalJournal

BOT_COMMANDS = [
    BotCommand("scan", "İlk 60 pariteyi tara | Tek coin: /scan BTC"),
    BotCommand("heatmap", "1s/15d RSI ısı haritası ve lider-dip fırsatları"),
    BotCommand("portfoy", "Kasa gidişatı, net PnL ($) ve son işlemler"),
    BotCommand("open", "Açık onaylı pozisyonları ve hedefleri listele"),
    BotCommand("watch", "5d oto-tarama durumu | /watch on veya off"),
    BotCommand("risk", "Kasa ve risk ayarla | Örn: /risk 100 1.0"),
    BotCommand("close", "Açık pozisyonu kapat | Örn: /close 1"),
    BotCommand("stats", "Kurulum bazlı kazanma oranı ve R istatistiği"),
    BotCommand("durum", "Bot sağlığı, aktif kurulumlar ve son tarama"),
    BotCommand("demo", "Demo bakiye/pozisyon | /demo auto|manual|off"),
    BotCommand("live", "Canlı hesap bakiye/pozisyon | /live auto|manual|off"),
    BotCommand("kill", "ACİL: Tüm aktif emir/pozisyonları kapat"),
    BotCommand("clear", "Sohbetteki bot mesajlarını temizle"),
    BotCommand("help", "Tüm komutların açıklama ve kullanım rehberi"),
]

STATUS_LABELS_TR = {
    "OPEN": "AÇIK",
    "BE_TRAIL": "Başabaş Koruma (Stop → BE)",
    "PROFIT_TRAIL": "Kârda İz Süren Stop",
    "TRAIL_WIN": "İz Süren Stop (Kârla)",
    "TP1_TRAIL": "TP1 Alındı (Stop -0.35R)",
    "TP2_BE": "TP2 Alındı (Stop Başabaş)",
    "TP1": "Hedef (TP)",
    "TP": "Hedef (TP)",
    "TP3": "TP3 Tamamlandı",
    "BE": "Başabaş Kapandı (BE)",
    "SL": "Stop Oldu",
    "EXPIRED": "Süre Doldu",
    "MANUAL_CLOSE": "Manuel Kapatıldı",
    "CLOSED": "Borsada Kapandı",
    "REJECTED": "Reddedildi",
}


def _base_asset(symbol: str) -> str:
    return symbol.split(":")[0].split("/")[0].upper()


def _strip_k_prefix(base: str) -> str:
    for prefix in ("1000000", "1000"):
        if base.startswith(prefix) and len(base) - len(prefix) >= 2:
            return base[len(prefix) :]
    return base


def _binance_futures_url(symbol: str) -> str:
    """Official Binance Universal Link domain (opens Binance mobile app when installed, web fallback)."""
    pair = symbol.split(":")[0].replace("/", "").upper()
    return f"https://app.binance.com/en/futures/{pair}"


def _okx_futures_url(symbol: str) -> str:
    base = _strip_k_prefix(_base_asset(symbol)).lower()
    return f"https://www.okx.com/trade-swap/{base}-usdt-swap"


def _mexc_futures_url(symbol: str) -> str:
    base = _strip_k_prefix(_base_asset(symbol)).upper()
    return f"https://www.mexc.com/futures/{base}_USDT"


def _tradingview_url(symbol: str, signal_tf: str = "5m") -> str:
    pair = symbol.split(":")[0].replace("/", "").upper()
    interval = {"5m": "5", "15m": "15", "1h": "60"}.get(signal_tf, "5")
    return f"https://www.tradingview.com/chart/?symbol=BINANCE:{pair}.P&interval={interval}"


def _format_tv_pinescript(plan: TradePlan, price_fmt: Callable[[str, float], str]) -> str:
    pair = plan.symbol.split(":")[0].replace("/", "").upper()
    p = lambda v: price_fmt(plan.symbol, v)
    w1, w2, w3 = plan.tp_weights
    lines = [
        "//@version=5",
        f'indicator("{pair} {plan.direction} ({plan.signal_tf})", overlay=true)',
        f'e = hline({p(plan.entry_price)}, "Giris", color.gray, hline.style_dashed)',
        f'sl = hline({p(plan.stop_loss)}, "SL", color.red, hline.style_solid, 2)',
    ]
    if plan.exit_mode in ("TBE", "FIXED") or (w2 <= 0 and w3 <= 0):
        lines.append(f'tp = hline({p(plan.tp1)}, "TP", color.green, hline.style_solid, 2)')
        if plan.exit_mode == "TBE" and plan.be_trigger_price > 0:
            lines.append(f'hline({p(plan.be_trigger_price)}, "+1R Kar Kilidi", color.orange, hline.style_dotted)')
        lines.append("fill(e, sl, color.new(color.red, 86))")
        lines.append("fill(e, tp, color.new(color.green, 88))")
        return "\n".join(lines)
    if w1 > 0:
        lines.append(f'hline({p(plan.tp1)}, "TP1", color.lime, hline.style_dotted)')
    lines.append(f't2 = hline({p(plan.tp2)}, "TP2", color.green, hline.style_solid, 2)')
    if w3 > 0:
        lines.append(f'hline({p(plan.tp3)}, "TP3", color.teal, hline.style_dotted)')
    lines.append("fill(e, sl, color.new(color.red, 86))")
    lines.append("fill(e, t2, color.new(color.green, 88))")
    return "\n".join(lines)


def _fmt_qty(qty: float) -> str:
    if qty >= 100:
        return f"{qty:.1f}"
    if qty >= 1:
        return f"{qty:.3f}"
    return f"{qty:.5f}"


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts} UTC] {msg}", flush=True)


def _fmt_tf_tr(tf: str) -> str:
    return {"5m": "5d", "15m": "15d", "1h": "1s"}.get(tf, tf)


def _fmt_usd_compact(val: float) -> str:
    if val >= 1_000_000:
        return f"${val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"${val / 1_000:.1f}K"
    return f"${val:.0f}"


def _short_sym(sym: str) -> str:
    return sym.split(":")[0].replace("/USDT", "")


def format_signal_card_tr(
    plan: TradePlan,
    price_fmt: Callable[[str, float], str],
    amount_fmt: Callable[[str, float], str] | None = None,
) -> str:
    dir_emoji = "🟢" if plan.direction == "LONG" else "🔴"
    dir_tr = "LONG (ALIŞ)" if plan.direction == "LONG" else "SHORT (SATIŞ)"
    p = lambda val: price_fmt(plan.symbol, val)
    qty = plan.quantity_coin if plan.quantity_coin > 0 else (plan.notional_usdt / max(1e-9, plan.entry_price))
    qty_txt = amount_fmt(plan.symbol, qty) if amount_fmt is not None else _fmt_qty(qty)

    oi_parts: list[str] = []
    if plan.oi_delta_15m_pct is not None and plan.signal_tf != "1h":
        oi_parts.append(f"15d %{plan.oi_delta_15m_pct:+.2f}")
    if plan.oi_delta_1h_pct is not None:
        oi_parts.append(f"1s %{plan.oi_delta_1h_pct:+.2f}")
    if plan.oi_delta_3h_pct is not None:
        oi_parts.append(f"3s %{plan.oi_delta_3h_pct:+.2f}")
    oi_txt = " / ".join(oi_parts) if oi_parts else "Veri yok"
    tr_txt = f"{plan.taker_buy_sell_ratio_1h:.2f}" if plan.taker_buy_sell_ratio_1h is not None else "-"
    ob_txt = f"{plan.orderbook_imbalance:+.2f}" if plan.orderbook_imbalance is not None else "Veri yok"
    reasons_html = "\n".join(f"• {html.escape(r)}" for r in plan.reasons_tr)

    extra_lines: list[str] = []
    if plan.rs72_vs_btc is not None:
        extra_lines.append(f"⚡ <b>72s BTC Göreli Güç (RS72):</b> %{plan.rs72_vs_btc * 100:+.2f}")
    if plan.rsi_1h_pct is not None and plan.rsi_15m_pct is not None:
        extra_lines.append(f"🔥 <b>RSI Sırası:</b> 1s %{plan.rsi_1h_pct:.0f} | 15d %{plan.rsi_15m_pct:.0f}")
    if plan.liq_trap_price is not None:
        extra_lines.append(f"⚠️ <b>SL Likidasyon Tuzağı:</b> <code>{p(plan.liq_trap_price)}</code>")
    if plan.liq_magnet_price is not None:
        extra_lines.append(f"🧲 <b>Tahmini Liq Hedefi:</b> <code>{p(plan.liq_magnet_price)}</code>")
    if (plan.liq_long_1h_usd or 0.0) + (plan.liq_short_1h_usd or 0.0) > 0:
        extra_lines.append(
            f"💥 <b>Son 1s Gerçek Liq:</b> L {_fmt_usd_compact(plan.liq_long_1h_usd or 0.0)} | "
            f"S {_fmt_usd_compact(plan.liq_short_1h_usd or 0.0)}"
        )
    extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""

    w1, w2, w3 = plan.tp_weights
    if plan.exit_mode in ("TBE", "FIXED") and w1 >= 0.99 and w2 <= 0 and w3 <= 0:
        tp1_line = f"✅ <b>Hedef TP (%100):</b> <code>{p(plan.tp1)}</code> (Net {plan.net_rr_tp1:.2f}R)\n"
        tp2_line = (
            f"🛡️ <b>BE + Chandelier Tetik:</b> <code>{p(plan.be_trigger_price)}</code> → BE: <code>{p(plan.sl_after_tp1)}</code>\n"
            if plan.exit_mode == "TBE" and plan.be_trigger_price > 0
            else ""
        )
        tp3_line = ""
    else:
        tp1_line = (
            f"✅ <b>TP1 (%{int(w1 * 100)} | Stop→{p(plan.sl_after_tp1)}):</b> <code>{p(plan.tp1)}</code> (Net {plan.net_rr_tp1:.2f}R)\n"
            if w1 > 0
            else ""
        )
        tp2_note = " | Stop→BE" if w3 > 0 else ""
        tp2_line = (
            f"✅ <b>TP2 (%{int(w2 * 100)}{tp2_note}):</b> <code>{p(plan.tp2)}</code> (Net {plan.net_rr_tp2:.2f}R)\n"
            if w2 > 0
            else ""
        )
        tp3_line = (
            f"✅ <b>TP3 (%{int(w3 * 100)}):</b> <code>{p(plan.tp3)}</code> (Net {plan.net_rr_tp3:.2f}R)\n"
            if w3 > 0
            else ""
        )

    exec_hint = (
        "Hızlı kırılım/tasfiye kurulumu: Giriş Bölgesinden Limit veya düşük kaymalı Piyasa emri kullanılabilir."
        if plan.setup_type in ("LONG_LIQ_FLUSH", "OI_EXPANSION_BREAKOUT")
        else "Komisyon tasarrufu için mümkünse Giriş Bölgesinden Limit (Post-Only) kullanın."
    )
    tf_tr = _fmt_tf_tr(plan.signal_tf)
    return (
        f"{dir_emoji} <b>{html.escape(plan.symbol)}</b> — <b>{dir_tr}</b> [{tf_tr}]\n"
        f"📌 <b>Kurulum:</b> {html.escape(plan.setup_name_tr)} | <b>Skor:</b> {plan.score}/100\n\n"
        f"🎯 <b>Giriş Bölgesi:</b> <code>{p(plan.entry_zone_low)}</code> - <code>{p(plan.entry_zone_high)}</code> "
        f"(Anlık: <code>{p(plan.entry_price)}</code>)\n"
        f"🛑 <b>Stop (Mark):</b> <code>{p(plan.stop_loss)}</code> (-%{plan.sl_pct * 100:.2f})\n"
        f"{tp1_line}{tp2_line}{tp3_line}"
        f"📐 <b>Kâr Al Planı:</b> {html.escape(plan.tp_split_label_tr)}\n\n"
        f"⚡ <b>Hızlı Emir Bileti (Tek Dokunuş Kopyala):</b>\n"
        f"• Tutar (USDT): <code>{plan.notional_usdt:.1f}</code> | Miktar: <code>{qty_txt}</code>\n"
        f"• Kaldıraç: <code>{plan.recommended_leverage}x</code> (İzole) | Teminat: <code>{plan.margin_usdt:.1f}</code> | Risk: ${plan.risk_usdt:,.2f}\n"
        f"<i>💡 {exec_hint}</i>\n\n"
        f"📊 <b>Türev (Coin-OI):</b> Fonlama %{plan.funding_rate * 100:+.4f} | OI: {oi_txt} | Taker: {tr_txt} | Emir: {ob_txt}"
        f"{extra_block}\n"
        f"🌐 <b>BTC Durumu:</b> {html.escape(plan.btc_summary_tr)}\n\n"
        f"<b>Gerekçe:</b>\n{reasons_html}"
    )


def format_signal_card_plain_tr(plan: TradePlan, price_fmt: Callable[[str, float], str]) -> str:
    p = lambda val: price_fmt(plan.symbol, val)
    oi_txt = f"%{plan.oi_delta_3h_pct:+.2f} (3s)" if plan.oi_delta_3h_pct is not None else (
        f"%{plan.oi_delta_15m_pct:+.2f} (15d)" if plan.oi_delta_15m_pct is not None else "Veri yok"
    )
    ob_txt = f"{plan.orderbook_imbalance:+.2f}" if plan.orderbook_imbalance is not None else "Veri yok"
    tr_txt = f"{plan.taker_buy_sell_ratio_1h:.2f}" if plan.taker_buy_sell_ratio_1h is not None else "-"
    reasons_txt = "\n  - ".join(plan.reasons_tr)
    tf_tr = _fmt_tf_tr(plan.signal_tf)
    w1, w2, w3 = plan.tp_weights
    return (
        f"[{plan.symbol}] YÖN: {plan.direction} [{tf_tr}] | Kurulum: {plan.setup_name_tr} | Skor: {plan.score}/100\n"
        f"  Giriş Bölgesi: {p(plan.entry_zone_low)} - {p(plan.entry_zone_high)} (Anlık: {p(plan.entry_price)})\n"
        f"  Stop Loss    : {p(plan.stop_loss)} (-%{plan.sl_pct * 100:.2f})\n"
        f"  TP1 (%{int(w1*100):2d})    : {p(plan.tp1)} (Net {plan.net_rr_tp1:.2f}R | Stop→{p(plan.sl_after_tp1)})\n"
        f"  TP2 (%{int(w2*100):2d})    : {p(plan.tp2)} (Net {plan.net_rr_tp2:.2f}R)\n"
        f"  TP3 (%{int(w3*100):2d})    : {p(plan.tp3)} (Net {plan.net_rr_tp3:.2f}R) | Plan: {plan.tp_split_label_tr}\n"
        f"  Güvenli Kaldıraç: {plan.recommended_leverage}x | Pozisyon: ${plan.notional_usdt:,.1f} "
        f"(Teminat: ${plan.margin_usdt:,.1f} | Risk: ${plan.risk_usdt:,.2f})\n"
        f"  Türev Veri   : Fonlama %{plan.funding_rate * 100:+.4f} | OI: {oi_txt} | Taker: {tr_txt} | Emir Dengesi: {ob_txt}\n"
        f"  BTC Durumu   : {plan.btc_summary_tr}\n"
        f"  Gerekçe:\n  - {reasons_txt}"
    )


class ScalpTelegramBot:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = BinanceFuturesClient(cache_ttl_sec=settings.ohlcv_cache_ttl_sec)
        self.journal = SignalJournal(db_path=settings.effective_db_path)
        if settings.is_live_requested:
            self.demo = BinanceDemoExecutor(
                api_key=settings.binance_live_api_key,
                api_secret=settings.binance_live_api_secret,
                allowed_user_ids=settings.allowed_user_ids,
                max_price_deviation_pct=settings.demo_max_price_deviation_pct,
                max_notional_usdt=settings.live_max_notional_usdt,
                is_live=True,
                live_confirmed=settings.is_live_enabled,
                min_free_usdt=round(settings.account_equity_usdt * max(0.0, settings.margin_reserve_pct), 2),
                max_leverage=settings.max_leverage,
            )
        else:
            self.demo = BinanceDemoExecutor(
                api_key=settings.binance_demo_api_key,
                api_secret=settings.binance_demo_api_secret,
                allowed_user_ids=settings.allowed_user_ids,
                max_price_deviation_pct=settings.demo_max_price_deviation_pct,
                max_notional_usdt=settings.demo_max_notional_usdt,
                max_leverage=settings.max_leverage,
            )
        raw_dm = (settings.demo_execution_mode or "manual").strip().lower()
        self.demo_mode: str = raw_dm if raw_dm in ("off", "manual", "auto") else "manual"
        self.scan_lock = asyncio.Lock()
        self._action_lock = asyncio.Lock()
        self.auto_scan_enabled: bool = settings.auto_scan_enabled
        self._plan_cache: dict[str, tuple[float, TradePlan]] = {}
        self._last_notified: dict[str, float] = {}
        self._notified_1h_bars: dict[tuple[str, str], str] = {}
        self._heatmap_cache: tuple[float, RsiHeatmap, str, int] | None = None
        self._live_atr1h_cache: dict[str, tuple[float, float]] = {}
        self.liq_tracker: LiveLiquidationTracker = LiveLiquidationTracker()
        self._known_chats: set[int] = set()
        self._warned_orphans: set[str] = set()
        self._sync_fail_streak: int = 0
        self._sync_alerted: bool = False
        self._chat_msg_ids: dict[int, set[int]] = {}
        self._started_at: float = time.time()
        self._last_scan_at: float | None = None
        self._last_scan_summary: str = "Henüz çalışmadı"
        self._tracker_task: asyncio.Task[None] | None = None
        self._autoscan_task: asyncio.Task[None] | None = None
        self._load_persisted_state()

    def _load_persisted_state(self) -> None:
        try:
            eq_raw = self.journal.get_setting("account_equity_usdt")
            rk_raw = self.journal.get_setting("risk_per_trade_pct")
            auto_raw = self.journal.get_setting("auto_scan_enabled")
            dm_raw = self.journal.get_setting("demo_mode")
            bars_raw = self.journal.get_setting("notified_1h_bars")
            if eq_raw is not None:
                eq = float(eq_raw)
                if math.isfinite(eq):
                    if self.demo.is_live:
                        if 10.0 <= eq <= 10_000.0:
                            self.settings.account_equity_usdt = eq
                    elif eq > 0:
                        self.settings.account_equity_usdt = eq
            if rk_raw is not None:
                rk = float(rk_raw)
                max_rk = 3.0 if self.demo.is_live else 10.0
                if math.isfinite(rk) and 0.1 <= rk <= max_rk:
                    self.settings.risk_per_trade_pct = rk
            if self.demo.is_live:
                self.demo.min_free_usdt = round(
                    self.settings.account_equity_usdt * max(0.0, float(self.settings.margin_reserve_pct)), 2
                )
            if auto_raw in ("true", "false"):
                self.auto_scan_enabled = auto_raw == "true"
            if dm_raw in ("off", "manual", "auto"):
                self.demo_mode = dm_raw
            if bars_raw:
                loaded = json.loads(bars_raw)
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if "|" in k and isinstance(v, str):
                            sym, stype = k.split("|", 1)
                            self._notified_1h_bars[(sym, stype)] = v
        except Exception as exc:
            _log(f"Kayıtlı ayarlar okunamadı: {exc}")

    def _save_notified_1h_bars(self) -> None:
        try:
            if len(self._notified_1h_bars) > 250:
                items = list(self._notified_1h_bars.items())[-250:]
                self._notified_1h_bars = dict(items)
            payload = {f"{s}|{st}": ts for (s, st), ts in self._notified_1h_bars.items()}
            self.journal.set_setting("notified_1h_bars", json.dumps(payload))
        except Exception:
            pass

    def _active_setups_label(self) -> str:
        active: list[str] = []
        if self.settings.enable_setup_asia_bo:
            active.append("G:Asya")
        if self.settings.enable_setup_sqz_bo:
            active.append("I:Sıkışma")
        if self.settings.enable_setup_rsi_hook:
            active.append("H:RSI")
        if self.settings.enable_setup_d_crowded_squeeze:
            active.append("D:OI")
        if self.settings.enable_setup_e_long_liq_flush:
            active.append("E:Liq")
        if self.settings.enable_setup_a_pullback:
            active.append("A:5d")
        if self.settings.enable_setup_b_reversal:
            active.append("B")
        if self.settings.enable_setup_c_breakout:
            active.append("C")
        if self.settings.enable_setup_f_oi_breakout:
            active.append("F")
        return ", ".join(active) or "Yok"

    def _demo_ready(self, require_auto: bool = False) -> bool:
        if not (self.demo.is_configured and self.demo.has_allowed_users):
            return False
        if self.demo.is_live and (not self.demo.is_live_confirmed or not self.demo.is_connected):
            return False
        if require_auto:
            return self.demo_mode == "auto"
        return self.demo_mode in ("manual", "auto")

    def _demo_status_label(self) -> str:
        if not self.demo.is_configured:
            return "⚙️ Anahtar Yok"
        if not self.demo.has_allowed_users:
            return "🔒 Kilitli (ALLOWED_USER_IDS boş)"
        if self.demo.is_live and not self.demo.is_live_confirmed:
            return "🔒 Kilitli (LIVE_TRADING_ENABLED!=true)"
        if self.demo.is_live and not self.demo.is_connected:
            return "🔴 Kilitli (Bağlı Değil)"
        conn = "bağlı" if self.demo.is_connected else "hazır"
        if self.demo_mode == "auto":
            return f"🟢 OTO ({conn})"
        if self.demo_mode == "manual":
            return f"🟡 MANUEL ({conn})"
        return "⚪ KAPALI"

    def _demo_budget_state(self) -> dict[str, Any]:
        """Computes demo/live isolated effective equity, 30% reserve floor, deployed margin, and open stop risk."""
        base_eq = max(1.0, float(self.settings.account_equity_usdt))
        reserve_pct = min(0.80, max(0.0, float(self.settings.margin_reserve_pct)))
        closed_demo_usdt = 0.0
        with self.journal._connect() as conn:
            for row in conn.execute(
                "SELECT realized_usdt, meta_json FROM signals WHERE decision = 'APPROVED' AND closed_at IS NOT NULL"
            ).fetchall():
                try:
                    m = json.loads(row["meta_json"] or "{}")
                except Exception:
                    m = {}
                if m.get("demo"):
                    closed_demo_usdt += float(row["realized_usdt"] or 0.0)
        eff_eq = max(0.0, base_eq + closed_demo_usdt)
        reserve_floor = max(base_eq * reserve_pct, eff_eq * reserve_pct) if self.settings.enable_auto_compounding else (base_eq * reserve_pct)
        deployable_margin = max(0.0, eff_eq - reserve_floor)

        demo_open = [r for r in self.journal.get_open_signals() if self.journal.get_signal_meta(r).get("demo")]
        used_margin = 0.0
        open_risk_usdt = 0.0
        for r in demo_open:
            m = self.journal.get_signal_meta(r)
            lev = max(1, int(r.get("leverage") or 1))
            if m.get("demo_margin_usdt") is not None:
                used_margin += float(m["demo_margin_usdt"])
            else:
                entry = float(r.get("entry") or 0.0)
                qty = float(m.get("demo_filled_qty") or m.get("demo_init_qty") or 0.0)
                if entry > 0 and qty > 0:
                    used_margin += (entry * qty) / lev
                else:
                    sl = float(r.get("sl") or 0.0)
                    slp = abs(entry - sl) / entry if entry > 0 else 0.02
                    used_margin += (float(r.get("risk_usdt") or 1.0) / max(0.0065, slp)) / lev
            if r.get("status") not in ("BE_TRAIL", "PROFIT_TRAIL", "TP2_BE"):
                open_risk_usdt += float(r.get("risk_usdt") or 0.0)

        return {
            "base_eq": base_eq,
            "eff_eq": eff_eq,
            "reserve_pct": reserve_pct,
            "reserve_floor": reserve_floor,
            "deployable_margin": deployable_margin,
            "used_margin": used_margin,
            "open_risk_usdt": open_risk_usdt,
            "demo_open": demo_open,
        }

    def _effective_settings(self) -> Settings:
        """Returns Settings with compounded effective equity when enable_auto_compounding is active."""
        if not self.settings.enable_auto_compounding:
            return self.settings
        bud = self._demo_budget_state()
        eff_eq = bud["eff_eq"]
        if self.demo.is_live:
            eff_eq = max(10.0, min(10_000.0, eff_eq))
        else:
            eff_eq = max(10.0, eff_eq)
        return self.settings.model_copy(update={"account_equity_usdt": round(eff_eq, 2)})

    async def _execute_demo_entry(self, plan: TradePlan) -> tuple[int | None, DemoOrderReceipt | None, str]:
        """Enforces M10/M2 portfolio caps, 30% untouched cash reserve, auto-compounding, open-risk budget, and daily CB."""
        bud = self._demo_budget_state()
        demo_open = bud["demo_open"]
        if any(r["symbol"] == plan.symbol for r in demo_open):
            return None, None, f"{plan.symbol} için zaten açık bir {self.demo.env_label.lower()} pozisyon var."

        if bud["reserve_pct"] > 0 and bud["eff_eq"] <= bud["reserve_floor"]:
            return (
                None,
                None,
                f"Dokunulmaz tampon kilidi aktif (Efektif kasa ${bud['eff_eq']:.2f} <= taban ${bud['reserve_floor']:.2f}).",
            )

        if self.settings.enable_auto_compounding and bud["eff_eq"] > 0:
            eff_eq = max(10.0, min(10_000.0, bud["eff_eq"])) if self.demo.is_live else max(10.0, bud["eff_eq"])
            if self.demo.is_live:
                self.demo.min_free_usdt = round(bud["reserve_floor"], 2)
                self.demo.max_notional_usdt = max(
                    float(self.settings.live_max_notional_usdt),
                    min(2000.0, round(eff_eq * 2.0, 2)),
                )
            denom = max(1e-6, plan.sl_pct + plan.round_trip_cost_pct)
            target_risk = eff_eq * (float(self.settings.risk_per_trade_pct) / 100.0)
            target_notional = target_risk / denom
            max_not_cap = float(self.demo.max_notional_usdt)
            if target_notional > max_not_cap:
                target_notional = max_not_cap
                target_risk = target_notional * denom
            lev = max(1, min(self.settings.max_leverage, int(plan.recommended_leverage)))
            target_margin = target_notional / lev
            if target_margin > eff_eq * 0.50:
                target_margin = eff_eq * 0.50
                target_notional = target_margin * lev
                target_risk = target_notional * denom
            if plan.entry_price > 0 and target_notional >= max(5.0, float(plan.min_notional)):
                plan = dc_replace(
                    plan,
                    risk_usdt=target_risk,
                    notional_usdt=target_notional,
                    margin_usdt=target_margin,
                    quantity_coin=target_notional / plan.entry_price,
                )

        if self.settings.be_exempt_from_quota:
            if self.settings.max_open_positions > 0:
                hard_cap = self.settings.max_open_positions + 2
                if len(demo_open) >= hard_cap:
                    return None, None, f"Toplam açık demo pozisyon sert tavanı dolu ({len(demo_open)}/{hard_cap})."
            quota_pool = [r for r in demo_open if r.get("status") not in ("BE_TRAIL", "PROFIT_TRAIL", "TP2_BE")]
        else:
            quota_pool = demo_open

        if self.settings.max_open_positions > 0 and len(quota_pool) >= self.settings.max_open_positions:
            return None, None, f"Maks açık demo pozisyon kotası dolu ({len(quota_pool)}/{self.settings.max_open_positions})."
        same_dir = sum(1 for r in quota_pool if r["direction"] == plan.direction)
        if self.settings.max_same_direction_positions > 0 and same_dir >= self.settings.max_same_direction_positions:
            return None, None, f"Aynı yön demo ({plan.direction}) kotası dolu ({same_dir}/{self.settings.max_same_direction_positions})."

        if bud["reserve_pct"] > 0 and bud["used_margin"] + plan.margin_usdt > bud["deployable_margin"]:
            return (
                None,
                None,
                f"%{int(bud['reserve_pct']*100)} nakit tamponu kilidi: Kullanılan teminat (${bud['used_margin']:.1f} + ${plan.margin_usdt:.1f}) "
                f"> kullanılabilir sınır (${bud['deployable_margin']:.1f} | dokunulmaz: ${bud['reserve_floor']:.1f}).",
            )

        if self.settings.max_open_risk_pct > 0:
            max_open_risk_u = bud["eff_eq"] * (float(self.settings.max_open_risk_pct) / 100.0)
            if bud["open_risk_usdt"] + plan.risk_usdt > max_open_risk_u + 1e-6:
                return (
                    None,
                    None,
                    f"Açık risk bütçesi dolu (${bud['open_risk_usdt']:.2f} + ${plan.risk_usdt:.2f} > ${max_open_risk_u:.2f}).",
                )

        if self.settings.daily_loss_limit_r > 0:
            pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
            if pf["today_r"] <= -self.settings.daily_loss_limit_r:
                return None, None, f"Günlük zarar devre kesicisi aktif (Bugün {pf['today_r']:+.2f}R <= -{self.settings.daily_loss_limit_r:.1f}R)."

        tag = f"{_short_sym(plan.symbol)}"
        res = await self.demo.open_plan(plan, client_tag=tag)
        if not res.ok or res.receipt is None:
            return None, None, res.error_tr or "Demo emri açılamadı."

        rc = res.receipt
        sl_dist = abs(rc.avg_price - rc.sl_price) if rc.avg_price > 0 and rc.sl_price > 0 else abs(plan.entry_price - plan.stop_loss)
        adj_be_trig = plan.be_trigger_price
        adj_sl_t1 = plan.sl_after_tp1
        if plan.exit_mode == "TBE" and rc.avg_price > 0:
            be_r = max(0.5, float(self.settings.tbe_be_trigger_r))
            adj_be_trig = (rc.avg_price + be_r * sl_dist) if plan.direction == "LONG" else max(1e-9, rc.avg_price - be_r * sl_dist)
            adj_sl_t1 = rc.avg_price * (1.0 + plan.round_trip_cost_pct) if plan.direction == "LONG" else rc.avg_price * (1.0 - plan.round_trip_cost_pct)
        replace_kwargs: dict[str, Any] = {
            "entry_price": rc.avg_price,
            "stop_loss": rc.sl_price,
            "sl_after_tp1": adj_sl_t1,
            "be_trigger_price": adj_be_trig,
            "quantity_coin": rc.filled_qty,
        }
        if getattr(rc, "tp_price", 0.0) and rc.tp_price > 0 and plan.exit_mode in ("TBE", "FIXED"):
            replace_kwargs["tp1"] = rc.tp_price
            replace_kwargs["tp2"] = rc.tp_price
            replace_kwargs["tp3"] = rc.tp_price
        adj_plan = dc_replace(plan, **replace_kwargs)
        sig_id = self.journal.add_signal(adj_plan, decision="APPROVED")
        self.journal.update_signal_meta(
            sig_id,
            {
                "demo": True,
                "demo_entry_id": rc.entry_order_id,
                "demo_sl_id": rc.sl_order_id,
                "demo_sl_price": rc.sl_price,
                "demo_tp_ids": rc.tp_order_ids,
                "demo_filled_qty": rc.filled_qty,
                "demo_init_qty": rc.filled_qty,
                "demo_avg_price": rc.avg_price,
                "demo_margin_usdt": round(rc.notional_usdt / max(1, rc.leverage), 4),
                "demo_be_moved": False,
            },
        )
        return sig_id, rc, ""

    def _env_tag(self) -> str:
        return "🔴 CANLI" if self.demo.is_live else "🧪 Demo"

    def _env_cmd(self) -> str:
        return "/live" if self.demo.is_live else "/demo"

    def _format_demo_receipt_tr(self, sig_id: int, rc: DemoOrderReceipt, auto: bool = False) -> str:
        p = lambda v: self.client.format_price(rc.symbol, v)
        if self.demo.is_live:
            hdr = "🔴 <b>OTOMATİK CANLI İŞLEM AÇILDI</b>" if auto else "🔴 <b>CANLI İŞLEM AÇILDI</b>"
        else:
            hdr = "🤖 <b>OTOMATİK DEMO İŞLEM AÇILDI</b>" if auto else "✅ <b>DEMO İŞLEM AÇILDI</b>"
        warn_txt = ("\n⚠️ " + " | ".join(html.escape(w) for w in rc.warnings_tr)) if rc.warnings_tr else ""
        return (
            f"{hdr} (#{sig_id})\n"
            f"• Dolum: <code>{rc.filled_qty}</code> @ <code>{p(rc.avg_price)}</code> "
            f"(~${rc.notional_usdt:.1f} | {rc.leverage}x İzole)\n"
            f"• Sunucu SL (Mark): <code>{p(rc.sl_price)}</code> | TP emir sayısı: {len(rc.tp_order_ids)}"
            f"{warn_txt}"
        )

    def _get_fresh_heatmap(self, max_age_sec: float = 300.0) -> RsiHeatmap | None:
        if self._heatmap_cache is None:
            return None
        ts, hm, _, _ = self._heatmap_cache
        return hm if (time.monotonic() - ts) <= max_age_sec else None

    def _remember_msg(self, chat_id: int, msg_id: int) -> None:
        bucket = self._chat_msg_ids.setdefault(chat_id, set())
        bucket.add(msg_id)
        if len(bucket) > 200:
            trimmed = sorted(bucket)[-200:]
            self._chat_msg_ids[chat_id] = set(trimmed)

    async def _reply(self, target_msg: Any, text: str, **kwargs: Any) -> Any:
        sent = await target_msg.reply_text(text, **kwargs)
        self._remember_msg(sent.chat_id, sent.message_id)
        return sent

    def _is_authorized(self, update: Update) -> bool:
        allowed = self.settings.allowed_user_ids
        if not allowed:
            return False
        user = update.effective_user
        return user is not None and user.id in allowed

    async def _guard(self, update: Update) -> bool:
        if not self._is_authorized(update):
            if update.effective_message:
                await update.effective_message.reply_text("Bu botu kullanma yetkiniz yok.")
            return False
        if update.effective_chat:
            self._known_chats.add(update.effective_chat.id)
            if update.effective_message and update.callback_query is None:
                self._remember_msg(update.effective_chat.id, update.effective_message.message_id)
        return True

    def _cache_plan(self, plan: TradePlan) -> str:
        now = time.monotonic()
        expired = [k for k, (ts, _) in self._plan_cache.items() if now - ts > 14400]
        for k in expired:
            del self._plan_cache[k]
        if len(self._plan_cache) > 200:
            oldest = sorted(self._plan_cache.items(), key=lambda x: x[1][0])[: len(self._plan_cache) - 200]
            for k, _ in oldest:
                del self._plan_cache[k]
        key = uuid.uuid4().hex[:8]
        self._plan_cache[key] = (now, plan)
        return key

    @staticmethod
    def _exchange_link_rows(plan_key: str, symbol: str, signal_tf: str) -> list[list[InlineKeyboardButton]]:
        return [
            [
                InlineKeyboardButton("🟡 Binance", url=_binance_futures_url(symbol)),
                InlineKeyboardButton("⚪ OKX", url=_okx_futures_url(symbol)),
                InlineKeyboardButton("🔵 MEXC", url=_mexc_futures_url(symbol)),
            ],
            [
                InlineKeyboardButton("📈 TradingView", url=_tradingview_url(symbol, signal_tf)),
                InlineKeyboardButton("📊 Grafik", callback_data=f"chart:{plan_key}"),
                InlineKeyboardButton("📐 TV Kodu", callback_data=f"pine:{plan_key}"),
            ],
        ]

    def _plan_keyboard(self, plan_key: str, symbol: str, signal_tf: str = "5m") -> InlineKeyboardMarkup:
        if self._demo_ready():
            open_lbl = "🔴 Canlıda Aç" if self.demo.is_live else "✅ Demo'da Aç"
            action_row = [
                InlineKeyboardButton(open_lbl, callback_data=f"approve:{plan_key}"),
                InlineKeyboardButton("📝 Takip", callback_data=f"track:{plan_key}"),
                InlineKeyboardButton("❌ Reddet", callback_data=f"reject:{plan_key}"),
            ]
        else:
            action_row = [
                InlineKeyboardButton("✅ Onayla", callback_data=f"approve:{plan_key}"),
                InlineKeyboardButton("❌ Reddet", callback_data=f"reject:{plan_key}"),
            ]
        return InlineKeyboardMarkup(
            self._exchange_link_rows(plan_key, symbol, signal_tf)
            + [
                action_row,
                [InlineKeyboardButton("🔄 Yenile", callback_data=f"refresh:{symbol}")],
            ]
        )

    def _approved_keyboard(
        self,
        plan_key: str,
        sig_id: int,
        symbol: str,
        is_demo: bool = False,
        signal_tf: str = "5m",
    ) -> InlineKeyboardMarkup:
        close_lbl = "🛑 Demo Pozisyonu Kapat" if is_demo else "🛑 Pozisyonu Kapat"
        return InlineKeyboardMarkup(
            self._exchange_link_rows(plan_key, symbol, signal_tf)
            + [[InlineKeyboardButton(close_lbl, callback_data=f"close:{sig_id}")]]
        )

    def _main_reply_keyboard(self) -> ReplyKeyboardMarkup:
        return ReplyKeyboardMarkup(
            [
                ["🔍 Piyasayı Tara", "🔥 RSI Heatmap", "💼 Portföy"],
                ["📌 Açık İşlemler", "📡 Oto-Tarama", "📊 İstatistik"],
                ["🧹 Temizle", "❓ Komut Rehberi"],
            ],
            resize_keyboard=True,
        )

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update):
            return
        await self.cmd_help(update, context)

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update):
            return
        watch_str = "AÇIK (5d mum kapanışı)" if self.auto_scan_enabled else "KAPALI"
        msg = (
            "<b>Binance USDT-M Kaldıraçlı Scalp Analiz Botu</b>\n\n"
            "<b>📌 Komutlar ve Kullanım Rehberi:</b>\n"
            f"• <code>/scan</code> — En hacimli ilk {self.settings.top_n_pairs} pariteyi tarar ({self._active_setups_label()})\n"
            "  <i>Örnek:</i> <code>/scan BTC</code> (tek parite analizi + eleme nedenleri)\n"
            "• <code>/heatmap</code> — 1s/15d RSI ısı haritası, lider-dip fırsatları ve canlı likidasyonlar\n"
            "• <code>/portfoy</code> — Başlangıç/güncel kasa ($), net kâr/zarar ve son işlemler\n"
            "• <code>/open</code> — Şu an açık onaylı pozisyonları ve TP/SL seviyelerini listeler\n"
            "• <code>/watch</code> — 5 dakikalık otomatik taramayı ve kalan süreyi gösterir\n"
            "  <i>Örnek:</i> <code>/watch on</code> veya <code>/watch off</code>\n"
            "• <code>/risk</code> — Kasa (USDT) ve işlem başı risk (%) ayarlar\n"
            "  <i>Örnek:</i> <code>/risk 100 2.0</code> ($100 kasa, işlem başı %2 risk)\n"
            "• <code>/close</code> — Açık pozisyonu anlık fiyattan manuel kapatır\n"
            "  <i>Örnek:</i> <code>/close 1</code> (#1 numaralı işlemi kapatır)\n"
            "• <code>/stats</code> — Kurulum bazlı (A–F) kazanma oranı ve R istatistiği\n"
            "• <code>/durum</code> — Bot sağlığı, aktif kurulumlar, WS ve son tarama bilgisi\n"
            "• <code>/demo</code> — Demo hesap bakiyesi/pozisyonlar (<code>/demo auto|manual|off</code>)\n"
            "• <code>/kill</code> — ACİL: Tüm demo emirleri iptal edip pozisyonları kapatır\n"
            "• <code>/clear</code> — Sohbetteki son bot mesajlarını temizler (<code>/temizle</code>)\n"
            "• <code>/help</code> — Bu rehberi ve alt hızlı butonları açar\n\n"
            f"⚙️ <b>Aktif Ayarlar:</b> Kasa <b>${self.settings.account_equity_usdt:,.0f}</b> | "
            f"Risk <b>%{self.settings.risk_per_trade_pct:.2f}</b> | Maks Kaldıraç {self.settings.max_leverage}x | "
            f"Oto-Tarama: <b>{watch_str}</b>"
        )
        if update.effective_message:
            await self._reply(
                update.effective_message,
                msg,
                parse_mode=ParseMode.HTML,
                reply_markup=self._main_reply_keyboard(),
            )

    async def on_quick_button(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        txt = (update.effective_message.text or "").strip()
        if txt == "🔍 Piyasayı Tara":
            context.args = []
            await self.cmd_scan(update, context)
        elif txt == "🔥 RSI Heatmap":
            context.args = []
            await self.cmd_heatmap(update, context)
        elif txt == "💼 Portföy":
            await self.cmd_portfolio(update, context)
        elif txt == "📌 Açık İşlemler":
            await self.cmd_open(update, context)
        elif txt == "📡 Oto-Tarama":
            context.args = []
            await self.cmd_watch(update, context)
        elif txt == "📊 İstatistik":
            await self.cmd_stats(update, context)
        elif txt == "🧹 Temizle":
            await self.cmd_clear(update, context)
        elif txt == "❓ Komut Rehberi":
            await self.cmd_help(update, context)

    async def cmd_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_chat or not update.effective_message:
            return
        chat_id = update.effective_chat.id
        cur_id = update.effective_message.message_id
        candidates = set(self._chat_msg_ids.get(chat_id, set()))
        candidates.update(range(max(1, cur_id - 60), cur_id + 1))

        deleted = 0
        id_list = sorted(candidates, reverse=True)
        for i in range(0, len(id_list), 12):
            batch = id_list[i : i + 12]
            results = await asyncio.gather(
                *(context.bot.delete_message(chat_id=chat_id, message_id=mid) for mid in batch),
                return_exceptions=True,
            )
            deleted += sum(1 for r in results if r is True)

        self._chat_msg_ids[chat_id] = set()
        notice = await context.bot.send_message(
            chat_id=chat_id,
            text=(
                f"🧹 <b>{deleted}</b> mesaj temizlendi.\n"
                "<i>Not: Telegram kısıtı gereği son 48 saatten eski mesajlar yalnızca sohbet geçmişini temizleyerek silinebilir.</i>"
            ),
            parse_mode=ParseMode.HTML,
            reply_markup=self._main_reply_keyboard(),
        )
        self._remember_msg(chat_id, notice.message_id)

    async def cmd_heatmap(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        force = bool(context.args and context.args[0].lower() in ("yenile", "refresh", "force"))
        cached = None if force else self._heatmap_cache
        if cached is not None and (time.monotonic() - cached[0]) <= 180.0:
            _, hm, btc_sum, total = cached
            status_msg = None
        else:
            if self.scan_lock.locked():
                await update.effective_message.reply_text("⏳ Halihazırda bir tarama sürüyor, birazdan tekrar deneyin.")
                return
            status_msg = await self._reply(
                update.effective_message,
                f"🔥 İlk {self.settings.top_n_pairs} parite için 1s/15d RSI ısı haritası hazırlanıyor...",
            )
            async with self.scan_lock:
                hm, btc_reg, total = await build_market_heatmap(self.client, self.settings)
            btc_sum = btc_reg.summary_tr
            self._heatmap_cache = (time.monotonic(), hm, btc_sum, total)

        longs, shorts = hm.leader_pullbacks(
            self.settings.rsi_heatmap_1h_min_pct,
            self.settings.rsi_heatmap_15m_max_pct,
            limit=5,
        )
        fmt_row = lambda e: f"<code>{_short_sym(e.symbol):7s}</code> 1s:{e.rsi_1h:4.1f}(%{e.rsi_1h_pct:2.0f}) | 15d:{e.rsi_15m:4.1f}(%{e.rsi_15m_pct:2.0f})"
        hot_txt = "\n".join(fmt_row(e) for e in hm.hottest(6)) or "—"
        cold_txt = "\n".join(fmt_row(e) for e in hm.coldest(6)) or "—"
        l_txt = "\n".join(f"• {fmt_row(e)}" for e in longs) or "• Yok"
        s_txt = "\n".join(f"• {fmt_row(e)}" for e in shorts) or "• Yok"

        liq_block = ""
        if self.settings.enable_liq_stream and self.liq_tracker.connected:
            top_liqs = self.liq_tracker.top_liquidated(window_sec=3600, n=5)
            if top_liqs:
                rows = "\n".join(
                    f"• <code>{mid.replace('USDT', ''):7s}</code> L:{_fmt_usd_compact(lu)} | S:{_fmt_usd_compact(su)}"
                    for mid, lu, su in top_liqs
                )
                liq_block = f"\n\n💥 <b>Son 1s Gerçek Likidasyonlar (Top 5):</b>\n{rows}"

        text = (
            f"🔥 <b>RSI Isı Haritası</b> ({hm.total_pairs}/{total} parite)\n"
            f"🌐 <b>BTC:</b> {html.escape(btc_sum)}\n\n"
            f"🟢 <b>1s Lider + 15d Dip (LONG Adayları):</b>\n{l_txt}\n\n"
            f"🔴 <b>1s Zayıf + 15d Tepki (SHORT Adayları):</b>\n{s_txt}\n\n"
            f"🌡️ <b>En Sıcak 6 (1s RSI):</b>\n{hot_txt}\n\n"
            f"❄️ <b>En Soğuk 6 (1s RSI):</b>\n{cold_txt}"
            f"{liq_block}"
        )
        if status_msg is not None:
            await status_msg.edit_text(text, parse_mode=ParseMode.HTML)
        else:
            await self._reply(update.effective_message, text, parse_mode=ParseMode.HTML)

    async def cmd_watch(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        args = [a.lower() for a in (context.args or [])]
        if args:
            if args[0] in ("on", "ac", "aç", "1", "true"):
                self.auto_scan_enabled = True
                self.journal.set_setting("auto_scan_enabled", "true")
            elif args[0] in ("off", "kapat", "0", "false"):
                self.auto_scan_enabled = False
                self.journal.set_setting("auto_scan_enabled", "false")
            else:
                await self._reply(update.effective_message, "Kullanım: <code>/watch on</code> veya <code>/watch off</code>", parse_mode=ParseMode.HTML)
                return

        now = time.time()
        next_run = ((int(now) // 300) + 1) * 300 + 6
        rem_sec = max(1, int(next_run - now))
        mins, secs = divmod(rem_sec, 60)
        state_tr = "🟢 AÇIK" if self.auto_scan_enabled else "🔴 KAPALI"
        ws_tr = "🟢 Bağlı" if self.liq_tracker.connected else "🟡 Bağlanıyor"
        await self._reply(
            update.effective_message,
            f"📡 <b>Otomatik 5d Tarama:</b> {state_tr}\n"
            f"⏱️ Sonraki 5d mum kapanışı taramasına: <b>{mins} dk {secs} sn</b>\n"
            f"🎯 Aktif kurulumlar: <b>{self._active_setups_label()}</b> | Canlı Liq WS: {ws_tr}\n"
            f"🕘 Son tarama: {html.escape(self._last_scan_summary)}\n"
            f"🛡️ Soğuma süresi: {self.settings.auto_scan_cooldown_min} dk | "
            f"Döngü başı maks bildirim: {self.settings.auto_scan_max_alerts_per_cycle}",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        up_min = int((time.time() - self._started_at) // 60)
        up_h, up_m = divmod(up_min, 60)
        ws_tr = "🟢 Bağlı" if self.liq_tracker.connected else "🟡 Kapalı/Bağlanıyor"
        hm_tr = "Yok"
        if self._heatmap_cache is not None:
            age = int(time.monotonic() - self._heatmap_cache[0])
            hm_tr = f"{self._heatmap_cache[1].total_pairs} parite ({age} sn önce)"
        open_all = self.journal.get_open_signals()
        demo_cnt = sum(1 for r in open_all if self.journal.get_signal_meta(r).get("demo"))
        paper_cnt = len(open_all) - demo_cnt
        alpha_parts: list[str] = []
        if self.settings.enable_setup_asia_bo:
            alpha_parts.append("Asya 07–16 UTC")
        cont_parts: list[str] = []
        if self.settings.enable_setup_sqz_bo:
            cont_parts.append("Sıkışma")
        if self.settings.enable_setup_rsi_hook:
            cont_parts.append("RSI")
        if self.settings.enable_setup_d_crowded_squeeze:
            cont_parts.append("OI")
        if self.settings.enable_setup_e_long_liq_flush:
            cont_parts.append("Liq")
        if cont_parts:
            alpha_parts.append("/".join(cont_parts) + " 7/24")
        alpha_desc = " | ".join(alpha_parts) or "Kapalı"
        await self._reply(
            update.effective_message,
            "🩺 <b>Bot Sistem Durumu</b>\n"
            f"• Çalışma süresi: <b>{up_h}s {up_m}dk</b>\n"
            f"• Evren: <b>İlk {self.settings.top_n_pairs}</b> (min ${self.settings.min_quote_volume_usdt/1e6:.0f}M hacim)\n"
            f"• Aktif kurulumlar: <b>{self._active_setups_label()}</b>\n"
            f"• 1s Alpha: <b>{alpha_desc}</b> (Cool-down: {self.settings.auto_scan_cooldown_1h_hours}s)\n"
            f"• Kasa / Risk: <b>${self.settings.account_equity_usdt:,.1f}</b> / <b>%{self.settings.risk_per_trade_pct:.2f}</b> ({'Bileşik' if self.settings.enable_auto_compounding else 'Sabit'})\n"
            f"• Çıkış / Sıralama: <b>TP {self.settings.tbe_tp_r:.1f}R | +{self.settings.tbe_be_trigger_r:.1f}R→BE + ATR Chandelier ({self.settings.chandelier_atr_mult_initial:.1f}→{self.settings.chandelier_atr_mult_tight:.1f}×ATR)</b> | <b>{'RS72' if self.settings.enable_rs72_ranking else 'Skor'}</b>\n"
            f"• Açık pozisyon: <b>{self.demo.env_label} {demo_cnt}/{self.settings.max_open_positions if self.settings.max_open_positions > 0 else '∞'}</b> | Kağıt {paper_cnt} (yön maks {self.settings.max_same_direction_positions if self.settings.max_same_direction_positions > 0 else '∞'})\n"
            f"• Canlı Liq WS: {ws_tr} | Heatmap önbellek: {hm_tr}\n"
            f"• {self._env_tag()} Yürütme: <b>{html.escape(self._demo_status_label())}</b>\n"
            f"• Son oto-tarama: {html.escape(self._last_scan_summary)}",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_demo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        args = [a.lower() for a in (context.args or [])]
        cmd_lbl = self._env_cmd()
        if not self.demo.is_configured:
            if self.demo.is_live:
                await self._reply(
                    update.effective_message,
                    "⚙️ <b>Binance CANLI API anahtarı ayarlı değil.</b>\n\n"
                    "1) Binance Futures üzerinde yalnızca <b>Enable Futures</b> + <b>IP Whitelist</b> yetkili anahtar oluşturun (Çekim/Withdraw kapalı).\n"
                    "2) <code>.env</code> dosyasına doğrudan ekleyin (sohbete yazmayın):\n"
                    "<code>TRADING_ENV=live</code>\n"
                    "<code>LIVE_TRADING_ENABLED=true</code>\n"
                    "<code>BINANCE_LIVE_API_KEY=...</code>\n"
                    "<code>BINANCE_LIVE_API_SECRET=...</code>\n"
                    "3) Ön-kontrol: <code>python3 -m src.main --check-live</code> ve servisi yeniden başlatın.",
                    parse_mode=ParseMode.HTML,
                )
            else:
                await self._reply(
                    update.effective_message,
                    "⚙️ <b>Binance Demo API anahtarı ayarlı değil.</b>\n\n"
                    "1) <code>https://demo.binance.com</code> üzerinden yalnızca <b>Enable Futures</b> yetkili anahtar oluşturun.\n"
                    "2) <code>.env</code> dosyasına doğrudan ekleyin (sohbete yazmayın):\n"
                    "<code>BINANCE_DEMO_API_KEY=...</code>\n"
                    "<code>BINANCE_DEMO_API_SECRET=...</code>\n"
                    "3) Servisi yeniden başlatın: <code>systemctl --user restart futures-scalp-copilot</code>",
                    parse_mode=ParseMode.HTML,
                )
            return
        if not self.demo.has_allowed_users:
            await self._reply(
                update.effective_message,
                f"🔒 Güvenlik kilidi: <code>TELEGRAM_ALLOWED_USER_IDS</code> boşken {self.demo.env_label.lower()} yürütme engellidir.",
                parse_mode=ParseMode.HTML,
            )
            return

        if args:
            req = args[0]
            if req in ("auto", "oto"):
                self.demo_mode = "auto"
                self.journal.set_setting("demo_mode", "auto")
            elif req in ("manual", "manuel", "on"):
                self.demo_mode = "manual"
                self.journal.set_setting("demo_mode", "manual")
            elif req in ("off", "kapat"):
                self.demo_mode = "off"
                self.journal.set_setting("demo_mode", "off")
            else:
                await self._reply(update.effective_message, f"Kullanım: <code>{cmd_lbl} auto|manual|off</code>", parse_mode=ParseMode.HTML)
                return

        if not self.demo.is_connected:
            ok, msg = await self.demo.connect()
            if not ok:
                await self._reply(update.effective_message, f"❌ {self.demo.env_label} bağlantı hatası: <code>{html.escape(msg)}</code>", parse_mode=ParseMode.HTML)
                return

        try:
            snap = await self.demo.fetch_account_snapshot()
        except Exception as exc:
            await self._reply(update.effective_message, f"❌ {self.demo.env_label} veri hatası: <code>{html.escape(self.demo._safe_err(exc))}</code>", parse_mode=ParseMode.HTML)
            return

        pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
        if self.settings.daily_loss_limit_r > 0:
            cb_tr = "🔴 TETİKLENDİ" if pf["today_r"] <= -self.settings.daily_loss_limit_r else "🟢 Normal"
            cb_line = f"• Devre kesici (Bugün {pf['today_r']:+.2f}R / -{self.settings.daily_loss_limit_r:.1f}R): {cb_tr}"
        else:
            cb_line = f"• Devre kesici: ⚪ Sınırsız (Bugün {pf['today_r']:+.2f}R)"
        bud = self._demo_budget_state()
        d_open = bud["demo_open"]
        d_pool = [r for r in d_open if r.get("status") not in ("BE_TRAIL", "PROFIT_TRAIL", "TP2_BE")] if self.settings.be_exempt_from_quota else d_open
        d_be = sum(1 for r in d_open if r.get("status") in ("BE_TRAIL", "PROFIT_TRAIL", "TP2_BE"))
        d_long = sum(1 for r in d_pool if r["direction"] == "LONG")
        d_short = sum(1 for r in d_pool if r["direction"] == "SHORT")
        be_txt = f" | BE korumalı: <b>{d_be}</b>" if d_be else ""
        cap_tot = str(self.settings.max_open_positions) if self.settings.max_open_positions > 0 else "∞"
        cap_dir = str(self.settings.max_same_direction_positions) if self.settings.max_same_direction_positions > 0 else "∞"
        or_lim = f"/${bud['eff_eq'] * (self.settings.max_open_risk_pct / 100.0):,.2f}" if self.settings.max_open_risk_pct > 0 else "/∞"
        res_txt = (
            f"%{int(bud['reserve_pct']*100)} (${bud['reserve_floor']:,.1f} dokunulmaz)"
            if bud["reserve_pct"] > 0
            else "Kapalı (Serbest)"
        )
        env_hdr = "🔴 <b>Binance CANLI Hesabı</b>" if self.demo.is_live else "🧪 <b>Binance Demo Hesabı</b>"
        host_note = f"<code>{self.demo.allowed_host}</code> (CANLI - çift kilitli)" if self.demo.is_live else f"<code>{self.demo.allowed_host}</code> (mainnet kilitli)"
        cmd_lbl = self._env_cmd()
        lines = [
            f"{env_hdr} ({html.escape(self._demo_status_label())})",
            f"• Uç nokta: {host_note}",
            f"• Toplam USDT: <b>${snap.usdt_total:,.2f}</b> | Serbest: <b>${snap.usdt_free:,.2f}</b>",
            f"• Boyutlandırma kasası: <b>${self.settings.account_equity_usdt:,.1f}</b> (Efektif: <b>${bud['eff_eq']:,.2f}</b> | Risk: <b>%{self.settings.risk_per_trade_pct:.2f}</b>)",
            f"• Tampon: <b>{res_txt}</b> | Marjin: <b>${bud['used_margin']:,.1f}</b> | Açık Risk: <b>${bud['open_risk_usdt']:,.2f}{or_lim}</b>",
            f"• Kota: <b>{len(d_pool)}/{cap_tot}</b> (LONG <b>{d_long}/{cap_dir}</b> | SHORT <b>{d_short}/{cap_dir}</b>){be_txt}",
            f"• Açık emir: {snap.open_orders_count} normal | {snap.open_trigger_orders_count} SL/TP",
            cb_line,
        ]
        if snap.positions:
            lines.append(f"\n<b>Açık {self.demo.env_label} Pozisyonlar:</b>")
            for pos in snap.positions:
                p = lambda v: self.client.format_price(pos.symbol, v)
                lines.append(
                    f"• <b>{html.escape(pos.symbol)}</b> {pos.direction} {pos.leverage}x ({pos.margin_mode}) | "
                    f"Miktar: <code>{pos.contracts}</code> | Giriş: <code>{p(pos.entry_price)}</code> | "
                    f"PnL: <b>{pos.unrealized_pnl:+.2f}$</b>"
                )
        else:
            lines.append(f"\nAçık {self.demo.env_label.lower()} pozisyon yok.")
        lines.append(f"\n<i>Mod değiştir: <code>{cmd_lbl} auto</code> | <code>{cmd_lbl} manual</code> | <code>{cmd_lbl} off</code></i>")
        await self._reply(update.effective_message, "\n".join(lines), parse_mode=ParseMode.HTML)

    async def _finalize_demo_journal_close(
        self,
        row: dict[str, Any],
        fill_px: float = 0.0,
        status: str = "MANUAL_CLOSE",
    ) -> tuple[dict[str, Any] | None, float]:
        """Records exact Demo realized PnL when available, falling back to manual_close_signal."""
        sig_id = int(row["id"])
        sym = str(row["symbol"])
        close_px = float(fill_px or 0.0)
        exact_usdt: float | None = None
        try:
            created_ms = int(datetime.fromisoformat(row["created_at"]).astimezone(timezone.utc).timestamp() * 1000) - 60_000
            await asyncio.sleep(0.3)
            exact_usdt, trade_px = await self.demo.fetch_symbol_realized_pnl(sym, created_ms)
            if close_px <= 0 and trade_px:
                close_px = float(trade_px)
        except Exception:
            pass
        if close_px <= 0:
            try:
                snap = await self.client.fetch_pair_snapshot(sym)
                if snap and snap.last_price > 0:
                    close_px = snap.last_price
            except Exception:
                pass
        if exact_usdt is not None:
            return self.journal.close_signal_exact(sig_id, status, exact_usdt, close_price=(close_px or None)), close_px
        use_px = close_px if close_px > 0 else float(row["entry"])
        return self.journal.manual_close_signal(sig_id, use_px), use_px

    async def _run_kill_switch(self) -> str:
        async with self._action_lock:
            self.demo_mode = "off"
            self.journal.set_setting("demo_mode", "off")
            res = await self.demo.kill_all()
            failed_set = set(res.get("failed_positions") or [])
            # Only close SQLite demo rows whose exchange position did NOT fail to close
            closed_j = 0
            for row in self.journal.get_open_signals():
                if self.journal.get_signal_meta(row).get("demo"):
                    if str(row["symbol"]) in failed_set:
                        continue
                    ev, _ = await self._finalize_demo_journal_close(row, status="MANUAL_CLOSE")
                    if ev:
                        closed_j += 1
            errs = ("\n⚠️ Hatalar: " + "; ".join(html.escape(e) for e in res["errors"])) if res["errors"] else ""
            closed_list = ", ".join(res["closed_positions"]) or "Yok"
            _log(f"KILL SWITCH: iptal_sembol={res['cancelled_symbols']} | kapanan={closed_list}")
            return (
                "🚨 <b>ACİL KAPATMA (KILL SWITCH) TAMAMLANDI</b>\n"
                f"• {self.demo.env_label} modu: <b>KAPALI</b>\n"
                f"• Emir iptal edilen parite: <b>{res['cancelled_symbols']}</b>\n"
                f"• Kapatılan {self.demo.env_label.lower()} pozisyonlar: <b>{html.escape(closed_list)}</b> (Günlük: {closed_j})"
                f"{errs}"
            )

    async def cmd_kill(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        if not self.demo.is_configured or not self.demo.has_allowed_users:
            await self._reply(update.effective_message, f"ℹ️ Aktif/yetkili Binance {self.demo.env_label} hesabı yok.")
            return
        args = [a.lower() for a in (context.args or [])]
        if args and args[0] == "now":
            msg = await self._run_kill_switch()
            await self._reply(update.effective_message, msg, parse_mode=ParseMode.HTML)
            return
        kb = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("⚠️ EVET, TÜMÜNÜ KAPAT", callback_data="kill_confirm:now"),
                    InlineKeyboardButton("Vazgeç", callback_data="kill_cancel:now"),
                ]
            ]
        )
        env_warn = "🔴 TÜM AÇIK CANLI" if self.demo.is_live else "Tüm açık demo"
        await self._reply(
            update.effective_message,
            f"⚠️ <b>ACİL KAPATMA ONAYI ({self._env_tag()})</b>\n"
            f"{env_warn} emirleri (SL/TP dahil) iptal edilecek, tüm açık {self.demo.env_label.lower()} pozisyonları piyasa emriyle kapatılacak "
            f"ve {self.demo.env_label.lower()} modu <b>KAPALI</b> yapılacak.",
            parse_mode=ParseMode.HTML,
            reply_markup=kb,
        )

    async def cmd_risk(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update):
            return
        args = context.args or []
        if len(args) != 2:
            if update.effective_message:
                await update.effective_message.reply_text(
                    "Kullanım: <code>/risk 100 1.0</code> (Kasa USDT ve Risk %)",
                    parse_mode=ParseMode.HTML,
                )
            return
        try:
            equity = float(args[0])
            risk_pct = float(args[1])
            if not (math.isfinite(equity) and math.isfinite(risk_pct)):
                raise ValueError
            if self.demo.is_live:
                if not (10.0 <= equity <= 10_000.0) or not (0.1 <= risk_pct <= 3.0):
                    raise ValueError
            elif equity <= 0 or not (0.1 <= risk_pct <= 10.0):
                raise ValueError
        except ValueError:
            if update.effective_message:
                if self.demo.is_live:
                    err_txt = "Geçersiz değer (CANLI kilit). Kasa $10 - $10,000 ve Risk %0.1 - %3.0 arasında olmalı."
                else:
                    err_txt = "Geçersiz değer. Kasa > 0 ve Risk %0.1 - %10.0 arasında olmalı."
                await update.effective_message.reply_text(err_txt)
            return

        self.settings.account_equity_usdt = equity
        self.settings.risk_per_trade_pct = risk_pct
        if self.demo.is_live:
            self.demo.min_free_usdt = round(equity * max(0.0, float(self.settings.margin_reserve_pct)), 2)
        self.journal.set_setting("account_equity_usdt", str(equity))
        self.journal.set_setting("risk_per_trade_pct", str(risk_pct))
        if update.effective_message:
            await self._reply(
                update.effective_message,
                f"✅ Risk ayarları güncellendi ve kalıcı kaydedildi: Kasa <b>${equity:,.1f}</b> | İşlem Riski <b>%{risk_pct:.2f}</b>",
                parse_mode=ParseMode.HTML,
            )

    async def cmd_scan(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return

        if context.args:
            query = context.args[0]
            status_msg = await self._reply(
                update.effective_message,
                f"🔍 <b>{html.escape(query.upper())}</b> analiz ediliyor...",
                parse_mode=ParseMode.HTML,
            )
            async with self.scan_lock:
                res = await scan_single_symbol(
                    self.client,
                    query,
                    self._effective_settings(),
                    heatmap=self._get_fresh_heatmap(),
                    liq_tracker=self.liq_tracker if self.settings.enable_liq_stream else None,
                )

            if res.plan is None:
                reasons = "\n".join(f"• {html.escape(r)}" for r in res.diagnostics_tr)
                btc_line = f"\n🌐 <b>BTC Durumu:</b> {html.escape(res.btc_regime.summary_tr)}" if res.btc_regime else ""
                await status_msg.edit_text(
                    f"ℹ️ <b>{html.escape(res.symbol or query.upper())}</b> için aktif scalp sinyali yok.{btc_line}\n\n"
                    f"<b>Nedenler:</b>\n{reasons}",
                    parse_mode=ParseMode.HTML,
                )
                return

            key = self._cache_plan(res.plan)
            text = format_signal_card_tr(res.plan, self.client.format_price, self.client.format_amount)
            await status_msg.edit_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=self._plan_keyboard(key, res.plan.symbol, res.plan.signal_tf),
            )
            return

        if self.scan_lock.locked():
            await update.effective_message.reply_text("⏳ Halihazırda bir tarama sürüyor, lütfen tamamlanmasını bekleyin.")
            return

        status_msg = await self._reply(
            update.effective_message,
            f"🔍 İlk {self.settings.top_n_pairs} USDT-M paritesi taranıyor... 0/{self.settings.top_n_pairs}",
        )

        async def _progress(done: int, total: int) -> None:
            try:
                await status_msg.edit_text(f"🔍 Piyasa taranıyor... {done}/{total}")
            except Exception:
                pass

        async with self.scan_lock:
            output = await scan_universe(
                self.client,
                self._effective_settings(),
                progress_cb=_progress,
                liq_tracker=self.liq_tracker if self.settings.enable_liq_stream else None,
            )
        if output.heatmap is not None and output.heatmap.total_pairs > 0:
            self._heatmap_cache = (
                time.monotonic(),
                output.heatmap,
                output.btc_regime.summary_tr,
                output.scanned_count,
            )

        header = (
            f"📡 <b>Tarama Tamamlandı</b> ({output.scanned_count} parite)\n"
            f"🌐 <b>BTC Durumu:</b> {html.escape(output.btc_regime.summary_tr)}\n"
            f"🎯 <b>Bulunan Kurulum:</b> {len(output.plans)}"
        )

        if not output.plans:
            near = "\n".join(f"• {html.escape(x)}" for x in output.near_misses_tr)
            extra = f"\n\n<b>Eşiğe Yaklaşanlar:</b>\n{near}" if near else ""
            await status_msg.edit_text(
                f"{header}\n\nŞu an yüksek olasılıklı scalp kurulumu tespit edilmedi.{extra}",
                parse_mode=ParseMode.HTML,
            )
            return

        await status_msg.edit_text(header, parse_mode=ParseMode.HTML)
        for plan in output.plans[:5]:
            key = self._cache_plan(plan)
            card = format_signal_card_tr(plan, self.client.format_price, self.client.format_amount)
            await self._reply(
                update.effective_message,
                card,
                parse_mode=ParseMode.HTML,
                reply_markup=self._plan_keyboard(key, plan.symbol, plan.signal_tf),
            )

    async def cmd_portfolio(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        pf_sum = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
        pf_str = "∞" if math.isinf(pf_sum["profit_factor"]) else f"{pf_sum['profit_factor']:.2f}"
        pnl_emoji = "📈" if pf_sum["realized_pnl_usdt"] >= 0 else "📉"

        lines = [
            f"{pnl_emoji} <b>Portföy Gidişatı & Performans</b>",
            f"• Başlangıç Kasası: <b>${pf_sum['initial_equity']:,.2f}</b>",
            f"• Güncel Kasa: <b>${pf_sum['current_equity']:,.2f}</b> "
            f"(<b>{pf_sum['realized_pnl_usdt']:+,.2f}$</b> / <b>%{pf_sum['return_pct']:+.2f}</b>)",
            f"• Bugünkü PnL: <b>{pf_sum['today_pnl_usdt']:+,.2f}$</b> ({pf_sum['today_r']:+.2f}R)",
            f"• Açık Pozisyon: <b>{pf_sum['open_count']}</b> (Aktif Risk: ${pf_sum['open_risk_usdt']:,.2f})",
            f"• Kapalı İşlem: <b>{pf_sum['closed_count']}</b> "
            f"(Kazanç: {pf_sum['wins']} | Zarar: {pf_sum['losses']} | Reddedilen: {pf_sum['rejected_count']})",
            f"• Kazanma Oranı: <b>%{pf_sum['win_rate']:.1f}</b> | Profit Factor: <b>{pf_str}</b>",
            f"• Toplam Net R: <b>{pf_sum['total_r']:+.2f}R</b> | Ortalama: <b>{pf_sum['avg_r']:+.3f}R</b>",
            f"• Maks Düşüş (DD): <b>-{pf_sum['max_drawdown_usdt']:,.2f}$</b> (-{pf_sum['max_drawdown_r']:.2f}R)",
        ]

        if pf_sum["by_setup"]:
            lines.append("\n<b>Kurulum Dağılımı:</b>")
            for setup_key, sb in pf_sum["by_setup"].items():
                wr = (sb["wins"] / sb["total"] * 100.0) if sb["total"] else 0.0
                name_tr = SETUP_NAMES_TR.get(setup_key, setup_key)
                lines.append(
                    f"  ↳ {html.escape(name_tr)}: {sb['total']} işlem | %{wr:.1f} | "
                    f"{sb['total_r']:+.2f}R ({sb['pnl_usdt']:+.2f}$)"
                )

        if pf_sum["recent_trades"]:
            lines.append("\n<b>Son Kapalı İşlemler:</b>")
            for t in pf_sum["recent_trades"]:
                st_tr = STATUS_LABELS_TR.get(t["status"], t["status"])
                u_val = float(t.get("realized_usdt") or 0.0)
                lines.append(
                    f"  • #{t['id']} {html.escape(t['symbol'])} {t['direction']} → "
                    f"{html.escape(st_tr)} (<b>{float(t['realized_r']):+.2f}R</b> / {u_val:+.2f}$)"
                )

        await self._reply(update.effective_message, "\n".join(lines), parse_mode=ParseMode.HTML)

    async def cmd_stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        st = self.journal.get_stats()
        lines = [
            "📊 <b>Onaylı Sinyal İstatistikleri</b>",
            f"• Toplam İşlem: <b>{st['total']}</b> (Açık: {st['open_count']} | Kapalı: {st['closed_count']})",
            f"• Kazanan / Kaybeden: <b>{st['wins']}</b> / <b>{st['losses']}</b>",
            f"• Kazanma Oranı: <b>%{st['win_rate']:.1f}</b>",
            f"• Toplam Net R: <b>{st['total_r']:+.2f}R</b> | Ortalama: <b>{st['avg_r']:+.3f}R</b>",
        ]
        for setup_key, sb in st["by_setup"].items():
            wr = (sb["wins"] / sb["total"] * 100.0) if sb["total"] else 0.0
            name_tr = SETUP_NAMES_TR.get(setup_key, setup_key)
            lines.append(f"  ↳ {html.escape(name_tr)}: {sb['total']} işlem | %{wr:.1f} | {sb['total_r']:+.2f}R")
        await self._reply(update.effective_message, "\n".join(lines), parse_mode=ParseMode.HTML)

    async def cmd_open(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        rows = self.journal.get_open_signals()
        if not rows:
            await self._reply(update.effective_message, "Şu an portföyde açık pozisyon bulunmuyor.")
            return
        lines = ["📌 <b>Açık Pozisyonlar</b> (Manuel kapama: <code>/close ID</code>)"]
        for r in rows[:15]:
            st_tr = STATUS_LABELS_TR.get(r["status"], r["status"])
            p = lambda v: self.client.format_price(r["symbol"], float(v))
            try:
                meta = json.loads(r.get("meta_json") or "{}")
            except Exception:
                meta = {}
            active_sl = float(r["sl"])
            if r["status"] in ("TP1_TRAIL", "BE_TRAIL", "PROFIT_TRAIL") and meta.get("demo_sl_price"):
                active_sl = float(meta["demo_sl_price"])
            elif r["status"] in ("TP1_TRAIL", "BE_TRAIL", "PROFIT_TRAIL") and meta.get("sl_after_tp1") is not None:
                active_sl = float(meta["sl_after_tp1"])
            elif r["status"] == "TP2_BE":
                cost = float(meta.get("round_trip_cost_pct", 0.0013))
                entry_v = float(r["entry"])
                active_sl = entry_v * (1.0 + cost) if r["direction"] == "LONG" else entry_v * (1.0 - cost)
            r_now = float(r.get("realized_r") or 0.0)
            r_txt = f" ({r_now:+.2f}R)" if r_now != 0.0 else ""
            is_single_tp = meta.get("exit_mode") in ("TBE", "FIXED") or abs(float(r["tp1"]) - float(r["tp2"])) < 1e-12
            tp_txt = (
                f"TP: <code>{p(r['tp1'])}</code>"
                if is_single_tp
                else f"TP1: <code>{p(r['tp1'])}</code> | TP2: <code>{p(r['tp2'])}</code>"
            )
            lock_txt = f" | Kilit: +{float(meta['demo_locked_r']):.2f}R" if meta.get("demo_locked_r") else ""
            lines.append(
                f"• <b>#{r['id']}</b> {html.escape(r['symbol'])} {r['direction']} ({r['leverage']}x) | "
                f"Giriş: <code>{p(r['entry'])}</code> | Aktif SL: <code>{p(active_sl)}</code> | "
                f"{tp_txt}{lock_txt} | "
                f"Durum: {html.escape(st_tr)}{r_txt}"
            )
        await self._reply(update.effective_message, "\n".join(lines), parse_mode=ParseMode.HTML)

    async def cmd_close(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        args = context.args or []
        if len(args) != 1 or not args[0].isdigit():
            await update.effective_message.reply_text("Kullanım: <code>/close 1</code>", parse_mode=ParseMode.HTML)
            return
        sig_id = int(args[0])
        async with self._action_lock:
            row = self.journal.get_signal_by_id(sig_id)
            if not row or row["closed_at"] is not None or row.get("decision") != "APPROVED":
                await self._reply(update.effective_message, f"#{sig_id} numaralı açık pozisyon bulunamadı.")
                return
            close_px = 0.0
            demo_note = ""
            is_demo_row = bool(self.journal.get_signal_meta(row).get("demo") and self.demo.is_configured)
            if is_demo_row:
                ok, fill_px, err = await self.demo.close_symbol_position(row["symbol"], client_tag=f"c{sig_id}")
                if not ok:
                    await self._reply(update.effective_message, f"❌ Demo pozisyon kapatılamadı: <code>{html.escape(err)}</code>", parse_mode=ParseMode.HTML)
                    return
                demo_note = " (Demo)"
                ev, close_px = await self._finalize_demo_journal_close(row, fill_px=fill_px, status="MANUAL_CLOSE")
            else:
                snap = await self.client.fetch_pair_snapshot(row["symbol"])
                if not snap or snap.last_price <= 0:
                    await self._reply(update.effective_message, "Anlık piyasa fiyatı alınamadı, tekrar deneyin.")
                    return
                close_px = snap.last_price
                ev = self.journal.manual_close_signal(sig_id, close_px)
            if not ev:
                await self._reply(update.effective_message, "Pozisyon kapatılamadı.")
                return
            pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
            p = self.client.format_price(ev["symbol"], close_px)
            await self._reply(
                update.effective_message,
                f"🛑 <b>Pozisyon Manuel Kapatıldı{demo_note} (#{sig_id})</b>\n"
                f"• <b>{html.escape(ev['symbol'])}</b> ({ev['direction']}) @ <code>{p}</code>\n"
                f"• Sonuç: <b>{ev['realized_r']:+.2f}R</b> (<b>{ev['realized_usdt']:+.2f}$</b>)\n"
                f"• Güncel Kasa: <b>${pf['current_equity']:,.2f}</b>",
                parse_mode=ParseMode.HTML,
            )

    @staticmethod
    async def _safe_edit_cb(cq: Any, text: str, **kwargs: Any) -> None:
        try:
            await cq.edit_message_text(text, **kwargs)
        except Exception as exc:
            low = str(exc).lower()
            if "not modified" not in low and "message to edit not found" not in low:
                _log(f"Callback mesajı güncellenemedi: {exc}")

    async def on_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.callback_query:
            return
        cq = update.callback_query
        try:
            await cq.answer()
        except Exception:
            pass
        data = cq.data or ""
        if ":" not in data:
            return
        action, arg = data.split(":", 1)

        if action == "kill_cancel":
            await self._safe_edit_cb(cq, "İptal edildi; demo pozisyonlara dokunulmadı.")
            return

        if action == "kill_confirm":
            if not self.demo.is_configured or not self.demo.has_allowed_users:
                await self._safe_edit_cb(cq, "ℹ️ Aktif/yetkili demo hesabı yok.")
                return
            msg = await self._run_kill_switch()
            await self._safe_edit_cb(cq, msg, parse_mode=ParseMode.HTML)
            return

        if action == "refresh":
            res = await scan_single_symbol(
                self.client,
                arg,
                self.settings,
                heatmap=self._get_fresh_heatmap(),
                liq_tracker=self.liq_tracker if self.settings.enable_liq_stream else None,
            )
            if res.plan is None:
                reasons = ", ".join(res.diagnostics_tr)
                await self._safe_edit_cb(
                    cq,
                    f"ℹ️ <b>{html.escape(arg)}</b> yenilendi: Aktif kurulum artık geçerli değil.\n({html.escape(reasons)})",
                    parse_mode=ParseMode.HTML,
                )
                return
            key = self._cache_plan(res.plan)
            await self._safe_edit_cb(
                cq,
                format_signal_card_tr(res.plan, self.client.format_price, self.client.format_amount),
                parse_mode=ParseMode.HTML,
                reply_markup=self._plan_keyboard(key, res.plan.symbol, res.plan.signal_tf),
            )
            return

        if action == "close":
            async with self._action_lock:
                if not arg.isdigit():
                    return
                sig_id = int(arg)
                row = self.journal.get_signal_by_id(sig_id)
                if not row or row["closed_at"] is not None:
                    if cq.message:
                        await self._reply(cq.message, f"ℹ️ #{sig_id} numaralı pozisyon zaten kapalı.")
                    return
                close_px = 0.0
                demo_note = ""
                if self.journal.get_signal_meta(row).get("demo") and self.demo.is_configured:
                    ok, fill_px, err = await self.demo.close_symbol_position(row["symbol"], client_tag=f"c{sig_id}")
                    if not ok:
                        if cq.message:
                            await self._reply(cq.message, f"❌ Demo pozisyon kapatılamadı: <code>{html.escape(err)}</code>", parse_mode=ParseMode.HTML)
                        return
                    demo_note = " (Demo)"
                    ev, close_px = await self._finalize_demo_journal_close(row, fill_px=fill_px, status="MANUAL_CLOSE")
                else:
                    snap = await self.client.fetch_pair_snapshot(row["symbol"])
                    if not snap or snap.last_price <= 0:
                        if cq.message:
                            await self._reply(cq.message, "Anlık fiyat alınamadı, tekrar deneyin.")
                        return
                    close_px = snap.last_price
                    ev = self.journal.manual_close_signal(sig_id, close_px)
                if ev and cq.message:
                    pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
                    p = self.client.format_price(ev["symbol"], close_px)
                    await self._reply(
                        cq.message,
                        f"🛑 <b>Pozisyon Manuel Kapatıldı{demo_note} (#{sig_id})</b>\n"
                        f"• <b>{html.escape(ev['symbol'])}</b> ({ev['direction']}) @ <code>{p}</code>\n"
                        f"• Sonuç: <b>{ev['realized_r']:+.2f}R</b> (<b>{ev['realized_usdt']:+.2f}$</b>)\n"
                        f"• Güncel Kasa: <b>${pf['current_equity']:,.2f}</b>",
                        parse_mode=ParseMode.HTML,
                    )
                return

        cached = self._plan_cache.get(arg)
        if not cached:
            if cq.message:
                await cq.message.reply_text("⏳ Bu sinyal kartı zaman aşımına uğradı, lütfen yeniden tarayın.")
            return
        _, plan = cached

        if action == "approve" and self._demo_ready():
            async with self._action_lock:
                sig_id, rc, err = await self._execute_demo_entry(plan)
                if err or sig_id is None or rc is None:
                    if cq.message:
                        await self._reply(cq.message, f"❌ Demo işlem açılmadı: <code>{html.escape(err)}</code>", parse_mode=ParseMode.HTML)
                    return
                card = format_signal_card_tr(plan, self.client.format_price, self.client.format_amount)
                rc_txt = self._format_demo_receipt_tr(sig_id, rc, auto=False)
                try:
                    await cq.edit_message_text(
                        f"{card}\n\n{rc_txt}",
                        parse_mode=ParseMode.HTML,
                        reply_markup=self._approved_keyboard(arg, sig_id, plan.symbol, is_demo=True, signal_tf=plan.signal_tf),
                    )
                except Exception as exc:
                    if "not modified" not in str(exc).lower():
                        _log(f"Demo onay mesajı güncellenemedi: {exc}")
                return

        if action in ("approve", "track"):
            async with self._action_lock:
                open_now = self.journal.get_open_signals()
                if any(r["symbol"] == plan.symbol for r in open_now):
                    if cq.message:
                        await self._reply(cq.message, f"ℹ️ {plan.symbol} için zaten açık bir pozisyonunuz var.")
                    return
                sig_id = self.journal.add_signal(plan, decision="APPROVED")
                warn = ""
                same_dir_count = sum(1 for r in open_now if r["direction"] == plan.direction)
                if self.settings.max_same_direction_positions > 0 and same_dir_count >= self.settings.max_same_direction_positions:
                    warn += (
                        f"\n⚠️ <i>Korelasyon uyarısı: Aynı yönde ({plan.direction}) {same_dir_count + 1} açık pozisyon oldu "
                        f"(önerilen maks: {self.settings.max_same_direction_positions}).</i>"
                    )
                if self.settings.max_open_positions > 0 and len(open_now) >= self.settings.max_open_positions:
                    warn += f"\n⚠️ <i>Not: Açık pozisyon sayısı {len(open_now) + 1} oldu (önerilen maks: {self.settings.max_open_positions}).</i>"
                pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
                if self.settings.daily_loss_limit_r > 0 and pf["today_r"] <= -self.settings.daily_loss_limit_r:
                    warn += f"\n⚠️ <i>Günlük zarar limiti aşıldı: Bugün {pf['today_r']:+.2f}R.</i>"
                card = format_signal_card_tr(plan, self.client.format_price, self.client.format_amount)
                try:
                    await cq.edit_message_text(
                        f"{card}\n\n✅ <b>ONAYLANDI (#{sig_id})</b> — Portföye eklendi, TP/SL otomatik takip ediliyor.{warn}",
                        parse_mode=ParseMode.HTML,
                        reply_markup=self._approved_keyboard(arg, sig_id, plan.symbol, signal_tf=plan.signal_tf),
                    )
                except Exception as exc:
                    if "not modified" not in str(exc).lower():
                        _log(f"Onay mesajı güncellenemedi: {exc}")
                return

        if action == "reject":
            async with self._action_lock:
                self.journal.add_signal(plan, decision="REJECTED")
                if plan.signal_tf == "1h" and plan.signal_bar_ts:
                    self._notified_1h_bars[(plan.symbol, plan.setup_type)] = plan.signal_bar_ts
                    self._save_notified_1h_bars()
                    cool_txt = "60 dk / bu 1s mum"
                else:
                    cool_txt = f"{self.settings.auto_scan_cooldown_min} dk"
                card = format_signal_card_tr(plan, self.client.format_price, self.client.format_amount)
                try:
                    await cq.edit_message_text(
                        f"{card}\n\n❌ <b>REDDEDİLDİ</b> — {cool_txt} boyunca tekrar bildirilmeyecek.",
                        parse_mode=ParseMode.HTML,
                        reply_markup=None,
                    )
                except Exception as exc:
                    if "not modified" not in str(exc).lower():
                        _log(f"Red mesajı güncellenemedi: {exc}")
                return

        if action == "pine":
            code = _format_tv_pinescript(plan, self.client.format_price)
            if cq.message:
                await self._reply(
                    cq.message,
                    f"📐 <b>{html.escape(plan.symbol)} TradingView Pine Script v5</b>\n"
                    f"<i>TradingView → Pine Editor'e yapıştırıp 'Add to chart' tıklayın (Giriş/SL/TP çizilir):</i>\n"
                    f"<pre><code>{html.escape(code)}</code></pre>",
                    parse_mode=ParseMode.HTML,
                )
            return

        if action == "chart":
            try:
                tf = plan.signal_tf
                tf_tr = _fmt_tf_tr(tf)
                df_chart = await self.client.fetch_ohlcv_df(plan.symbol, tf, limit=120)
                buf = render_signal_chart(df_chart, plan)
                if cq.message:
                    sent_photo = await cq.message.reply_photo(
                        photo=buf,
                        caption=f"📊 {plan.symbol} {tf_tr} Grafik ({plan.direction} | Skor: {plan.score}/100)",
                    )
                    self._remember_msg(sent_photo.chat_id, sent_photo.message_id)
            except Exception as exc:
                _log(f"Grafik hatası ({plan.symbol}): {exc}")
                if cq.message:
                    await self._reply(cq.message, "⚠️ Grafik üretilirken geçici hata oluştu, tekrar deneyin.")

    async def _notify_targets(self, app: Application, targets: set[int], msg: str) -> None:
        for chat_id in targets:
            try:
                sent_m = await app.bot.send_message(chat_id=chat_id, text=msg, parse_mode=ParseMode.HTML)
                self._remember_msg(chat_id, sent_m.message_id)
            except Exception as exc:
                _log(f"Takipçi mesaj hatası ({chat_id}): {exc}")

    @staticmethod
    def _has_stop_loss_order(trigger_orders: list[dict[str, Any]], expected_sl_id: str) -> bool:
        for o in trigger_orders:
            info = o.get("info") if isinstance(o.get("info"), dict) else {}
            oid = str(o.get("id") or info.get("algoId") or info.get("orderId") or "")
            if expected_sl_id and oid == expected_sl_id:
                return True
            otype = str(info.get("orderType") or o.get("type") or info.get("type") or "").upper()
            if "STOP" in otype and "TAKE_PROFIT" not in otype:
                return True
        return False

    @staticmethod
    def _has_take_profit_order(trigger_orders: list[dict[str, Any]]) -> bool:
        for o in trigger_orders:
            info = o.get("info") if isinstance(o.get("info"), dict) else {}
            otype = str(info.get("orderType") or o.get("type") or info.get("type") or "").upper()
            if "TAKE_PROFIT" in otype:
                return True
        return False

    @staticmethod
    def _compute_adaptive_chandelier_sl(
        direction: str,
        entry: float,
        orig_sl: float,
        cost_pct: float,
        peak_r: float,
        peak_price: float,
        live_atr_1h: float,
        mark_price: float,
        *,
        be_trigger_r: float = 1.2,
        tight_trigger_r: float = 2.5,
        mult_initial: float = 3.0,
        mult_tight: float = 2.0,
    ) -> tuple[float, float] | None:
        """M10 live-ATR adaptive Chandelier trailing stop above +be_trigger_r.

        - Below +be_trigger_r (+1.2R): returns None (initial SL breathes undisturbed).
        - At/above +be_trigger_r: locks at least breakeven+cost, then trails peak_price by
          mult_initial (3.0x live 1h ATR) until +tight_trigger_r (+2.5R), tightening to
          mult_tight (2.0x live 1h ATR) once profit >= +2.5R.
        - Always clamps >= 0.15*sl_dist away from live mark_price so Binance never rejects the stop.
        """
        sl_dist = abs(entry - orig_sl)
        if entry <= 0 or sl_dist <= 0 or peak_r < be_trigger_r:
            return None
        atr_use = live_atr_1h if (math.isfinite(live_atr_1h) and live_atr_1h > 0) else (sl_dist / 2.0)
        mult = mult_tight if peak_r >= tight_trigger_r else mult_initial

        if direction == "LONG":
            be_base = entry * (1.0 + cost_pct)
            ref_peak = max(peak_price, entry + peak_r * sl_dist) if peak_price > 0 else (entry + peak_r * sl_dist)
            ch_sl = ref_peak - mult * atr_use
            cand = max(be_base, ch_sl)
            if mark_price > 0:
                max_safe = mark_price - 0.15 * sl_dist
                if cand > max_safe:
                    cand = max_safe
            if cand < be_base - 1e-12:
                return None
            locked_r = max(0.0, (cand - be_base) / sl_dist)
        else:
            be_base = max(1e-9, entry * (1.0 - cost_pct))
            ref_peak = min(peak_price, max(1e-9, entry - peak_r * sl_dist)) if peak_price > 0 else max(1e-9, entry - peak_r * sl_dist)
            ch_sl = max(1e-9, ref_peak + mult * atr_use)
            cand = min(be_base, ch_sl)
            if mark_price > 0:
                min_safe = mark_price + 0.15 * sl_dist
                if cand < min_safe:
                    cand = min_safe
            if cand > be_base + 1e-12:
                return None
            locked_r = max(0.0, (be_base - cand) / sl_dist)
        return cand, round(locked_r, 2)

    async def _get_live_atr_1h(self, symbol: str, fallback_atr: float) -> float:
        """Returns latest closed 1h ATR14 cached for 5 minutes, falling back safely to entry ATR."""
        now_m = time.monotonic()
        cached = self._live_atr1h_cache.get(symbol)
        if cached is not None and (now_m - cached[0]) < 300.0 and cached[1] > 0:
            return cached[1]
        try:
            df1h = await self.client.fetch_ohlcv_df(symbol, "1h", limit=40, use_cache=True)
            if df1h is not None and len(df1h) >= 20:
                e1h = enrich_indicators(df1h, drop_live_bar=True)
                if not e1h.empty and "atr14" in e1h.columns:
                    val = float(e1h["atr14"].iloc[-1])
                    sane_scale = fallback_atr <= 0 or (0.15 * fallback_atr <= val <= 4.0 * fallback_atr)
                    if math.isfinite(val) and val > 0 and sane_scale:
                        if len(self._live_atr1h_cache) > 100:
                            self._live_atr1h_cache.clear()
                        self._live_atr1h_cache[symbol] = (now_m, val)
                        return val
        except Exception:
            pass
        return fallback_atr

    @staticmethod
    def _compute_profit_lock_sl(
        direction: str,
        entry: float,
        orig_sl: float,
        cost_pct: float,
        peak_r: float,
        mark_price: float,
    ) -> tuple[float, float] | None:
        """Stepped profit-lock + continuous trailing stop above +1.0R.
        Returns (target_sl_price, locked_r) or None if peak_r < 1.0 or unsafe vs mark_price.
        """
        sl_dist = abs(entry - orig_sl)
        if entry <= 0 or sl_dist <= 0 or peak_r < 1.0:
            return None
        if peak_r >= 2.20:
            lock_r = peak_r - 0.50
        elif peak_r >= 1.85:
            lock_r = 1.55
        elif peak_r >= 1.70:
            lock_r = 1.30
        elif peak_r >= 1.40:
            lock_r = 0.80
        else:
            lock_r = 0.10
        if direction == "LONG":
            be_base = entry * (1.0 + cost_pct)
            cand = be_base + lock_r * sl_dist
            if mark_price > 0:
                max_safe = mark_price - 0.15 * sl_dist
                if cand > max_safe:
                    cand = max_safe
                    lock_r = (cand - be_base) / sl_dist
            if lock_r < 0.10:
                return None
        else:
            be_base = max(1e-9, entry * (1.0 - cost_pct))
            cand = max(1e-9, be_base - lock_r * sl_dist)
            if mark_price > 0:
                min_safe = mark_price + 0.15 * sl_dist
                if cand < min_safe:
                    cand = min_safe
                    lock_r = (be_base - cand) / sl_dist
            if lock_r < 0.10:
                return None
        return cand, round(lock_r, 2)

    async def _reconcile_demo_positions(self, app: Application, now_utc: datetime | None = None) -> int:
        """Tracks demo-backed signals strictly from Binance Demo exchange state (never mainnet OHLCV)."""
        if not (self.demo.is_configured and self.demo.has_allowed_users):
            return 0
        if self._action_lock.locked():
            return 0
        async with self._action_lock:
            return await self._reconcile_demo_positions_unlocked(app, now_utc=now_utc)

    async def _reconcile_demo_positions_unlocked(self, app: Application, now_utc: datetime | None = None) -> int:
        demo_open_rows = [
            r for r in self.journal.get_open_signals() if self.journal.get_signal_meta(r).get("demo")
        ]
        if not demo_open_rows and not self.demo.is_connected:
            return 0

        dsnap = await self.demo.fetch_account_snapshot()
        live_by_sym = {p.symbol: p for p in dsnap.positions}
        targets = self._known_chats or self.settings.allowed_user_ids
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        updates = 0

        # Detect untracked orphan Demo positions (present on exchange, absent in SQLite)
        tracked_syms = {str(r["symbol"]) for r in demo_open_rows}
        for orphan_sym in sorted(set(live_by_sym) - tracked_syms):
            if orphan_sym in self._warned_orphans:
                continue
            self._warned_orphans.add(orphan_sym)
            opos = live_by_sym[orphan_sym]
            try:
                otrg = await self.demo.fetch_symbol_open_trigger_orders(orphan_sym)
            except Exception:
                otrg = None
            sl_warn = (
                "\n🚨 <b>SL YOK! Acil kontrol edin.</b>"
                if (otrg is not None and not self._has_stop_loss_order(otrg, ""))
                else ""
            )
            updates += 1
            await self._notify_targets(
                app,
                targets,
                f"⚠️ <b>Takipsiz Demo Pozisyon Tespit Edildi</b>\n"
                f"• <b>{html.escape(orphan_sym)}</b> ({opos.direction} {opos.leverage}x) "
                f"miktar: <code>{opos.contracts}</code> | PnL: <b>{opos.unrealized_pnl:+.2f}$</b>{sl_warn}",
            )
        self._warned_orphans &= set(live_by_sym)
        if not demo_open_rows:
            return updates

        for r in demo_open_rows:
            sig_id = int(r["id"])
            sym = str(r["symbol"])
            direction = str(r["direction"])
            meta = self.journal.get_signal_meta(r)
            try:
                created = datetime.fromisoformat(r["created_at"]).astimezone(timezone.utc)
            except Exception:
                created = now
            age_sec = (now - created).total_seconds()
            pos = live_by_sym.get(sym)

            if pos is None:
                if age_sec < 45:
                    continue
                await self.demo.cancel_symbol_orders(sym, only_if_flat=True)
                await asyncio.sleep(0.3)
                created_ms = int(created.timestamp() * 1000) - 60_000
                net_u, close_px = await self.demo.fetch_symbol_realized_pnl(sym, created_ms)
                ev_r: dict[str, Any] | None = None
                exact_lbl = "Gerçekleşen (Demo)"
                if net_u is not None:
                    risk_u = max(1e-9, float(r.get("risk_usdt") or 1.0))
                    ratio = net_u / risk_u
                    tp1_v = float(r.get("tp1") or 0.0)
                    orig_sl_dist = abs(float(r["entry"]) - float(r["sl"]))
                    tp_hit = False
                    if close_px and close_px > 0 and tp1_v > 0 and orig_sl_dist > 0:
                        if direction == "LONG":
                            tp_hit = close_px >= tp1_v - 0.15 * orig_sl_dist
                        else:
                            tp_hit = close_px <= tp1_v + 0.15 * orig_sl_dist
                    if tp_hit:
                        status = "TP"
                    elif r.get("status") == "PROFIT_TRAIL" and 0.05 <= ratio < 1.75:
                        status = "TRAIL_WIN"
                    elif ratio >= 0.30:
                        status = "TP"
                    elif ratio > -0.25:
                        status = "BE"
                    else:
                        status = "SL"
                    ev_r = self.journal.close_signal_exact(sig_id, status, net_u, close_price=close_px, now_utc=now)
                else:
                    px = close_px or float(r["entry"])
                    if px == float(r["entry"]):
                        try:
                            ps = await self.client.fetch_pair_snapshot(sym)
                            if ps and ps.last_price > 0:
                                px = ps.last_price
                        except Exception:
                            pass
                    ev_r = self.journal.manual_close_signal(sig_id, px, now_utc=now)
                    exact_lbl = "Tahmini"
                if ev_r:
                    updates += 1
                    pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
                    st_tr = STATUS_LABELS_TR.get(ev_r["new_status"], ev_r["new_status"])
                    px_txt = f" @ <code>{self.client.format_price(sym, ev_r['close_price'])}</code>" if ev_r.get("close_price") else ""
                    cls_hdr = "🔴 <b>Canlı Pozisyon Kapandı" if self.demo.is_live else "🧪 <b>Demo Pozisyon Kapandı"
                    msg = (
                        f"{cls_hdr} (#{sig_id})</b>\n"
                        f"• <b>{html.escape(sym)}</b> ({direction}){px_txt}\n"
                        f"• Durum: <b>{html.escape(st_tr)}</b> — Kalan emirler temizlendi.\n"
                        f"• {exact_lbl}: <b>{ev_r['realized_r']:+.2f}R</b> (<b>{ev_r['realized_usdt']:+.2f}$</b>) | "
                        f"Kasa: <b>${pf['current_equity']:,.2f}</b>"
                    )
                    await self._notify_targets(app, targets, msg)
                continue

            exit_mode = str(meta.get("exit_mode", "PARTIAL"))
            default_exp = (
                self.settings.signal_expiry_hours_tbe
                if exit_mode == "TBE"
                else (self.settings.signal_expiry_hours_1h if meta.get("signal_tf") == "1h" else self.settings.signal_expiry_hours)
            )
            exp_h = int(meta.get("expiry_hours") or default_exp)
            if age_sec >= exp_h * 3600 and r.get("status") != "PROFIT_TRAIL":
                ok_c, fill_px, err_c = await self.demo.close_symbol_position(sym, client_tag=f"e{sig_id}")
                if ok_c:
                    await asyncio.sleep(0.3)
                    created_ms = int(created.timestamp() * 1000) - 60_000
                    net_u, trade_px = await self.demo.fetch_symbol_realized_pnl(sym, created_ms)
                    use_px = fill_px or trade_px or pos.mark_price or float(r["entry"])
                    ev_e = (
                        self.journal.close_signal_exact(sig_id, "EXPIRED", net_u, close_price=use_px, now_utc=now)
                        if net_u is not None
                        else self.journal.manual_close_signal(sig_id, use_px, now_utc=now)
                    )
                    if ev_e:
                        updates += 1
                        pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
                        await self._notify_targets(
                            app,
                            targets,
                            f"⏱️ <b>Demo Pozisyon Süre Dolumu (#{sig_id})</b>\n"
                            f"• <b>{html.escape(sym)}</b> ({direction}) {exp_h}s doldu, piyasa ile kapatıldı.\n"
                            f"• Sonuç: <b>{ev_e['realized_r']:+.2f}R</b> (<b>{ev_e['realized_usdt']:+.2f}$</b>) | "
                            f"Kasa: <b>${pf['current_equity']:,.2f}</b>",
                        )
                else:
                    _log(f"Demo expiry kapatma hatası (#{sig_id} {sym}): {err_c}")
                continue

            if age_sec >= 45:
                trg_orders = await self.demo.fetch_symbol_open_trigger_orders(sym)
                exp_sl_id = str(meta.get("demo_sl_id") or "")
                if trg_orders is not None and not self._has_stop_loss_order(trg_orders, exp_sl_id):
                    want_sl = float(meta.get("demo_sl_price") or r["sl"])
                    ok_r, new_id, placed_px, err_r = await self.demo.ensure_stop_loss(
                        sym, direction, want_sl, pos.contracts, client_tag=f"slr{sig_id}"
                    )
                    if ok_r:
                        updates += 1
                        self.journal.update_signal_meta(sig_id, {"demo_sl_id": new_id, "demo_sl_price": placed_px})
                        await self._notify_targets(
                            app,
                            targets,
                            f"⚠️ <b>Eksik Demo SL Yeniden Kuruldu (#{sig_id})</b>\n"
                            f"• <b>{html.escape(sym)}</b> ({direction}) → <code>{self.client.format_price(sym, placed_px)}</code>",
                        )
                    else:
                        await self._notify_targets(
                            app,
                            targets,
                            f"🚨 <b>KRİTİK: Demo SL Eksik ve Kurulamadı (#{sig_id})</b>\n"
                            f"• <b>{html.escape(sym)}</b> ({direction}): <code>{html.escape(err_r)}</code>",
                        )
                if trg_orders is not None and not self._has_take_profit_order(trg_orders) and float(r.get("tp1") or 0.0) > 0:
                    tp_target = float(r["tp1"])
                    tp_side_ok = (
                        pos.mark_price <= 0
                        or ((tp_target > pos.mark_price) if direction == "LONG" else (tp_target < pos.mark_price))
                    )
                    if tp_side_ok:
                        ok_tp, tp_id, tp_px, _ = await self.demo.ensure_take_profit(
                            sym, direction, tp_target, pos.contracts, client_tag=f"tpr{sig_id}"
                        )
                        if ok_tp and tp_id:
                            updates += 1
                            self.journal.update_signal_meta(sig_id, {"demo_tp_ids": [tp_id]})
                            await self._notify_targets(
                                app,
                                targets,
                                f"🎯 <b>Eksik Demo TP Kuruldu (#{sig_id})</b>\n"
                                f"• <b>{html.escape(sym)}</b> ({direction}) → <code>{self.client.format_price(sym, tp_px)}</code>",
                            )

            # Live M10 adaptive ATR Chandelier trailing stop (arms at +tbe_be_trigger_r -> BE + 3.0x->2.0x live 1h ATR)
            if self.settings.enable_profit_lock_trailing and exit_mode in ("TBE", "FIXED"):
                entry_v = float(meta.get("demo_avg_price") or r["entry"])
                orig_sl = float(r["sl"])
                sl_dist = abs(entry_v - orig_sl)
                if entry_v > 0 and sl_dist > 0 and pos.mark_price > 0:
                    cur_r = (
                        (pos.mark_price - entry_v) / sl_dist
                        if direction == "LONG"
                        else (entry_v - pos.mark_price) / sl_dist
                    )
                    prev_peak = float(meta.get("demo_peak_r") or 0.0)
                    peak_r = max(prev_peak, cur_r)
                    prev_peak_px = float(meta.get("demo_peak_price") or 0.0)
                    if prev_peak_px <= 0:
                        prev_peak_px = (
                            entry_v + prev_peak * sl_dist
                            if direction == "LONG"
                            else max(1e-9, entry_v - prev_peak * sl_dist)
                        )
                    peak_px = (
                        max(prev_peak_px, pos.mark_price)
                        if direction == "LONG"
                        else min(prev_peak_px, pos.mark_price)
                    )
                    if peak_r > prev_peak + 0.05 or (
                        (direction == "LONG" and peak_px > prev_peak_px * 1.001)
                        or (direction == "SHORT" and peak_px < prev_peak_px * 0.999)
                    ):
                        self.journal.update_signal_meta(
                            sig_id,
                            {"demo_peak_r": round(peak_r, 3), "demo_peak_price": peak_px},
                        )
                    cost = float(meta.get("round_trip_cost_pct", 0.0013))
                    be_trig = max(0.5, float(self.settings.tbe_be_trigger_r))
                    lock_res = None
                    if peak_r >= be_trig:
                        fallback_atr = float(meta.get("atr_1h") or (sl_dist / 2.0))
                        live_atr = await self._get_live_atr_1h(sym, fallback_atr)
                        lock_res = self._compute_adaptive_chandelier_sl(
                            direction,
                            entry_v,
                            orig_sl,
                            cost,
                            peak_r,
                            peak_px,
                            live_atr,
                            pos.mark_price,
                            be_trigger_r=be_trig,
                            tight_trigger_r=float(self.settings.chandelier_tight_trigger_r),
                            mult_initial=float(self.settings.chandelier_atr_mult_initial),
                            mult_tight=float(self.settings.chandelier_atr_mult_tight),
                        )
                    if lock_res is not None:
                        cand_sl, lock_r = lock_res
                        cur_sl = float(meta.get("demo_sl_price") or orig_sl)
                        step_tol = 0.02 * sl_dist if r["status"] in ("OPEN", "BE_TRAIL") else 0.15 * sl_dist
                        improves = (cand_sl > cur_sl + step_tol) if direction == "LONG" else (cand_sl < cur_sl - step_tol)
                        if improves:
                            ok_sl, new_sl_id, err_sl = await self.demo.replace_stop_loss(
                                sym,
                                direction,
                                cand_sl,
                                str(meta.get("demo_sl_id") or ""),
                                client_tag=f"tr{sig_id}",
                                old_sl_price=cur_sl,
                            )
                            if ok_sl:
                                updates += 1
                                rnd_fn = getattr(self.demo, "round_price", None)
                                stored_sl = (rnd_fn(sym, cand_sl) or cand_sl) if callable(rnd_fn) else cand_sl
                                self.journal.mark_signal_status(sig_id, "PROFIT_TRAIL")
                                self.journal.update_signal_meta(
                                    sig_id,
                                    {
                                        "demo_be_moved": True,
                                        "demo_sl_id": new_sl_id,
                                        "demo_sl_price": stored_sl,
                                        "demo_locked_r": round(lock_r, 2),
                                        "demo_peak_r": round(peak_r, 3),
                                        "demo_peak_price": peak_px,
                                    },
                                )
                                lock_lbl = f"+{lock_r:.2f}R kâr kilidi" if lock_r > 0.0 else "Başabaş (BE) koruma"
                                await self._notify_targets(
                                    app,
                                    targets,
                                    f"🛡️ <b>Adaptif Chandelier Stop Güncellendi (#{sig_id})</b>\n"
                                    f"• <b>{html.escape(sym)}</b> ({direction}) zirve: <b>+{peak_r:.2f}R</b>\n"
                                    f"• Yeni SL (Mark): <code>{self.client.format_price(sym, stored_sl)}</code> "
                                    f"(<b>{lock_lbl}</b>)",
                                )
                            else:
                                if new_sl_id:
                                    self.journal.update_signal_meta(sig_id, {"demo_sl_id": new_sl_id})
                                if "KRİTİK" in err_sl:
                                    await self._notify_targets(
                                        app,
                                        targets,
                                        f"🚨 <b>KRİTİK: İz Süren SL Güncellenemedi (#{sig_id})</b>\n"
                                        f"• <b>{html.escape(sym)}</b> ({direction}): <code>{html.escape(err_sl)}</code>",
                                    )
            elif exit_mode == "TBE" and r["status"] == "OPEN" and not meta.get("demo_be_moved"):
                be_trig = float(meta.get("be_trigger_price") or 0.0)
                entry_v = float(meta.get("demo_avg_price") or r["entry"])
                cost = float(meta.get("round_trip_cost_pct", 0.0013))
                be_sl = float(
                    meta.get("sl_after_tp1")
                    or (entry_v * (1.0 + cost) if direction == "LONG" else entry_v * (1.0 - cost))
                )
                if be_trig > 0:
                    try:
                        df1h = await self.client.fetch_ohlcv_df(sym, "1h", limit=4, use_cache=True)
                        if len(df1h) >= 2:
                            bar = df1h.iloc[-2]
                            bar_ts_str = str(bar.name)
                            if bar_ts_str != str(meta.get("demo_be_last_bar") or ""):
                                bar_open = bar.name.to_pydatetime()
                                if bar_open.tzinfo is None:
                                    bar_open = bar_open.replace(tzinfo=timezone.utc)
                                bar_close = bar_open + timedelta(hours=1)
                                if bar_close > created:
                                    self.journal.update_signal_meta(sig_id, {"demo_be_last_bar": bar_ts_str})
                                    hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
                                    reached = (hi >= be_trig) if direction == "LONG" else (lo <= be_trig)
                                    safe_cl = (cl > be_sl) if direction == "LONG" else (cl < be_sl)
                                    mark_ok = (pos.mark_price > be_sl) if direction == "LONG" else (pos.mark_price < be_sl)
                                    if reached and safe_cl and (pos.mark_price <= 0 or mark_ok):
                                        old_sl_px = float(meta.get("demo_sl_price") or r["sl"])
                                        ok_sl, new_sl_id, err_sl = await self.demo.replace_stop_loss(
                                            sym, direction, be_sl, str(meta.get("demo_sl_id") or ""),
                                            client_tag=f"be{sig_id}", old_sl_price=old_sl_px,
                                        )
                                        if ok_sl:
                                            updates += 1
                                            rnd_fn = getattr(self.demo, "round_price", None)
                                            stored_be = (rnd_fn(sym, be_sl) or be_sl) if callable(rnd_fn) else be_sl
                                            self.journal.mark_signal_status(sig_id, "BE_TRAIL")
                                            self.journal.update_signal_meta(
                                                sig_id,
                                                {"demo_be_moved": True, "demo_sl_id": new_sl_id, "demo_sl_price": stored_be},
                                            )
                                            await self._notify_targets(
                                                app,
                                                targets,
                                                f"🛡️ <b>Demo SL Başabaşa Taşındı (#{sig_id})</b>\n"
                                                f"• <b>{html.escape(sym)}</b> ({direction}) +1R görüldü.\n"
                                                f"• Yeni SL (Mark): <code>{self.client.format_price(sym, stored_be)}</code>",
                                            )
                                        else:
                                            if new_sl_id:
                                                self.journal.update_signal_meta(sig_id, {"demo_sl_id": new_sl_id})
                                            if "KRİTİK" in err_sl:
                                                await self._notify_targets(
                                                    app,
                                                    targets,
                                                    f"🚨 <b>KRİTİK: BE SL Taşınamadı (#{sig_id})</b>\n"
                                                    f"• <b>{html.escape(sym)}</b> ({direction}): <code>{html.escape(err_sl)}</code>",
                                                )
                    except Exception as exc:
                        _log(f"Demo BE kontrol hatası (#{sig_id} {sym}): {exc}")

            if exit_mode == "PARTIAL" and r["status"] == "OPEN":
                init_qty = float(meta.get("demo_init_qty") or meta.get("demo_filled_qty") or 0.0)
                if init_qty > 0 and pos.contracts < init_qty * 0.85:
                    new_sl = float(meta.get("sl_after_tp1") or r["entry"])
                    old_sl_px = float(meta.get("demo_sl_price") or r["sl"])
                    ok_sl, new_sl_id, _ = await self.demo.replace_stop_loss(
                        sym, direction, new_sl, str(meta.get("demo_sl_id") or ""),
                        client_tag=f"t{sig_id}", old_sl_price=old_sl_px,
                    )
                    if ok_sl:
                        updates += 1
                        self.journal.mark_signal_status(sig_id, "TP1_TRAIL")
                        self.journal.update_signal_meta(sig_id, {"demo_sl_id": new_sl_id, "demo_sl_price": new_sl})
                        await self._notify_targets(
                            app,
                            targets,
                            f"🔔 <b>Demo TP1 Doldu — SL Taşındı (#{sig_id})</b>\n"
                            f"• <b>{html.escape(sym)}</b> ({direction}) kalan: <code>{pos.contracts}</code>\n"
                            f"• Yeni SL: <code>{self.client.format_price(sym, new_sl)}</code>",
                        )
        return updates

    async def _tracker_loop(self, app: Application) -> None:
        while True:
            try:
                await asyncio.sleep(max(10, int(self.settings.tracker_interval_sec)))
                events = await self.journal.evaluate_open_signals(
                    self.client,
                    expiry_hours=self.settings.signal_expiry_hours,
                    expiry_hours_1h=self.settings.signal_expiry_hours_1h,
                    include_demo=False,
                )
                if events:
                    _log(f"Takipçi (kağıt): {len(events)} pozisyon güncellemesi")
                    pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
                    targets = self._known_chats or self.settings.allowed_user_ids
                    for ev in events:
                        st_tr = STATUS_LABELS_TR.get(ev["new_status"], ev["new_status"])
                        msg = (
                            f"🔔 <b>Pozisyon Güncellemesi (#{ev['id']})</b>\n"
                            f"• <b>{html.escape(ev['symbol'])}</b> ({ev['direction']})\n"
                            f"• Durum: <b>{html.escape(st_tr)}</b>\n"
                            f"• Gerçekleşen: <b>{ev['realized_r']:+.2f}R</b> (<b>{ev['realized_usdt']:+.2f}$</b>)\n"
                            f"• Güncel Kasa: <b>${pf['current_equity']:,.2f}</b>"
                        )
                        await self._notify_targets(app, targets, msg)

                await self._run_sync_step(app)

                try:
                    await self._maybe_send_daily_summary(app)
                except Exception as exc:
                    _log(f"Günlük özet hatası: {exc}")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                _log(f"Takipçi döngüsü hatası: {self.demo.safe_err(exc)}")
                await asyncio.sleep(10)

    async def _run_sync_step(self, app: Application) -> int:
        targets = self._known_chats or self.settings.allowed_user_ids
        try:
            d_upd = await self._reconcile_demo_positions(app)
            if self._sync_alerted:
                try:
                    await self._notify_targets(
                        app,
                        targets,
                        f"✅ <b>{self._env_tag()} Bağlantısı Düzeldi</b>\n• Senkronizasyon normale döndü.",
                    )
                except Exception:
                    pass
            self._sync_fail_streak = 0
            self._sync_alerted = False
            if d_upd:
                _log(f"Takipçi ({self.demo.env_label.lower()}): {d_upd} pozisyon güncellemesi")
            return d_upd
        except Exception as exc:
            err_s = self.demo.safe_err(exc)
            self._sync_fail_streak += 1
            _log(f"{self.demo.env_label} pozisyon senkron hatası ({self._sync_fail_streak}): {err_s}")
            if self._sync_fail_streak >= 3 and not self._sync_alerted:
                self._sync_alerted = True
                try:
                    await self._notify_targets(
                        app,
                        targets,
                        f"⚠️ <b>{self._env_tag()} Senkronizasyon Uyarısı</b>\n"
                        f"• Borsa bağlantısı üst üste <b>{self._sync_fail_streak}</b> kez başarısız oldu:\n"
                        f"<code>{html.escape(err_s)}</code>",
                    )
                except Exception:
                    pass
            return 0

    async def _maybe_send_daily_summary(self, app: Application, now_utc: datetime | None = None) -> bool:
        """Sends one UTC daily summary at 00:05–00:30 UTC summarizing the previous UTC day."""
        if not self.settings.daily_summary_enabled:
            return False
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if not (now.hour == 0 and 5 <= now.minute <= 30):
            return False
        yday_str = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        if self.journal.get_setting("last_daily_summary_date") == yday_str:
            return False
        targets = self._known_chats or self.settings.allowed_user_ids
        if not targets:
            return False
        ds = self.journal.get_daily_summary(yday_str, self.settings.account_equity_usdt)
        bud = self._demo_budget_state()
        msg = (
            f"📊 <b>Günlük Özet ({yday_str} UTC)</b>\n"
            f"• Kapanan işlem: <b>{ds['total']}</b> ({ds['wins']}W / {ds['losses']}L)\n"
            f"• Dağılım: TP <b>{ds['tp']}</b> | İz Süren <b>{ds['trail_win']}</b> | SL <b>{ds['sl']}</b> | Süre <b>{ds['expired']}</b>\n"
            f"• Günlük Net: <b>{ds['net_r']:+.2f}R</b> (<b>{ds['net_usdt']:+.2f}$</b>)\n"
            f"• Güncel Kasa: <b>${ds['current_equity']:,.2f}</b>\n"
            f"• Açık {self.demo.env_label}: <b>{len(bud['demo_open'])}</b> | Açık Risk: <b>${bud['open_risk_usdt']:,.2f}</b>"
        )
        await self._notify_targets(app, targets, msg)
        self.journal.set_setting("last_daily_summary_date", yday_str)
        return True

    async def _auto_scan_loop(self, app: Application) -> None:
        while True:
            try:
                now = time.time()
                next_run = ((int(now) // 300) + 1) * 300 + 6
                await asyncio.sleep(max(5.0, next_run - now))

                if not self.auto_scan_enabled:
                    continue
                targets = self._known_chats or self.settings.allowed_user_ids
                if not targets or self.scan_lock.locked():
                    continue

                t_scan = time.monotonic()
                allowed_syms: set[str] | None = None
                if self._demo_ready(require_auto=True) and self.settings.demo_filter_unsupported_pairs:
                    if not self.demo.is_connected:
                        await self.demo.connect()
                    allowed_syms = self.demo.supported_symbols() or None
                async with self.scan_lock:
                    output = await scan_universe(
                        self.client,
                        self._effective_settings(),
                        liq_tracker=self.liq_tracker if self.settings.enable_liq_stream else None,
                        allowed_symbols=allowed_syms,
                    )
                scan_dt = time.monotonic() - t_scan
                if output.heatmap is not None and output.heatmap.total_pairs > 0:
                    self._heatmap_cache = (
                        time.monotonic(),
                        output.heatmap,
                        output.btc_regime.summary_tr,
                        output.scanned_count,
                    )

                now_utc_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                if not output.plans:
                    self._last_scan_at = time.time()
                    self._last_scan_summary = f"{now_utc_str} — {output.scanned_count} parite, 0 sinyal ({scan_dt:.1f}s)"
                    _log(
                        f"Oto-tarama: {output.scanned_count} parite | 0 sinyal | "
                        f"{scan_dt:.1f}s | liq_ws={self.liq_tracker.connected}"
                    )
                    continue

                cooldown_sec = self.settings.auto_scan_cooldown_min * 60
                now_mono = time.monotonic()
                open_rows = self.journal.get_open_signals()
                if self._demo_ready(require_auto=True):
                    open_symbols = {r["symbol"] for r in open_rows if self.journal.get_signal_meta(r).get("demo")}
                else:
                    open_symbols = {r["symbol"] for r in open_rows}
                pf = self.journal.get_portfolio_summary(self.settings.account_equity_usdt)
                loss_warn = ""
                if self.settings.daily_loss_limit_r > 0 and pf["today_r"] <= -self.settings.daily_loss_limit_r:
                    loss_warn = (
                        f"\n⚠️ <i>Günlük zarar limiti uyarısı: Bugün {pf['today_r']:+.2f}R "
                        f"({pf['today_pnl_usdt']:+.2f}$)</i>"
                    )

                sent = 0
                for plan in output.plans:
                    if sent >= self.settings.auto_scan_max_alerts_per_cycle:
                        break
                    if plan.symbol in open_symbols:
                        continue
                    if plan.signal_tf == "1h" and plan.signal_bar_ts:
                        bar_key = (plan.symbol, plan.setup_type)
                        if self._notified_1h_bars.get(bar_key) == plan.signal_bar_ts:
                            continue
                        if self.journal.has_recent_signal(plan.symbol, minutes=self.settings.auto_scan_cooldown_1h_hours * 60):
                            continue
                    else:
                        last_ts = self._last_notified.get(plan.symbol, 0.0)
                        if now_mono - last_ts < cooldown_sec:
                            continue
                        if self.journal.has_recent_signal(plan.symbol, minutes=self.settings.auto_scan_cooldown_min):
                            continue

                    self._last_notified[plan.symbol] = now_mono
                    if plan.signal_tf == "1h" and plan.signal_bar_ts:
                        self._notified_1h_bars[(plan.symbol, plan.setup_type)] = plan.signal_bar_ts
                        self._save_notified_1h_bars()
                    key = self._cache_plan(plan)
                    card = format_signal_card_tr(plan, self.client.format_price, self.client.format_amount)
                    text = f"🔔 <b>OTOMATİK SCALP SİNYALİ</b>{loss_warn}\n\n{card}"
                    kb = self._plan_keyboard(key, plan.symbol, plan.signal_tf)
                    if self._demo_ready(require_auto=True):
                        async with self._action_lock:
                            d_id, d_rc, d_err = await self._execute_demo_entry(plan)
                        if d_id is not None and d_rc is not None:
                            open_symbols.add(plan.symbol)
                            text = f"{card}\n\n{self._format_demo_receipt_tr(d_id, d_rc, auto=True)}"
                            kb = self._approved_keyboard(key, d_id, plan.symbol, is_demo=True, signal_tf=plan.signal_tf)
                            _log(f"Oto-{self.demo.env_label.lower()} açıldı: #{d_id} {plan.symbol} {plan.direction} qty={d_rc.filled_qty} @ {d_rc.avg_price}")
                        else:
                            _log(f"Oto-{self.demo.env_label.lower()} atlandı: {plan.symbol} ({plan.direction}) — {d_err}")
                            text += f"\n\nℹ️ <i>{self.demo.env_label} oto-emir atlandı: {html.escape(d_err)}</i>"
                    for chat_id in targets:
                        try:
                            sent_m = await app.bot.send_message(
                                chat_id=chat_id,
                                text=text,
                                parse_mode=ParseMode.HTML,
                                reply_markup=kb,
                            )
                            self._remember_msg(chat_id, sent_m.message_id)
                        except Exception as exc:
                            _log(f"Sinyal mesaj hatası ({chat_id}): {exc}")
                    sent += 1
                self._last_scan_at = time.time()
                self._last_scan_summary = (
                    f"{now_utc_str} — {output.scanned_count} parite, {len(output.plans)} aday, {sent} gönderildi ({scan_dt:.1f}s)"
                )
                _log(
                    f"Oto-tarama: {output.scanned_count} parite | {len(output.plans)} aday | "
                    f"{sent} gönderildi | {scan_dt:.1f}s | liq_ws={self.liq_tracker.connected}"
                )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                _log(f"Oto-tarama döngüsü hatası: {exc}")
                await asyncio.sleep(15)

    async def _post_init(self, app: Application) -> None:
        await self.client.connect()
        try:
            await app.bot.set_my_commands(BOT_COMMANDS)
            await app.bot.set_chat_menu_button(menu_button=MenuButtonCommands())
        except Exception as exc:
            _log(f"Komut menüsü güncellenemedi: {exc}")
        if self.demo.is_configured:
            ok_d, msg_d = await self.demo.connect()
            _log(f"{self.demo.env_label} başlatma: {'OK' if ok_d else 'HATA'} — {msg_d}")
        if self.settings.enable_liq_stream:
            self.liq_tracker.start()
        self._tracker_task = asyncio.create_task(self._tracker_loop(app))
        self._autoscan_task = asyncio.create_task(self._auto_scan_loop(app))
        env_str = "LIVE" if self.demo.is_live else "DEMO"
        _log(
            f"Bot hazır | env={env_str} | top_n={self.settings.top_n_pairs} | "
            f"kasa=${self.settings.account_equity_usdt:,.1f} | "
            f"risk=%{self.settings.risk_per_trade_pct:.2f} | "
            f"liq_stream={self.settings.enable_liq_stream} | mode={self.demo_mode if self.demo.is_configured else 'off'}"
        )

    async def _post_shutdown(self, app: Application) -> None:
        await self.liq_tracker.stop()
        for task in (self._tracker_task, self._autoscan_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        await self.demo.close()
        await self.client.close()

    def build_application(self) -> Application:
        app = (
            Application.builder()
            .token(self.settings.telegram_bot_token)
            .post_init(self._post_init)
            .post_shutdown(self._post_shutdown)
            .build()
        )
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_help))
        app.add_handler(CommandHandler("scan", self.cmd_scan))
        app.add_handler(CommandHandler(["heatmap", "isi"], self.cmd_heatmap))
        app.add_handler(CommandHandler("watch", self.cmd_watch))
        app.add_handler(CommandHandler(["portfoy", "portfolio"], self.cmd_portfolio))
        app.add_handler(CommandHandler("stats", self.cmd_stats))
        app.add_handler(CommandHandler(["durum", "status"], self.cmd_status))
        app.add_handler(CommandHandler(["demo", "live"], self.cmd_demo))
        app.add_handler(CommandHandler("kill", self.cmd_kill))
        app.add_handler(CommandHandler(["clear", "temizle"], self.cmd_clear))
        app.add_handler(CommandHandler("open", self.cmd_open))
        app.add_handler(CommandHandler("close", self.cmd_close))
        app.add_handler(CommandHandler("risk", self.cmd_risk))
        app.add_handler(CallbackQueryHandler(self.on_callback))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.on_quick_button))
        return app
