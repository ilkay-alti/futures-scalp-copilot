from __future__ import annotations

import asyncio
import html
import time
import uuid
from typing import Callable

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
)

from src.analysis.scanner import scan_single_symbol, scan_universe
from src.analysis.scorer import SETUP_NAMES_TR
from src.bot.chart import render_signal_chart
from src.config import Settings
from src.exchange.binance_client import BinanceFuturesClient
from src.risk.planner import TradePlan
from src.storage.journal import SignalJournal

STATUS_LABELS_TR = {
    "OPEN": "AÇIK",
    "TP1_TRAIL": "TP1 Alındı (Stop -0.35R)",
    "TP2_BE": "TP2 Alındı (Stop Başabaş)",
    "TP3": "TP3 Tamamlandı",
    "SL": "Stop Oldu",
    "EXPIRED": "Süre Doldu",
}


def format_signal_card_tr(plan: TradePlan, price_fmt: Callable[[str, float], str]) -> str:
    dir_emoji = "🟢" if plan.direction == "LONG" else "🔴"
    dir_tr = "LONG (ALIŞ)" if plan.direction == "LONG" else "SHORT (SATIŞ)"
    p = lambda val: price_fmt(plan.symbol, val)

    oi_txt = f"%{plan.oi_delta_15m_pct:+.2f}" if plan.oi_delta_15m_pct is not None else "Veri yok"
    ob_txt = f"{plan.orderbook_imbalance:+.2f}" if plan.orderbook_imbalance is not None else "Veri yok"
    reasons_html = "\n".join(f"• {html.escape(r)}" for r in plan.reasons_tr)

    tf_tr = "15d" if plan.signal_tf == "15m" else "5d"
    return (
        f"{dir_emoji} <b>{html.escape(plan.symbol)}</b> — <b>{dir_tr}</b> [{tf_tr}]\n"
        f"📌 <b>Kurulum:</b> {html.escape(plan.setup_name_tr)} | <b>Skor:</b> {plan.score}/100\n\n"
        f"🎯 <b>Giriş Bölgesi:</b> <code>{p(plan.entry_zone_low)}</code> - <code>{p(plan.entry_zone_high)}</code> "
        f"(Anlık: <code>{p(plan.entry_price)}</code>)\n"
        f"🛑 <b>Stop Loss:</b> <code>{p(plan.stop_loss)}</code> (-%{plan.sl_pct * 100:.2f})\n"
        f"✅ <b>TP1 (%40 | Stop→{p(plan.sl_after_tp1)}):</b> <code>{p(plan.tp1)}</code> (Net {plan.net_rr_tp1:.2f}R)\n"
        f"✅ <b>TP2 (%40 | Stop→BE):</b> <code>{p(plan.tp2)}</code> (Net {plan.net_rr_tp2:.2f}R)\n"
        f"✅ <b>TP3 (%20):</b> <code>{p(plan.tp3)}</code> (Net {plan.net_rr_tp3:.2f}R)\n\n"
        f"⚖️ <b>Güvenli Kaldıraç:</b> {plan.recommended_leverage}x (İzole)\n"
        f"💰 <b>Pozisyon Büyüklüğü:</b> ${plan.notional_usdt:,.1f} "
        f"(Teminat: ${plan.margin_usdt:,.1f} | Risk: ${plan.risk_usdt:,.2f})\n"
        f"📊 <b>Türev Veri:</b> Fonlama %{plan.funding_rate * 100:+.4f} | 15d OI: {oi_txt} | Emir Dengesi: {ob_txt}\n"
        f"🌐 <b>BTC Durumu:</b> {html.escape(plan.btc_summary_tr)}\n\n"
        f"<b>Gerekçe:</b>\n{reasons_html}"
    )


def format_signal_card_plain_tr(plan: TradePlan, price_fmt: Callable[[str, float], str]) -> str:
    p = lambda val: price_fmt(plan.symbol, val)
    oi_txt = f"%{plan.oi_delta_15m_pct:+.2f}" if plan.oi_delta_15m_pct is not None else "Veri yok"
    ob_txt = f"{plan.orderbook_imbalance:+.2f}" if plan.orderbook_imbalance is not None else "Veri yok"
    reasons_txt = "\n  - ".join(plan.reasons_tr)
    tf_tr = "15d" if plan.signal_tf == "15m" else "5d"
    return (
        f"[{plan.symbol}] YÖN: {plan.direction} [{tf_tr}] | Kurulum: {plan.setup_name_tr} | Skor: {plan.score}/100\n"
        f"  Giriş Bölgesi: {p(plan.entry_zone_low)} - {p(plan.entry_zone_high)} (Anlık: {p(plan.entry_price)})\n"
        f"  Stop Loss    : {p(plan.stop_loss)} (-%{plan.sl_pct * 100:.2f})\n"
        f"  TP1 (%40)    : {p(plan.tp1)} (Net {plan.net_rr_tp1:.2f}R | Stop→{p(plan.sl_after_tp1)})\n"
        f"  TP2 (%40 BE) : {p(plan.tp2)} (Net {plan.net_rr_tp2:.2f}R)\n"
        f"  TP3 (%20)    : {p(plan.tp3)} (Net {plan.net_rr_tp3:.2f}R)\n"
        f"  Güvenli Kaldıraç: {plan.recommended_leverage}x | Pozisyon: ${plan.notional_usdt:,.1f} "
        f"(Teminat: ${plan.margin_usdt:,.1f} | Risk: ${plan.risk_usdt:,.2f})\n"
        f"  Türev Veri   : Fonlama %{plan.funding_rate * 100:+.4f} | 15d OI: {oi_txt} | Emir Dengesi: {ob_txt}\n"
        f"  BTC Durumu   : {plan.btc_summary_tr}\n"
        f"  Gerekçe:\n  - {reasons_txt}"
    )


class ScalpTelegramBot:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = BinanceFuturesClient(cache_ttl_sec=settings.ohlcv_cache_ttl_sec)
        self.journal = SignalJournal(db_path=settings.db_path)
        self.scan_lock = asyncio.Lock()
        self._plan_cache: dict[str, tuple[float, TradePlan]] = {}
        self._known_chats: set[int] = set()
        self._bg_task: asyncio.Task[None] | None = None

    def _is_authorized(self, update: Update) -> bool:
        allowed = self.settings.allowed_user_ids
        if not allowed:
            return True
        user = update.effective_user
        return user is not None and user.id in allowed

    async def _guard(self, update: Update) -> bool:
        if not self._is_authorized(update):
            if update.effective_message:
                await update.effective_message.reply_text("Bu botu kullanma yetkiniz yok.")
            return False
        if update.effective_chat:
            self._known_chats.add(update.effective_chat.id)
        return True

    def _cache_plan(self, plan: TradePlan) -> str:
        now = time.monotonic()
        expired = [k for k, (ts, _) in self._plan_cache.items() if now - ts > 3600]
        for k in expired:
            del self._plan_cache[k]
        key = uuid.uuid4().hex[:8]
        self._plan_cache[key] = (now, plan)
        return key

    def _plan_keyboard(self, plan_key: str, symbol: str) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🔄 Yenile", callback_data=f"refresh:{symbol}"),
                    InlineKeyboardButton("📊 Grafik", callback_data=f"chart:{plan_key}"),
                    InlineKeyboardButton("📌 Takibe Al", callback_data=f"track:{plan_key}"),
                ]
            ]
        )

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update):
            return
        await self.cmd_help(update, context)

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update):
            return
        msg = (
            "<b>Binance USDT-M Kaldıraçlı Scalp Analiz Botu</b>\n\n"
            "<b>Komutlar:</b>\n"
            "• <code>/scan</code> — En yüksek hacimli ilk 30 pariteyi tarar\n"
            "• <code>/scan BTC</code> — Tek parite için derin MTF + türev analizi\n"
            "• <code>/stats</code> — Takipteki sinyallerin kazanma oranı ve R performansı\n"
            "• <code>/open</code> — Şu an açık olan takip sinyallerini listeler\n"
            "• <code>/risk 1000 1.0</code> — Kasa (USDT) ve işlem başı risk (%) ayarlar\n"
            "• <code>/help</code> — Yardım menüsü\n\n"
            f"⚙️ <b>Aktif Risk:</b> Kasa ${self.settings.account_equity_usdt:,.0f} | "
            f"Risk %{self.settings.risk_per_trade_pct:.2f} | Maks Kaldıraç {self.settings.max_leverage}x"
        )
        if update.effective_message:
            await update.effective_message.reply_text(msg, parse_mode=ParseMode.HTML)

    async def cmd_risk(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update):
            return
        args = context.args or []
        if len(args) != 2:
            if update.effective_message:
                await update.effective_message.reply_text(
                    "Kullanım: <code>/risk 1000 1.0</code> (Kasa USDT ve Risk %)",
                    parse_mode=ParseMode.HTML,
                )
            return
        try:
            equity = float(args[0])
            risk_pct = float(args[1])
            if equity <= 0 or not (0.1 <= risk_pct <= 10.0):
                raise ValueError
        except ValueError:
            if update.effective_message:
                await update.effective_message.reply_text("Geçersiz değer. Kasa > 0 ve Risk %0.1 - %10.0 arasında olmalı.")
            return

        self.settings.account_equity_usdt = equity
        self.settings.risk_per_trade_pct = risk_pct
        if update.effective_message:
            await update.effective_message.reply_text(
                f"✅ Risk ayarları güncellendi: Kasa <b>${equity:,.1f}</b> | İşlem Riski <b>%{risk_pct:.2f}</b>",
                parse_mode=ParseMode.HTML,
            )

    async def cmd_scan(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return

        if context.args:
            query = context.args[0]
            status_msg = await update.effective_message.reply_text(
                f"🔍 <b>{html.escape(query.upper())}</b> analiz ediliyor...",
                parse_mode=ParseMode.HTML,
            )
            async with self.scan_lock:
                res = await scan_single_symbol(self.client, query, self.settings)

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
            text = format_signal_card_tr(res.plan, self.client.format_price)
            await status_msg.edit_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=self._plan_keyboard(key, res.plan.symbol),
            )
            return

        if self.scan_lock.locked():
            await update.effective_message.reply_text("⏳ Halihazırda bir tarama sürüyor, lütfen tamamlanmasını bekleyin.")
            return

        status_msg = await update.effective_message.reply_text(
            f"🔍 İlk {self.settings.top_n_pairs} USDT-M paritesi taranıyor... 0/{self.settings.top_n_pairs}"
        )

        async def _progress(done: int, total: int) -> None:
            try:
                await status_msg.edit_text(f"🔍 Piyasa taranıyor... {done}/{total}")
            except Exception:
                pass

        async with self.scan_lock:
            output = await scan_universe(self.client, self.settings, progress_cb=_progress)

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
            card = format_signal_card_tr(plan, self.client.format_price)
            await update.effective_message.reply_text(
                card,
                parse_mode=ParseMode.HTML,
                reply_markup=self._plan_keyboard(key, plan.symbol),
            )

    async def cmd_stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        st = self.journal.get_stats()
        lines = [
            "📊 <b>Canlı Sinyal Takip İstatistikleri</b>",
            f"• Toplam Takip: <b>{st['total']}</b> (Açık: {st['open_count']} | Kapalı: {st['closed_count']})",
            f"• Kazanan / Kaybeden: <b>{st['wins']}</b> / <b>{st['losses']}</b>",
            f"• Kazanma Oranı: <b>%{st['win_rate']:.1f}</b>",
            f"• Toplam Net R: <b>{st['total_r']:+.2f}R</b> | Ortalama: <b>{st['avg_r']:+.3f}R</b>",
        ]
        for setup_key, sb in st["by_setup"].items():
            wr = (sb["wins"] / sb["total"] * 100.0) if sb["total"] else 0.0
            name_tr = SETUP_NAMES_TR.get(setup_key, setup_key)
            lines.append(f"  ↳ {html.escape(name_tr)}: {sb['total']} işlem | %{wr:.1f} | {sb['total_r']:+.2f}R")
        await update.effective_message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)

    async def cmd_open(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.effective_message:
            return
        rows = self.journal.get_open_signals()
        if not rows:
            await update.effective_message.reply_text("Şu an takipte açık sinyal bulunmuyor.")
            return
        lines = ["📌 <b>Takipteki Açık Sinyaller</b>"]
        for r in rows[:15]:
            st_tr = STATUS_LABELS_TR.get(r["status"], r["status"])
            p = lambda v: self.client.format_price(r["symbol"], float(v))
            lines.append(
                f"• #{r['id']} <b>{html.escape(r['symbol'])}</b> {r['direction']} | "
                f"Giriş: <code>{p(r['entry'])}</code> | SL: <code>{p(r['sl'])}</code> | "
                f"TP2: <code>{p(r['tp2'])}</code> | Durum: {html.escape(st_tr)}"
            )
        await update.effective_message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)

    async def on_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update) or not update.callback_query:
            return
        cq = update.callback_query
        await cq.answer()
        data = cq.data or ""
        if ":" not in data:
            return
        action, arg = data.split(":", 1)

        if action == "refresh":
            res = await scan_single_symbol(self.client, arg, self.settings)
            if res.plan is None:
                reasons = ", ".join(res.diagnostics_tr)
                await cq.edit_message_text(
                    f"ℹ️ <b>{html.escape(arg)}</b> yenilendi: Aktif kurulum artık geçerli değil.\n({html.escape(reasons)})",
                    parse_mode=ParseMode.HTML,
                )
                return
            key = self._cache_plan(res.plan)
            await cq.edit_message_text(
                format_signal_card_tr(res.plan, self.client.format_price),
                parse_mode=ParseMode.HTML,
                reply_markup=self._plan_keyboard(key, res.plan.symbol),
            )
            return

        cached = self._plan_cache.get(arg)
        if not cached:
            if cq.message:
                await cq.message.reply_text("⏳ Bu sinyal kartı zaman aşımına uğradı, lütfen yeniden tarayın.")
            return
        _, plan = cached

        if action == "track":
            if self.journal.has_recent_signal(plan.symbol, minutes=30):
                if cq.message:
                    await cq.message.reply_text(f"ℹ️ {plan.symbol} son 30 dakika içinde zaten takibe alınmış.")
                return
            sig_id = self.journal.add_signal(plan)
            if cq.message:
                await cq.message.reply_text(
                    f"📌 <b>{html.escape(plan.symbol)}</b> ({plan.direction}) takibe alındı (#{sig_id}). "
                    "TP/SL gerçekleşmeleri otomatik bildirilecek.",
                    parse_mode=ParseMode.HTML,
                )
            return

        if action == "chart":
            tf = plan.signal_tf
            tf_tr = "15d" if tf == "15m" else "5d"
            df_chart = await self.client.fetch_ohlcv_df(plan.symbol, tf, limit=120)
            buf = render_signal_chart(df_chart, plan)
            if cq.message:
                await cq.message.reply_photo(
                    photo=buf,
                    caption=f"📊 {plan.symbol} {tf_tr} Grafik ({plan.direction} | Skor: {plan.score}/100)",
                )

    async def _tracker_loop(self, app: Application) -> None:
        while True:
            try:
                await asyncio.sleep(60)
                events = await self.journal.evaluate_open_signals(
                    self.client, expiry_hours=self.settings.signal_expiry_hours
                )
                for ev in events:
                    st_tr = STATUS_LABELS_TR.get(ev["new_status"], ev["new_status"])
                    msg = (
                        f"🔔 <b>Sinyal Güncellemesi (#{ev['id']})</b>\n"
                        f"• <b>{html.escape(ev['symbol'])}</b> ({ev['direction']})\n"
                        f"• Durum: <b>{html.escape(st_tr)}</b>\n"
                        f"• Gerçekleşen Net R: <b>{ev['realized_r']:+.2f}R</b>"
                    )
                    targets = self._known_chats or self.settings.allowed_user_ids
                    for chat_id in targets:
                        try:
                            await app.bot.send_message(chat_id=chat_id, text=msg, parse_mode=ParseMode.HTML)
                        except Exception:
                            pass
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(10)

    async def _post_init(self, app: Application) -> None:
        await self.client.connect()
        self._bg_task = asyncio.create_task(self._tracker_loop(app))

    async def _post_shutdown(self, app: Application) -> None:
        if self._bg_task:
            self._bg_task.cancel()
            try:
                await self._bg_task
            except asyncio.CancelledError:
                pass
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
        app.add_handler(CommandHandler("stats", self.cmd_stats))
        app.add_handler(CommandHandler("open", self.cmd_open))
        app.add_handler(CommandHandler("risk", self.cmd_risk))
        app.add_handler(CallbackQueryHandler(self.on_callback))
        return app
