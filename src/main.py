from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from src.analysis.scanner import scan_single_symbol, scan_universe
from src.backtest.runner import format_backtest_report_tr, run_backtest
from src.bot.telegram_app import ScalpTelegramBot, format_signal_card_plain_tr
from src.config import get_settings
from src.exchange.binance_client import BinanceFuturesClient


async def _run_scan_once(symbol: str | None) -> int:
    settings = get_settings()
    client = BinanceFuturesClient(cache_ttl_sec=settings.ohlcv_cache_ttl_sec)
    try:
        if symbol:
            res = await scan_single_symbol(client, symbol, settings)
            if res.btc_regime:
                print(f"BTC Durumu: {res.btc_regime.summary_tr}")
            if res.plan is None:
                print(f"\n{res.symbol or symbol.upper()} için aktif kurulum bulunamadı:")
                for reason in res.diagnostics_tr:
                    print(f"  - {reason}")
                return 0
            print("\n" + format_signal_card_plain_tr(res.plan, client.format_price))
            return 0

        out = await scan_universe(client, settings)
        print(f"Tarama Tamamlandı | Taranan Parite: {out.scanned_count}")
        print(f"BTC Durumu: {out.btc_regime.summary_tr}")
        if not out.plans:
            print("\nAktif yüksek olasılıklı scalp kurulumu bulunamadı.")
            if out.near_misses_tr:
                print("Eşiğe Yaklaşanlar:")
                for item in out.near_misses_tr:
                    print(f"  - {item}")
            return 0

        print(f"\nBulunan Kurulumlar ({len(out.plans)}):")
        for plan in out.plans[:5]:
            print("\n" + format_signal_card_plain_tr(plan, client.format_price))
        return 0
    finally:
        await client.close()


async def _run_backtest(
    symbols_csv: str,
    bars: int,
    setup_filter: str,
    equity: float | None,
    risk_pct: float | None,
    max_open: int | None,
    maker: bool,
    no_session: bool,
) -> int:
    settings = get_settings()
    updates: dict[str, float | int | bool] = {}
    if equity is not None:
        updates["account_equity_usdt"] = equity
    if risk_pct is not None:
        updates["risk_per_trade_pct"] = risk_pct
    if max_open is not None:
        updates["max_open_positions"] = max_open
    if maker:
        updates["taker_fee_pct"] = 0.0002
        updates["slippage_pct"] = 0.00005
        updates["min_sl_pct"] = 0.0045
    if setup_filter.upper() == "B":
        updates["enable_setup_b_reversal"] = True
    elif setup_filter.upper() == "C":
        updates["enable_setup_c_breakout"] = True
    elif setup_filter.upper() == "F":
        updates["enable_setup_f_oi_breakout"] = True
    if no_session:
        updates["enable_session_filter"] = False
    if updates:
        settings = settings.model_copy(update=updates)

    client = BinanceFuturesClient(cache_ttl_sec=settings.ohlcv_cache_ttl_sec)
    symbols = [s.strip() for s in symbols_csv.split(",") if s.strip()]
    try:
        reports = await run_backtest(client, symbols, bars_5m=bars, settings=settings, setup_filter=setup_filter)
        print(format_backtest_report_tr(reports, settings=settings))
        return 0
    finally:
        await client.close()


async def _run_check_live() -> int:
    import os
    import stat

    settings = get_settings()
    bot = ScalpTelegramBot(settings)
    env_lbl = "LIVE (CANLI)" if settings.is_live_requested else "DEMO"
    print(f"=== PRE-FLIGHT KONTROL ({env_lbl}) ===")
    print(f"TRADING_ENV={settings.trading_env} | LIVE_TRADING_ENABLED={settings.live_trading_enabled} | HOST={bot.demo.allowed_host}")
    print(f"DB={settings.effective_db_path} | Allowlist={len(settings.allowed_user_ids)} kullanıcı")
    for p in (".env", "data", settings.effective_db_path):
        if os.path.exists(p):
            mode = oct(stat.S_IMODE(os.stat(p).st_mode))[2:]
            print(f"İzin {p}: {mode}")
    max_not = settings.live_max_notional_usdt if settings.is_live_requested else settings.demo_max_notional_usdt
    print(
        f"M10 Limitler: kasa=${settings.account_equity_usdt:.1f} | risk=%{settings.risk_per_trade_pct:.2f} "
        f"({'Bileşik' if settings.enable_auto_compounding else 'Sabit'}) | "
        f"kota={settings.max_open_positions}/{settings.max_same_direction_positions} | "
        f"açık_risk=%{settings.max_open_risk_pct:.1f} | tampon=%{int(settings.margin_reserve_pct*100)} | "
        f"günlük=-{settings.daily_loss_limit_r:.1f}R | max_not=${max_not:.0f} | "
        f"TP={settings.tbe_tp_r:.1f}R | Chandelier={settings.chandelier_atr_mult_initial:.1f}→{settings.chandelier_atr_mult_tight:.1f}×ATR | "
        f"RS72={settings.enable_rs72_ranking}"
    )
    print(
        f"Filtreler: ASIA_BO={settings.enable_setup_asia_bo} | SQZ_BO={settings.enable_setup_sqz_bo} | "
        f"RSI_HOOK={settings.enable_setup_rsi_hook} | CROWDED={settings.enable_setup_d_crowded_squeeze} | "
        f"LIQ_FLUSH={settings.enable_setup_e_long_liq_flush} | BTC4H={settings.require_btc_4h_on_breakouts} | "
        f"EMA200={settings.require_1h_ema200_on_breakouts} | Wick<={settings.max_breakout_wick_ratio:.2f}"
    )
    try:
        ok, msg = await bot.demo.connect()
        print(f"Bağlantı (One-Way / Single-Asset): {'OK' if ok else 'HATA'} — {msg}")
        if not ok:
            return 1
        snap = await bot.demo.fetch_account_snapshot()
        print(
            f"Hesap: toplam=${snap.usdt_total:,.2f} | serbest=${snap.usdt_free:,.2f} "
            f"(tampon=${bot.demo.min_free_usdt:,.2f}) | açık_poz={len(snap.positions)} | "
            f"emir={snap.open_orders_count} normal / {snap.open_trigger_orders_count} SL-TP"
        )
        return 0
    finally:
        await bot.demo.close()
        await bot.client.close()


def configure_logging() -> None:
    """Suppresses noisy HTTP client logs that could expose bot token URLs."""
    for logger_name in ("httpx", "httpcore"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Binance USDT-M Kaldıraçlı Scalp Analiz ve Telegram Botu"
    )
    parser.add_argument("--scan-once", action="store_true", help="Canlı piyasa taramasını bir kez çalıştırır")
    parser.add_argument("--check-live", action="store_true", help="0 emirle borsa bağlantısı, One-Way/Single-Asset ve M2 limitlerini doğrular")
    parser.add_argument("--symbol", type=str, default=None, help="--scan-once için tek sembol (örn. BTC)")
    parser.add_argument("--backtest", action="store_true", help="Geçmiş veride zero-lookahead backtest çalıştırır")
    parser.add_argument("--symbols", type=str, default="BTC,ETH,SOL", help="Backtest sembolleri (virgüllü)")
    parser.add_argument("--bars", type=int, default=800, help="Backtest için 5m bar sayısı")
    parser.add_argument(
        "--setup",
        type=str,
        default="all",
        choices=["all", "A", "B", "C", "D", "E", "F"],
        help="Backtest kurulum filtresi: all, A, B, C, D, E, F",
    )
    parser.add_argument("--equity", type=float, default=None, help="Backtest başlangıç kasası (USDT)")
    parser.add_argument("--risk", type=float, default=None, help="Backtest işlem başı risk yüzdesi")
    parser.add_argument("--max-open", type=int, default=None, help="Aynı anda açık maksimum pozisyon")
    parser.add_argument("--maker", action="store_true", help="Limit/Maker (%0.02 komisyon + %0.01 kayma) ile backtest")
    parser.add_argument("--no-session", action="store_true", help="07-16 UTC seans filtresini devre dışı bırak")
    args = parser.parse_args()

    if args.check_live:
        return asyncio.run(_run_check_live())

    if args.scan_once:
        return asyncio.run(_run_scan_once(args.symbol))

    if args.backtest:
        return asyncio.run(
            _run_backtest(
                args.symbols,
                args.bars,
                args.setup,
                args.equity,
                args.risk,
                args.max_open,
                args.maker,
                args.no_session,
            )
        )

    settings = get_settings()
    if not settings.telegram_bot_token.strip():
        print(
            "HATA: TELEGRAM_BOT_TOKEN ayarlı değil. Lütfen .env.example dosyasını .env olarak kopyalayıp token ekleyin.\n"
            "Bot olmadan test etmek için: python3 -m src.main --scan-once",
            file=sys.stderr,
        )
        return 1

    bot = ScalpTelegramBot(settings)
    app = bot.build_application()
    print("Telegram Scalp Analiz Botu başlatılıyor...")
    app.run_polling(drop_pending_updates=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
