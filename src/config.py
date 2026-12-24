from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: str = ""
    telegram_allowed_user_ids: str = ""

    top_n_pairs: int = 60
    min_quote_volume_usdt: float = 20_000_000.0
    account_equity_usdt: float = 100.0
    risk_per_trade_pct: float = 1.5
    enable_auto_compounding: bool = True
    enable_rs72_ranking: bool = True
    max_leverage: int = 20

    taker_fee_pct: float = 0.0005
    slippage_pct: float = 0.0003

    min_sl_pct: float = 0.0065
    max_sl_pct: float = 0.035
    max_sl_pct_1h: float = 0.055
    min_net_rr_tp2: float = 1.25
    max_fee_to_sl_ratio: float = 0.30
    max_spread_pct: float = 0.0005
    min_adx_15m: float = 20.0
    min_signal_score: int = 72
    signal_expiry_hours: int = 12
    signal_expiry_hours_1h: int = 36
    signal_expiry_hours_tbe: int = 48
    tbe_be_trigger_r: float = 1.2
    tbe_tp_r: float = 5.0
    enable_profit_lock_trailing: bool = True
    chandelier_atr_mult_initial: float = 3.0
    chandelier_atr_mult_tight: float = 2.0
    chandelier_tight_trigger_r: float = 2.5
    tracker_interval_sec: int = 20
    daily_summary_enabled: bool = True

    db_path: str = "data/signals.db"
    ohlcv_cache_ttl_sec: int = 30

    auto_scan_enabled: bool = True
    auto_scan_cooldown_min: int = 30
    auto_scan_cooldown_1h_hours: int = 4
    auto_scan_max_alerts_per_cycle: int = 4
    max_open_positions: int = 4
    max_same_direction_positions: int = 2
    be_exempt_from_quota: bool = False
    margin_reserve_pct: float = 0.30
    max_open_risk_pct: float = 5.0
    daily_loss_limit_r: float = 2.5

    enable_setup_a_pullback: bool = False
    enable_setup_b_reversal: bool = False
    enable_setup_c_breakout: bool = False
    enable_setup_d_crowded_squeeze: bool = True
    enable_setup_e_long_liq_flush: bool = True
    enable_setup_f_oi_breakout: bool = False
    enable_setup_asia_bo: bool = True
    enable_setup_sqz_bo: bool = True
    enable_setup_rsi_hook: bool = False
    enable_rsi_heatmap_filter: bool = True
    rsi_heatmap_1h_min_pct: float = 60.0
    rsi_heatmap_15m_max_pct: float = 55.0
    enable_liq_trap_penalty: bool = False
    liq_trap_penalty_pts: int = 15
    enable_liq_stream: bool = True
    require_btc_1h_trend: bool = True
    require_btc_4h_on_breakouts: bool = True
    require_1h_ema200_on_breakouts: bool = True
    max_breakout_wick_ratio: float = 0.40
    block_vwap_reset_hours: bool = True
    enable_session_filter: bool = True
    session_start_utc: int = 7
    session_end_utc: int = 16

    binance_demo_api_key: str = ""
    binance_demo_api_secret: str = ""
    demo_execution_mode: str = "manual"
    demo_max_price_deviation_pct: float = 0.005
    demo_max_notional_usdt: float = 2000.0
    demo_filter_unsupported_pairs: bool = True

    trading_env: str = "demo"
    live_trading_enabled: bool = False
    binance_live_api_key: str = ""
    binance_live_api_secret: str = ""
    live_max_notional_usdt: float = 200.0
    live_db_path: str = "data/live_signals.db"

    @property
    def is_live_requested(self) -> bool:
        return self.trading_env.strip().lower() == "live"

    @property
    def is_live_enabled(self) -> bool:
        return self.is_live_requested and bool(self.live_trading_enabled)

    @property
    def effective_db_path(self) -> str:
        if self.is_live_requested and self.db_path == "data/signals.db":
            return self.live_db_path
        return self.db_path

    @property
    def allowed_user_ids(self) -> set[int]:
        if not self.telegram_allowed_user_ids.strip():
            return set()
        result: set[int] = set()
        for part in self.telegram_allowed_user_ids.split(","):
            part = part.strip()
            if part.isdigit():
                result.add(int(part))
        return result


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
