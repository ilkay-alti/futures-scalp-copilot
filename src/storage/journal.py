from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.risk.planner import TradePlan


class SignalJournal:
    """SQLite persistence, approve/reject tracking, portfolio PnL, and idempotent TP/SL tracker."""

    def __init__(self, db_path: str = "data/signals.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._enforce_permissions()

    def _enforce_permissions(self) -> None:
        """Restricts SQLite DB file to owner-only (0600) and private parent dir to 0700."""
        try:
            parent_res = self.db_path.parent.resolve()
            if parent_res not in (Path("/"), Path("/tmp"), Path("/var/tmp"), Path.home()):
                if self.db_path.parent.stat().st_uid == os.getuid():
                    os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        try:
            if self.db_path.exists():
                os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    setup_type TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    entry REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp1 REAL NOT NULL,
                    tp2 REAL NOT NULL,
                    tp3 REAL NOT NULL,
                    leverage INTEGER NOT NULL,
                    risk_usdt REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    realized_r REAL NOT NULL DEFAULT 0.0,
                    closed_at TEXT,
                    meta_json TEXT NOT NULL,
                    decision TEXT NOT NULL DEFAULT 'APPROVED',
                    realized_usdt REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(signals)").fetchall()}
            if "decision" not in cols:
                conn.execute("ALTER TABLE signals ADD COLUMN decision TEXT NOT NULL DEFAULT 'APPROVED'")
            if "realized_usdt" not in cols:
                conn.execute("ALTER TABLE signals ADD COLUMN realized_usdt REAL NOT NULL DEFAULT 0.0")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def get_setting(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM kv_settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO kv_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    @staticmethod
    def get_signal_meta(row: dict[str, Any] | None) -> dict[str, Any]:
        if not row:
            return {}
        try:
            data = json.loads(row.get("meta_json") or "{}")
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def update_signal_meta(self, signal_id: int, updates: dict[str, Any]) -> None:
        row = self.get_signal_by_id(signal_id)
        if not row:
            return
        meta = self.get_signal_meta(row)
        meta.update(updates)
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET meta_json = ? WHERE id = ?",
                (json.dumps(meta), signal_id),
            )

    def add_signal(
        self,
        plan: TradePlan,
        created_at: datetime | None = None,
        decision: str = "APPROVED",
    ) -> int:
        ts = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        norm_decision = decision.upper()
        is_rejected = norm_decision == "REJECTED"
        init_status = "REJECTED" if is_rejected else "OPEN"
        closed_at = ts if is_rejected else None

        meta = {
            "net_rr_tp1": plan.net_rr_tp1,
            "net_rr_tp2": plan.net_rr_tp2,
            "net_rr_tp3": plan.net_rr_tp3,
            "round_trip_cost_pct": plan.round_trip_cost_pct,
            "setup_name_tr": plan.setup_name_tr,
            "sl_after_tp1": plan.sl_after_tp1,
            "signal_tf": plan.signal_tf,
            "tp_weights": list(plan.tp_weights),
            "exit_mode": plan.exit_mode,
            "be_trigger_price": plan.be_trigger_price,
            "expiry_hours": plan.expiry_hours,
            "btc_regime": plan.btc_summary_tr,
            "atr_1h": plan.atr_1h,
            "rs72_vs_btc": plan.rs72_vs_btc,
        }
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signals (
                    created_at, symbol, direction, setup_type, score,
                    entry, sl, tp1, tp2, tp3, leverage, risk_usdt,
                    status, realized_r, closed_at, meta_json, decision, realized_usdt
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, ?, ?, 0.0)
                """,
                (
                    ts,
                    plan.symbol,
                    plan.direction,
                    plan.setup_type,
                    plan.score,
                    plan.entry_price,
                    plan.stop_loss,
                    plan.tp1,
                    plan.tp2,
                    plan.tp3,
                    plan.recommended_leverage,
                    plan.risk_usdt,
                    init_status,
                    closed_at,
                    json.dumps(meta),
                    norm_decision,
                ),
            )
            return int(cur.lastrowid)

    def get_signal_by_id(self, signal_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM signals WHERE id = ?", (signal_id,)).fetchone()
        return dict(row) if row else None

    def get_open_signals(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signals WHERE decision = 'APPROVED' AND closed_at IS NULL ORDER BY id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def has_recent_signal(self, symbol: str, minutes: int = 30) -> bool:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM signals WHERE symbol = ? AND created_at >= ? LIMIT 1",
                (symbol, cutoff),
            ).fetchone()
        return row is not None

    def evaluate_signal_with_bars(
        self,
        row: dict[str, Any],
        bars_df: pd.DataFrame,
        expiry_hours: int = 12,
        now_utc: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Deterministically replays an approved signal from OPEN across bars since created_at."""
        if row.get("decision", "APPROVED") != "APPROVED":
            return None

        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        created_at = datetime.fromisoformat(row["created_at"]).astimezone(timezone.utc)
        meta = json.loads(row["meta_json"] or "{}")
        rr1 = float(meta.get("net_rr_tp1", 1.0))
        rr2 = float(meta.get("net_rr_tp2", 1.8))
        rr3 = float(meta.get("net_rr_tp3", 2.8))
        cost_pct = float(meta.get("round_trip_cost_pct", 0.0013))
        raw_w = meta.get("tp_weights", [0.4, 0.4, 0.2])
        w1, w2, w3 = float(raw_w[0]), float(raw_w[1]), float(raw_w[2])

        entry = float(row["entry"])
        orig_sl = float(row["sl"])
        tp1 = float(row["tp1"])
        tp2 = float(row["tp2"])
        tp3 = float(row["tp3"])
        risk_usdt = float(row["risk_usdt"])
        direction = row["direction"]

        sl_dist = abs(entry - orig_sl)
        sl_pct = sl_dist / entry if entry > 0 else 0.01
        default_trail = (entry - 0.35 * sl_dist) if direction == "LONG" else (entry + 0.35 * sl_dist)
        sl_after_tp1 = float(meta.get("sl_after_tp1", default_trail))
        be_sl = entry * (1.0 + cost_pct) if direction == "LONG" else entry * (1.0 - cost_pct)
        exit_mode = str(meta.get("exit_mode", "PARTIAL"))
        be_trigger = float(meta.get("be_trigger_price", 0.0))

        closed_bars = bars_df.iloc[:-1] if len(bars_df) > 1 else bars_df
        if not closed_bars.empty and isinstance(closed_bars.index, pd.DatetimeIndex):
            relevant = closed_bars[closed_bars.index >= created_at]
        else:
            relevant = closed_bars

        sim_status = "OPEN"
        sim_r = 0.0
        active_sl = orig_sl
        sim_closed = False
        be_moved = False

        for ts_idx, bar in relevant.iterrows():
            high = float(bar["high"])
            low = float(bar["low"])
            close_px = float(bar["close"])
            sl_hit = (low <= active_sl) if direction == "LONG" else (high >= active_sl)
            if sl_hit:
                if sim_status == "OPEN":
                    sim_status = "SL"
                    sim_r = -1.0
                elif sim_status == "BE_TRAIL":
                    sim_status = "BE"
                    sim_r = 0.0
                elif sim_status == "TP1_TRAIL":
                    denom = sl_pct + cost_pct
                    trail_move = (sl_after_tp1 - entry) / entry if direction == "LONG" else (entry - sl_after_tp1) / entry
                    trail_r = (trail_move - cost_pct) / denom if denom > 0 else -0.35
                    sim_r = round(w1 * rr1 + (1.0 - w1) * trail_r, 4)
                elif sim_status == "TP2_BE":
                    sim_r = round(w1 * rr1 + w2 * rr2, 4)
                sim_closed = True
                break

            tp1_hit = (high >= tp1) if direction == "LONG" else (low <= tp1)
            tp2_hit = (high >= tp2) if direction == "LONG" else (low <= tp2)
            tp3_hit = (high >= tp3) if direction == "LONG" else (low <= tp3)

            if exit_mode in ("TBE", "FIXED"):
                if tp1_hit:
                    sim_status = "TP1"
                    sim_r = round(rr1, 4)
                    sim_closed = True
                    break
                if exit_mode == "TBE" and not be_moved and be_trigger > 0:
                    reached = (high >= be_trigger) if direction == "LONG" else (low <= be_trigger)
                    safe_close = (close_px > be_sl) if direction == "LONG" else (close_px < be_sl)
                    if reached and safe_close:
                        be_moved = True
                        active_sl = be_sl
                        sim_status = "BE_TRAIL"
                continue

            if sim_status == "OPEN" and w1 > 0 and tp1_hit:
                if w2 <= 0 and w3 <= 0:
                    sim_status = "TP1"
                    sim_r = round(w1 * rr1, 4)
                    sim_closed = True
                    break
                sim_status = "TP1_TRAIL"
                sim_r = round(w1 * rr1, 4)
                active_sl = sl_after_tp1
            if (sim_status == "TP1_TRAIL" or (sim_status == "OPEN" and w1 == 0)) and w2 > 0 and tp2_hit:
                sim_status = "TP2_BE"
                sim_r = round(w1 * rr1 + w2 * rr2, 4)
                if w3 <= 0:
                    sim_closed = True
                    break
                active_sl = be_sl
            if sim_status == "TP2_BE" and w3 > 0 and tp3_hit:
                sim_status = "TP3"
                sim_r = round(w1 * rr1 + w2 * rr2 + w3 * rr3, 4)
                sim_closed = True
                break

        if not sim_closed and now - created_at >= timedelta(hours=expiry_hours):
            if not relevant.empty and entry > 0:
                last_close = float(relevant["close"].iloc[-1])
                move_pct = (last_close - entry) / entry if direction == "LONG" else (entry - last_close) / entry
                denom = sl_pct + cost_pct
                leg_r = (move_pct - cost_pct) / denom if denom > 0 else 0.0
                if sim_status in ("OPEN", "BE_TRAIL"):
                    rem_w = 1.0
                    sim_status = "EXPIRED"
                elif sim_status == "TP1_TRAIL":
                    rem_w = 1.0 - w1
                else:
                    rem_w = w3
                sim_r = round(sim_r + rem_w * leg_r, 4)
            elif sim_status == "OPEN":
                sim_status = "EXPIRED"
                sim_r = 0.0
            sim_closed = True

        old_status = row["status"]
        old_closed = row["closed_at"] is not None
        if sim_status == old_status and sim_closed == old_closed:
            return None

        realized_usdt = round(sim_r * risk_usdt, 2)
        closed_at_val = now.isoformat() if sim_closed else None
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET status = ?, realized_r = ?, realized_usdt = ?, closed_at = ? WHERE id = ?",
                (sim_status, sim_r, realized_usdt, closed_at_val, row["id"]),
            )
        return {
            "id": row["id"],
            "symbol": row["symbol"],
            "direction": direction,
            "old_status": old_status,
            "new_status": sim_status,
            "realized_r": sim_r,
            "realized_usdt": realized_usdt,
            "closed": sim_closed,
        }

    def manual_close_signal(
        self,
        signal_id: int,
        close_price: float,
        now_utc: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Manually closes an open approved signal at close_price and computes remaining leg R/USDT."""
        row = self.get_signal_by_id(signal_id)
        if not row or row.get("decision") != "APPROVED" or row["closed_at"] is not None:
            return None

        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        meta = json.loads(row["meta_json"] or "{}")
        cost_pct = float(meta.get("round_trip_cost_pct", 0.0013))
        entry = float(row["entry"])
        orig_sl = float(row["sl"])
        sl_pct = abs(entry - orig_sl) / entry if entry > 0 else 0.01
        denom = sl_pct + cost_pct

        move_pct = (close_price - entry) / entry if row["direction"] == "LONG" else (entry - close_price) / entry
        leg_r = (move_pct - cost_pct) / denom if denom > 0 else 0.0

        raw_w = meta.get("tp_weights", [0.4, 0.4, 0.2])
        w1, _, w3 = float(raw_w[0]), float(raw_w[1]), float(raw_w[2])
        status = row["status"]
        prior_r = float(row["realized_r"])
        if status == "TP1_TRAIL":
            rem_weight = max(0.0, 1.0 - w1)
        elif status == "TP2_BE":
            rem_weight = max(0.0, w3)
        else:
            rem_weight = 1.0
            prior_r = 0.0

        total_r = round(prior_r + rem_weight * leg_r, 4)
        realized_usdt = round(total_r * float(row["risk_usdt"]), 2)
        closed_at_val = now.isoformat()

        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET status = 'MANUAL_CLOSE', realized_r = ?, realized_usdt = ?, closed_at = ? WHERE id = ?",
                (total_r, realized_usdt, closed_at_val, signal_id),
            )
        return {
            "id": signal_id,
            "symbol": row["symbol"],
            "direction": row["direction"],
            "old_status": status,
            "new_status": "MANUAL_CLOSE",
            "close_price": close_price,
            "realized_r": total_r,
            "realized_usdt": realized_usdt,
            "closed": True,
        }

    def close_signal_exact(
        self,
        signal_id: int,
        status: str,
        realized_usdt: float,
        close_price: float | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Closes an open approved signal using exact exchange-reported realized USDT."""
        row = self.get_signal_by_id(signal_id)
        if not row or row.get("decision") != "APPROVED" or row["closed_at"] is not None:
            return None
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        risk_u = max(1e-9, float(row.get("risk_usdt") or 1.0))
        realized_r = round(float(realized_usdt) / risk_u, 4)
        realized_u_round = round(float(realized_usdt), 4)
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET status = ?, realized_r = ?, realized_usdt = ?, closed_at = ? WHERE id = ?",
                (status, realized_r, realized_u_round, now.isoformat(), signal_id),
            )
        if close_price is not None and close_price > 0:
            self.update_signal_meta(signal_id, {"demo_close_price": float(close_price)})
        return {
            "id": signal_id,
            "symbol": row["symbol"],
            "direction": row["direction"],
            "old_status": row["status"],
            "new_status": status,
            "close_price": close_price,
            "realized_r": realized_r,
            "realized_usdt": round(realized_u_round, 2),
            "closed": True,
        }

    def mark_signal_status(
        self,
        signal_id: int,
        status: str,
        realized_r: float | None = None,
    ) -> bool:
        """Updates an open signal's intermediate status (e.g. BE_TRAIL, TP1_TRAIL) without closing it."""
        row = self.get_signal_by_id(signal_id)
        if not row or row["closed_at"] is not None:
            return False
        new_r = float(row["realized_r"]) if realized_r is None else round(float(realized_r), 4)
        new_u = round(new_r * float(row["risk_usdt"]), 2)
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET status = ?, realized_r = ?, realized_usdt = ? WHERE id = ?",
                (status, new_r, new_u, signal_id),
            )
        return True

    async def evaluate_open_signals(
        self,
        client: Any,
        expiry_hours: int = 12,
        expiry_hours_1h: int = 36,
        include_demo: bool = False,
    ) -> list[dict[str, Any]]:
        """Replays open paper signals against mainnet 5m bars. Skips demo-backed rows by default."""
        open_rows = self.get_open_signals()
        if not open_rows:
            return []
        setups_1h = {
            "CROWDED_SQUEEZE",
            "LONG_LIQ_FLUSH",
            "OI_EXPANSION_BREAKOUT",
            "ASIA_RANGE_BO",
            "BB_SQUEEZE_BO",
            "RSI_HOOK_PULLBACK",
        }
        row_expiries: list[tuple[dict[str, Any], int]] = []
        max_exp = max(1, expiry_hours)
        for row in open_rows:
            try:
                meta = json.loads(row.get("meta_json") or "{}")
            except Exception:
                meta = {}
            if meta.get("demo") and not include_demo:
                continue
            tf = str(meta.get("signal_tf") or ("1h" if row.get("setup_type") in setups_1h else "5m"))
            default_exp = expiry_hours_1h if tf == "1h" else expiry_hours
            exp = int(meta.get("expiry_hours") or default_exp)
            row_expiries.append((row, exp))
            if exp > max_exp:
                max_exp = exp
        if not row_expiries:
            return []

        bar_limit = min(1000, max(200, int(max_exp * 12) + 24))
        events: list[dict[str, Any]] = []
        symbols = {r["symbol"] for r, _ in row_expiries}
        bars_by_sym: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                bars_by_sym[sym] = await client.fetch_ohlcv_df(sym, "5m", limit=bar_limit, use_cache=False)
            except Exception:
                continue

        for row, exp in row_expiries:
            df = bars_by_sym.get(row["symbol"])
            if df is None or df.empty:
                continue
            ev = self.evaluate_signal_with_bars(row, df, expiry_hours=exp)
            if ev is not None:
                events.append(ev)
        return events

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM signals WHERE decision = 'APPROVED'").fetchall()
        records = [dict(r) for r in rows]
        total = len(records)
        open_count = sum(1 for r in records if r["closed_at"] is None)
        closed = [r for r in records if r["closed_at"] is not None]
        wins = [r for r in closed if float(r["realized_r"]) > 0]
        losses = [r for r in closed if float(r["realized_r"]) < 0]
        win_rate = (len(wins) / len(closed) * 100.0) if closed else 0.0
        total_r = sum(float(r["realized_r"]) for r in closed)
        avg_r = (total_r / len(closed)) if closed else 0.0

        by_setup: dict[str, dict[str, Any]] = {}
        for r in closed:
            st = r["setup_type"]
            bucket = by_setup.setdefault(st, {"total": 0, "wins": 0, "total_r": 0.0})
            bucket["total"] += 1
            if float(r["realized_r"]) > 0:
                bucket["wins"] += 1
            bucket["total_r"] += float(r["realized_r"])

        return {
            "total": total,
            "open_count": open_count,
            "closed_count": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": win_rate,
            "total_r": total_r,
            "avg_r": avg_r,
            "by_setup": by_setup,
        }

    def get_portfolio_summary(
        self,
        initial_equity: float,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Computes full USDT equity, drawdown, daily PnL, and setup breakdown for approved trades."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        today_date = now.date()

        with self._connect() as conn:
            approved_rows = conn.execute(
                "SELECT * FROM signals WHERE decision = 'APPROVED' ORDER BY id ASC"
            ).fetchall()
            rejected_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM signals WHERE decision = 'REJECTED'"
            ).fetchone()

        approved = [dict(r) for r in approved_rows]
        rejected_count = int(rejected_row["cnt"]) if rejected_row else 0

        open_rows = [r for r in approved if r["closed_at"] is None]
        closed_rows = [r for r in approved if r["closed_at"] is not None]

        # Realized PnL from closed trades + locked partial profits on open trades
        realized_pnl_usdt = sum(
            float(r["realized_usdt"]) if float(r["realized_usdt"]) != 0.0 or float(r["realized_r"]) == 0.0
            else float(r["realized_r"]) * float(r["risk_usdt"])
            for r in approved
        )
        current_equity = initial_equity + realized_pnl_usdt
        return_pct = (realized_pnl_usdt / initial_equity * 100.0) if initial_equity > 0 else 0.0

        wins = [r for r in closed_rows if float(r["realized_r"]) > 0]
        losses = [r for r in closed_rows if float(r["realized_r"]) < 0]
        win_rate = (len(wins) / len(closed_rows) * 100.0) if closed_rows else 0.0
        total_r = sum(float(r["realized_r"]) for r in closed_rows)
        avg_r = (total_r / len(closed_rows)) if closed_rows else 0.0

        gross_pos = sum(float(r["realized_r"]) for r in closed_rows if float(r["realized_r"]) > 0)
        gross_neg = abs(sum(float(r["realized_r"]) for r in closed_rows if float(r["realized_r"]) < 0))
        if gross_neg > 0:
            profit_factor = gross_pos / gross_neg
        elif gross_pos > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        eq_r = 0.0
        peak_r = 0.0
        max_dd_r = 0.0
        eq_usdt = initial_equity
        peak_usdt = initial_equity
        max_dd_usdt = 0.0
        for r in sorted(closed_rows, key=lambda x: (str(x.get("closed_at") or ""), int(x["id"]))):
            r_val = float(r["realized_r"])
            u_val = float(r["realized_usdt"]) if float(r["realized_usdt"]) != 0.0 or r_val == 0.0 else r_val * float(r["risk_usdt"])
            eq_r += r_val
            peak_r = max(peak_r, eq_r)
            max_dd_r = max(max_dd_r, peak_r - eq_r)
            eq_usdt += u_val
            peak_usdt = max(peak_usdt, eq_usdt)
            max_dd_usdt = max(max_dd_usdt, peak_usdt - eq_usdt)

        today_r = 0.0
        today_pnl_usdt = 0.0
        for r in sorted(closed_rows, key=lambda x: (str(x.get("closed_at") or ""), int(x["id"]))):
            try:
                c_dt = datetime.fromisoformat(r["closed_at"]).astimezone(timezone.utc)
                if c_dt.date() == today_date:
                    r_val = float(r["realized_r"])
                    u_val = float(r["realized_usdt"]) if float(r["realized_usdt"]) != 0.0 or r_val == 0.0 else r_val * float(r["risk_usdt"])
                    today_r += r_val
                    today_pnl_usdt += u_val
            except Exception:
                continue

        open_risk_usdt = 0.0
        for r in open_rows:
            if r["status"] == "OPEN":
                open_risk_usdt += float(r["risk_usdt"])
            elif r["status"] == "TP1_TRAIL":
                open_risk_usdt += float(r["risk_usdt"]) * 0.6 * 0.35

        by_setup: dict[str, dict[str, Any]] = {}
        for r in sorted(closed_rows, key=lambda x: (str(x.get("closed_at") or ""), int(x["id"]))):
            st = r["setup_type"]
            b = by_setup.setdefault(st, {"total": 0, "wins": 0, "total_r": 0.0, "pnl_usdt": 0.0})
            r_val = float(r["realized_r"])
            u_val = float(r["realized_usdt"]) if float(r["realized_usdt"]) != 0.0 or r_val == 0.0 else r_val * float(r["risk_usdt"])
            b["total"] += 1
            if r_val > 0:
                b["wins"] += 1
            b["total_r"] += r_val
            b["pnl_usdt"] += u_val

        recent_trades = sorted(closed_rows, key=lambda x: x["id"], reverse=True)[:5]

        return {
            "initial_equity": initial_equity,
            "current_equity": current_equity,
            "realized_pnl_usdt": realized_pnl_usdt,
            "return_pct": return_pct,
            "total_r": total_r,
            "avg_r": avg_r,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown_r": max_dd_r,
            "max_drawdown_usdt": max_dd_usdt,
            "open_count": len(open_rows),
            "open_risk_usdt": round(open_risk_usdt, 2),
            "closed_count": len(closed_rows),
            "wins": len(wins),
            "losses": len(losses),
            "rejected_count": rejected_count,
            "today_r": today_r,
            "today_pnl_usdt": today_pnl_usdt,
            "recent_trades": recent_trades,
            "by_setup": by_setup,
        }

    def get_daily_summary(self, date_utc: str, initial_equity: float) -> dict[str, Any]:
        """Summarizes closed APPROVED signals for a given UTC date (YYYY-MM-DD)."""
        with self._connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM signals
                    WHERE decision = 'APPROVED' AND closed_at IS NOT NULL AND closed_at LIKE ?
                    ORDER BY closed_at ASC, id ASC
                    """,
                    (f"{date_utc}%",),
                ).fetchall()
            ]
        tp = trail_win = sl = expired = wins = losses = 0
        net_r = net_usdt = 0.0
        for r in rows:
            st = str(r.get("status") or "")
            rv = float(r.get("realized_r") or 0.0)
            uv = float(r.get("realized_usdt") or 0.0)
            if uv == 0.0 and rv != 0.0:
                uv = rv * float(r.get("risk_usdt") or 0.0)
            net_r += rv
            net_usdt += uv
            if uv > 0:
                wins += 1
            elif uv < 0:
                losses += 1
            if st == "TP":
                tp += 1
            elif st == "TRAIL_WIN":
                trail_win += 1
            elif st == "SL":
                sl += 1
            elif st == "EXPIRED":
                expired += 1
        pf = self.get_portfolio_summary(initial_equity)
        return {
            "date_utc": date_utc,
            "total": len(rows),
            "wins": wins,
            "losses": losses,
            "tp": tp,
            "trail_win": trail_win,
            "sl": sl,
            "expired": expired,
            "net_r": round(net_r, 4),
            "net_usdt": round(net_usdt, 2),
            "current_equity": pf["current_equity"],
        }
