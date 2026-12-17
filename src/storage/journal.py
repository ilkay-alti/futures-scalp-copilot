from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.risk.planner import TradePlan


class SignalJournal:
    """SQLite persistence and idempotent live TP/SL outcome tracker for tracked signals."""

    def __init__(self, db_path: str = "data/signals.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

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
                    meta_json TEXT NOT NULL
                )
                """
            )

    def add_signal(self, plan: TradePlan, created_at: datetime | None = None) -> int:
        ts = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        meta = {
            "net_rr_tp1": plan.net_rr_tp1,
            "net_rr_tp2": plan.net_rr_tp2,
            "net_rr_tp3": plan.net_rr_tp3,
            "round_trip_cost_pct": plan.round_trip_cost_pct,
            "setup_name_tr": plan.setup_name_tr,
            "sl_after_tp1": plan.sl_after_tp1,
            "signal_tf": plan.signal_tf,
        }
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signals (
                    created_at, symbol, direction, setup_type, score,
                    entry, sl, tp1, tp2, tp3, leverage, risk_usdt,
                    status, realized_r, closed_at, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0.0, NULL, ?)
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
                    json.dumps(meta),
                ),
            )
            return int(cur.lastrowid)

    def get_open_signals(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signals WHERE closed_at IS NULL ORDER BY id DESC"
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
        """Deterministically replays signal from OPEN across bars since created_at (100% idempotent)."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        created_at = datetime.fromisoformat(row["created_at"]).astimezone(timezone.utc)
        meta = json.loads(row["meta_json"] or "{}")
        rr1 = float(meta.get("net_rr_tp1", 1.0))
        rr2 = float(meta.get("net_rr_tp2", 1.8))
        rr3 = float(meta.get("net_rr_tp3", 2.8))
        cost_pct = float(meta.get("round_trip_cost_pct", 0.0013))

        entry = float(row["entry"])
        orig_sl = float(row["sl"])
        tp1 = float(row["tp1"])
        tp2 = float(row["tp2"])
        tp3 = float(row["tp3"])
        direction = row["direction"]

        sl_dist = abs(entry - orig_sl)
        default_trail = (entry - 0.35 * sl_dist) if direction == "LONG" else (entry + 0.35 * sl_dist)
        sl_after_tp1 = float(meta.get("sl_after_tp1", default_trail))
        be_sl = entry * (1.0 + cost_pct) if direction == "LONG" else entry * (1.0 - cost_pct)

        closed_bars = bars_df.iloc[:-1] if len(bars_df) > 1 else bars_df
        if not closed_bars.empty and isinstance(closed_bars.index, pd.DatetimeIndex):
            relevant = closed_bars[closed_bars.index >= created_at]
        else:
            relevant = closed_bars

        sim_status = "OPEN"
        sim_r = 0.0
        active_sl = orig_sl
        sim_closed = False

        for _, bar in relevant.iterrows():
            high = float(bar["high"])
            low = float(bar["low"])
            sl_hit = (low <= active_sl) if direction == "LONG" else (high >= active_sl)
            if sl_hit:
                if sim_status == "OPEN":
                    sim_status = "SL"
                    sim_r = -1.0
                elif sim_status == "TP1_TRAIL":
                    sim_r = round(0.4 * rr1 + 0.6 * (-0.35), 4)
                elif sim_status == "TP2_BE":
                    sim_r = round(0.4 * rr1 + 0.4 * rr2, 4)
                sim_closed = True
                break

            tp1_hit = (high >= tp1) if direction == "LONG" else (low <= tp1)
            tp2_hit = (high >= tp2) if direction == "LONG" else (low <= tp2)
            tp3_hit = (high >= tp3) if direction == "LONG" else (low <= tp3)

            if sim_status == "OPEN" and tp1_hit:
                sim_status = "TP1_TRAIL"
                sim_r = round(0.4 * rr1, 4)
                active_sl = sl_after_tp1
            if sim_status == "TP1_TRAIL" and tp2_hit:
                sim_status = "TP2_BE"
                sim_r = round(0.4 * rr1 + 0.4 * rr2, 4)
                active_sl = be_sl
            if sim_status == "TP2_BE" and tp3_hit:
                sim_status = "TP3"
                sim_r = round(0.4 * rr1 + 0.4 * rr2 + 0.2 * rr3, 4)
                sim_closed = True
                break

        if not sim_closed and now - created_at >= timedelta(hours=expiry_hours):
            if sim_status == "OPEN":
                sim_status = "EXPIRED"
                sim_r = 0.0
            sim_closed = True

        old_status = row["status"]
        old_closed = row["closed_at"] is not None
        if sim_status == old_status and sim_closed == old_closed:
            return None

        closed_at_val = now.isoformat() if sim_closed else None
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET status = ?, realized_r = ?, closed_at = ? WHERE id = ?",
                (sim_status, sim_r, closed_at_val, row["id"]),
            )
        return {
            "id": row["id"],
            "symbol": row["symbol"],
            "direction": direction,
            "old_status": old_status,
            "new_status": sim_status,
            "realized_r": sim_r,
            "closed": sim_closed,
        }

    async def evaluate_open_signals(self, client: Any, expiry_hours: int = 12) -> list[dict[str, Any]]:
        open_rows = self.get_open_signals()
        if not open_rows:
            return []
        events: list[dict[str, Any]] = []
        symbols = {r["symbol"] for r in open_rows}
        bars_by_sym: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                bars_by_sym[sym] = await client.fetch_ohlcv_df(sym, "5m", limit=200, use_cache=False)
            except Exception:
                continue

        for row in open_rows:
            df = bars_by_sym.get(row["symbol"])
            if df is None or df.empty:
                continue
            ev = self.evaluate_signal_with_bars(row, df, expiry_hours=expiry_hours)
            if ev is not None:
                events.append(ev)
        return events

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM signals").fetchall()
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
