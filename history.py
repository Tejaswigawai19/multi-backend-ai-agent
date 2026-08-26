"""SQLite-backed run history store.

Stores every agent run (instruction, plan, step log, final report) so that:
  * The ``--history`` CLI flag can list and filter past runs.
  * Multi-turn sessions can reference prior context.
  * There is a single source of truth for run data (no redundant JSONL file).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class HistoryDB:
    """Thin wrapper around a SQLite database for agent run history.

    The database is created automatically if it does not exist.

    Schema
    ------
    ``runs`` table:

    ==================  ==========  ==========================================
    Column              Type        Description
    ==================  ==========  ==========================================
    id                  INTEGER PK  Auto-increment row ID
    run_id              TEXT        Short UUID for the run (8 hex chars)
    timestamp           TEXT        ISO-8601 UTC timestamp
    instruction         TEXT        The user's original natural-language input
    plan                TEXT        The LLM's textual plan before execution
    steps               TEXT        JSON array of step records
    final_report        TEXT        LLM's summary after all tools finished
    duration_ms         INTEGER     Total wall-clock time in milliseconds
    status              TEXT        "success" | "partial" | "failed"
    ==================  ==========  ==========================================
    """

    def __init__(self, db_path: str = "agent_history.db") -> None:
        self._db_path = str(Path(db_path).resolve())
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate()
        logger.debug("HistoryDB opened at %s", self._db_path)

    # ── Schema migration ──────────────────────────────────────────────────────

    def _migrate(self) -> None:
        """Create tables if they don't already exist."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id      TEXT    NOT NULL,
                timestamp   TEXT    NOT NULL,
                instruction TEXT    NOT NULL,
                plan        TEXT,
                steps       TEXT,
                final_report TEXT,
                duration_ms INTEGER,
                status      TEXT
            )
            """
        )
        self._conn.commit()

    # ── Write ─────────────────────────────────────────────────────────────────

    def save_run(self, report: dict[str, Any]) -> None:
        """Persist a completed run report to the database.

        Args:
            report: The dict returned by :meth:`AgentLoop.run`.
        """
        now = datetime.now(tz=timezone.utc).isoformat()
        try:
            self._conn.execute(
                """
                INSERT INTO runs
                    (run_id, timestamp, instruction, plan, steps, final_report, duration_ms, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.get("run_id", ""),
                    now,
                    report.get("instruction", ""),
                    report.get("plan", ""),
                    json.dumps(report.get("steps", [])),
                    report.get("final_report", ""),
                    report.get("duration_ms", 0),
                    report.get("status", "unknown"),
                ),
            )
            self._conn.commit()
            logger.debug("Saved run %s to history", report.get("run_id"))
        except sqlite3.Error as exc:
            logger.error("Failed to save run to history DB: %s", exc)

    # ── Read ──────────────────────────────────────────────────────────────────

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the *limit* most recent runs, newest first.

        Args:
            limit: Maximum number of runs to return.

        Returns:
            List of dicts with run summary fields.
        """
        cursor = self._conn.execute(
            """
            SELECT run_id, timestamp, instruction, status, duration_ms
            FROM runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a complete run record by its *run_id*.

        Args:
            run_id: The short UUID identifying the run.

        Returns:
            Full run dict, or ``None`` if not found.
        """
        cursor = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ? ORDER BY id DESC LIMIT 1",
            (run_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        result = dict(row)
        if result.get("steps"):
            result["steps"] = json.loads(result["steps"])
        return result

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> "HistoryDB":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
