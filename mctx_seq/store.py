"""SQLite persistence for range measurements.

Every execution of `seq START END | rg 0 | wc -l` is recorded, grouped into
"runs". Follow-up sessions read the per-range averages back and use them as
reward estimates when re-planning with mctx, so knowledge accumulates across
invocations of the CLI.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Dict, List, Optional, Tuple

from mctx_seq.measure import RangeStats

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mode        TEXT    NOT NULL,
    total       INTEGER NOT NULL,
    interval    INTEGER NOT NULL,
    time_cost   REAL    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS measurements (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER REFERENCES runs(id),
    step        INTEGER,
    range_start INTEGER NOT NULL,
    range_end   INTEGER NOT NULL,
    zero_lines  INTEGER NOT NULL,
    seconds     REAL    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_measurements_range
    ON measurements(range_start, range_end);
"""


class Store:
    """Thin wrapper around a SQLite database of range measurements."""

    def __init__(self, path: str = "db/results.sqlite") -> None:
        self.path = path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # -- context manager -------------------------------------------------

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    # -- writing ---------------------------------------------------------

    def start_run(
        self, mode: str, total: int, interval: int, time_cost: float
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (mode, total, interval, time_cost) "
            "VALUES (?, ?, ?, ?)",
            (mode, total, interval, time_cost),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return cur.lastrowid

    def record(
        self, run_id: int, step: Optional[int], stats: RangeStats
    ) -> None:
        self.conn.execute(
            "INSERT INTO measurements "
            "(run_id, step, range_start, range_end, zero_lines, seconds) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, step, stats.start, stats.end, stats.zero_lines, stats.seconds),
        )
        self.conn.commit()

    # -- reading ---------------------------------------------------------

    def averages(self) -> Dict[Tuple[int, int], RangeStats]:
        """Per-range averaged stats over all recorded measurements."""
        rows = self.conn.execute(
            "SELECT range_start, range_end, "
            "       AVG(zero_lines), AVG(seconds), COUNT(*) "
            "FROM measurements GROUP BY range_start, range_end"
        ).fetchall()
        out: Dict[Tuple[int, int], RangeStats] = {}
        for start, end, zeros, seconds, _count in rows:
            out[(start, end)] = RangeStats(
                start=start,
                end=end,
                zero_lines=int(round(zeros)),
                seconds=float(seconds),
            )
        return out

    def measurement_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM measurements").fetchone()
        return int(row[0])

    def report_rows(self) -> List[Tuple[int, int, int, float, float]]:
        """(start, end, samples, avg_zeros, avg_seconds) per range."""
        return self.conn.execute(
            "SELECT range_start, range_end, COUNT(*), "
            "       AVG(zero_lines), AVG(seconds) "
            "FROM measurements "
            "GROUP BY range_start, range_end "
            "ORDER BY range_start"
        ).fetchall()

    def recent_runs(
        self, limit: int = 10
    ) -> List[Tuple[int, str, int, int, float, str, int]]:
        """(id, mode, total, interval, time_cost, created_at, n_measurements)."""
        return self.conn.execute(
            "SELECT r.id, r.mode, r.total, r.interval, r.time_cost, "
            "       r.created_at, COUNT(m.id) "
            "FROM runs r LEFT JOIN measurements m ON m.run_id = r.id "
            "GROUP BY r.id ORDER BY r.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
