"""Job records in SQLite. One process owns the database; a lock serialises access."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
ACTIVE = (QUEUED, RUNNING)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    model TEXT NOT NULL,
    scale REAL,
    format TEXT NOT NULL,
    quality INTEGER NOT NULL,
    filename TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    out_width INTEGER NOT NULL,
    out_height INTEGER NOT NULL,
    tiles_done INTEGER NOT NULL DEFAULT 0,
    tiles_total INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs (status, created_at);
"""

# Columns added after the first release, created on databases that lack them.
_ADDED_COLUMNS = {"attempts": "INTEGER NOT NULL DEFAULT 0"}

# A job whose process died this many times while running it is failed instead of retried,
# so an image that runs the server out of memory cannot restart it forever.
MAX_ATTEMPTS = 3


@dataclass
class Job:
    id: str
    status: str
    model: str
    scale: float | None
    """Final scale; None means the model's own."""
    format: str
    """Output format: PNG, JPEG or WEBP."""
    quality: int
    filename: str
    """Original upload name, used to name the result."""
    width: int
    height: int
    out_width: int
    out_height: int
    tiles_done: int = 0
    tiles_total: int = 0
    error: str | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    attempts: int = 0
    """Times a worker started this job without stopping it cleanly."""


_COLUMNS = [f.name for f in fields(Job)]


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            present = {row[1] for row in self._db.execute("PRAGMA table_info(jobs)")}
            for column, definition in _ADDED_COLUMNS.items():
                if column not in present:
                    self._db.execute(f"ALTER TABLE jobs ADD COLUMN {column} {definition}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _one(self, sql: str, params: tuple = ()) -> Job | None:
        row = self._db.execute(sql, params).fetchone()
        return Job(**dict(row)) if row else None

    def add(self, job: Job) -> None:
        values = asdict(job)
        placeholders = ", ".join("?" for _ in _COLUMNS)
        with self._lock:
            self._db.execute(
                f"INSERT INTO jobs ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
                tuple(values[c] for c in _COLUMNS),
            )

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    def count_active(self) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN (?, ?)", ACTIVE
            ).fetchone()
            return row[0]

    def queue_position(self, job: Job) -> int:
        """How many queued jobs are ahead of ``job`` (0 = next)."""
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = ? AND created_at < ?",
                (QUEUED, job.created_at),
            ).fetchone()
            return row[0]

    def claim_next(self) -> Job | None:
        """Move the oldest queued job to running, count the attempt, and return it."""
        with self._lock:
            return self._one(
                "UPDATE jobs SET status = ?, started_at = ?, attempts = attempts + 1 WHERE id = ("
                "  SELECT id FROM jobs WHERE status = ? ORDER BY created_at LIMIT 1"
                ") RETURNING *",
                (RUNNING, time.time(), QUEUED),
            )

    def unclaim(self, job_id: str) -> bool:
        """Put a running job back in the queue after a clean stop; the attempt is not
        counted."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE jobs SET status = ?, started_at = NULL, tiles_done = 0, "
                "attempts = MAX(attempts - 1, 0) WHERE id = ? AND status = ?",
                (QUEUED, job_id, RUNNING),
            )
            return cursor.rowcount == 1

    def set_sizes(self, job_id: str, width: int, height: int, out_width: int, out_height: int):
        with self._lock:
            self._db.execute(
                "UPDATE jobs SET width = ?, height = ?, out_width = ?, out_height = ? WHERE id = ?",
                (width, height, out_width, out_height, job_id),
            )

    def set_progress(self, job_id: str, done: int, total: int) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE jobs SET tiles_done = ?, tiles_total = ? WHERE id = ?",
                (done, total, job_id),
            )

    def finish(self, job_id: str, status: str, error: str | None = None) -> bool:
        """Mark an active job done, failed or cancelled. False if it was not active."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE jobs SET status = ?, error = ?, finished_at = ? "
                "WHERE id = ? AND status IN (?, ?)",
                (status, error, time.time(), job_id, *ACTIVE),
            )
            return cursor.rowcount == 1

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,)).rowcount == 1

    def requeue_running(self, max_attempts: int = MAX_ATTEMPTS) -> tuple[int, int]:
        """After a restart, put jobs that were running back in the queue.

        Those still marked running were interrupted by the process dying. A job that has
        died with the process ``max_attempts`` times is failed instead. Returns
        (requeued, failed).
        """
        with self._lock:
            failed = self._db.execute(
                "UPDATE jobs SET status = ?, error = ?, finished_at = ? "
                "WHERE status = ? AND attempts >= ?",
                (
                    FAILED,
                    f"the server stopped {max_attempts} times while processing this image "
                    "(it may have run out of memory); try a smaller image or model",
                    time.time(),
                    RUNNING,
                    max_attempts,
                ),
            ).rowcount
            requeued = self._db.execute(
                "UPDATE jobs SET status = ?, started_at = NULL, tiles_done = 0 WHERE status = ?",
                (QUEUED, RUNNING),
            ).rowcount
            return requeued, failed

    def finished_before(self, timestamp: float) -> list[Job]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE status NOT IN (?, ?) AND finished_at < ?",
                (*ACTIVE, timestamp),
            ).fetchall()
            return [Job(**dict(row)) for row in rows]

    def ids(self) -> set[str]:
        with self._lock:
            return {row[0] for row in self._db.execute("SELECT id FROM jobs")}
