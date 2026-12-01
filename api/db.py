"""SQLite feedback store (stdlib sqlite3, no ORM).

This is the only place review text is persisted, and only for text the user
sent deliberately through POST /feedback (docs/api.md, privacy rule).

Timestamps are stored as fixed-width UTC strings (`2026-11-29T04:41:05.000000Z`)
so that string comparison in SQL matches chronological order.
"""

import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_TS_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT    NOT NULL,
    text                  TEXT    NOT NULL,
    text_sha256           TEXT    NOT NULL,
    predicted_probability REAL    NOT NULL CHECK (predicted_probability BETWEEN 0 AND 1),
    user_label            INTEGER NOT NULL CHECK (user_label IN (0, 1)),
    model_version         TEXT    NOT NULL,
    source                TEXT
);
CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback (created_at);
CREATE INDEX IF NOT EXISTS idx_feedback_text_sha256 ON feedback (text_sha256);
"""

_COLUMNS = (
    "id",
    "created_at",
    "text",
    "text_sha256",
    "predicted_probability",
    "user_label",
    "model_version",
    "source",
)


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(db_path, timeout=5.0)


def format_timestamp(moment: datetime) -> str:
    """UTC, fixed width. Naive datetimes are rejected because their zone is unknown."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return moment.astimezone(UTC).strftime(_TS_FORMAT)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def init_db(db_path: Path) -> None:
    """Create the parent directory, table and indexes if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(db_path)) as conn, conn:
        conn.executescript(_SCHEMA)


def insert_feedback(
    db_path: Path,
    *,
    text: str,
    predicted_probability: float,
    user_label: bool,
    model_version: str,
    source: str | None,
    created_at: datetime | None = None,
) -> int:
    """Store one feedback row and return its id."""
    moment = created_at if created_at is not None else datetime.now(UTC)
    with closing(_connect(db_path)) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO feedback (created_at, text, text_sha256, predicted_probability,"
            " user_label, model_version, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                format_timestamp(moment),
                text,
                sha256_hex(text),
                float(predicted_probability),
                int(user_label),
                model_version,
                source,
            ),
        )
        row_id = cursor.lastrowid
    if row_id is None:  # pragma: no cover - sqlite always sets it after an INSERT
        raise RuntimeError("sqlite did not return a row id")
    return row_id


def count_feedback(db_path: Path, since: datetime | None = None) -> int:
    """Number of feedback rows, optionally only those created at or after `since`."""
    with closing(_connect(db_path)) as conn:
        if since is None:
            row = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE created_at >= ?",
                (format_timestamp(since),),
            ).fetchone()
    return int(row[0])


def export_feedback(db_path: Path) -> list[dict[str, Any]]:
    """All feedback rows in id order, for the retraining job. `user_label` is a bool."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT id, created_at, text, text_sha256, predicted_probability, user_label,"
            " model_version, source FROM feedback ORDER BY id"
        ).fetchall()
    records: list[dict[str, Any]] = []
    for row in rows:
        record = dict(zip(_COLUMNS, row, strict=True))
        record["user_label"] = bool(record["user_label"])
        records.append(record)
    return records
