"""SQLite storage for episodes, jobs and stock cards.

Transcript and analysis JSON stay on disk under ``output/``; the database keeps only their paths
(relative to the output dir) plus index data. Stock cards are the exception: their JSON lives in
the database because the page updates them one by one while the job runs.
"""

import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from models.stock_card_data import CardStatus, StockCard
from models.video_data import ChannelMode, VideoInfo

# Matches the five progress steps on the page (design doc section 7).
STEPS = ("download", "transcribe", "analyze", "stocks", "slides")
StepState = Literal["pending", "running", "done", "failed", "skipped"]
JobStatus = Literal["pending", "running", "done", "failed"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    video_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    upload_date TEXT,
    duration_seconds INTEGER,
    url TEXT NOT NULL,
    channel_mode TEXT NOT NULL,
    headline TEXT,
    transcript_path TEXT,
    analysis_path TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL REFERENCES episodes(video_id),
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_steps (
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    step TEXT NOT NULL,
    state TEXT NOT NULL,
    error TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, step)
);
CREATE TABLE IF NOT EXISTS cards (
    video_id TEXT NOT NULL REFERENCES episodes(video_id),
    position INTEGER NOT NULL,
    name TEXT NOT NULL,
    ticker TEXT,
    status TEXT NOT NULL,
    card_json TEXT NOT NULL,
    PRIMARY KEY (video_id, position)
);
"""


class StorageError(Exception):
    """Raised when a write refers to something that does not exist or breaks a rule."""


class EpisodeRecord(BaseModel):
    info: VideoInfo
    channel_mode: ChannelMode
    headline: str | None = None
    transcript_path: str | None = None
    analysis_path: str | None = None
    created_at: datetime


class StepRecord(BaseModel):
    state: StepState
    error: str | None = None


class JobRecord(BaseModel):
    id: int
    video_id: str
    status: JobStatus
    steps: dict[str, StepRecord]
    created_at: datetime
    updated_at: datetime


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _path_text(path: Path | str | None) -> str | None:
    return None if path is None else Path(path).as_posix()


class Storage:
    def __init__(self, db_path: Path | str, clock: Callable[[], datetime] = _utc_now):
        self._clock = clock
        # One shared connection guarded by a lock, rather than one connection per call: it also
        # works for ":memory:" (each new connection would be an empty database), and the lock
        # makes it safe to use from FastAPI's request threads and the background job thread.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._tx() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Lock, run in a transaction (commit on success, roll back on error)."""
        with self._lock:
            try:
                with self._conn:
                    yield self._conn
            except sqlite3.IntegrityError as exc:
                raise StorageError(f"Database rule violated: {exc}") from exc

    def _now(self) -> str:
        return self._clock().isoformat()

    # ------------------------------------------------------------------ episodes

    def save_episode(self, info: VideoInfo, channel_mode: ChannelMode | None = None) -> None:
        """Insert the episode, or refresh its video details. Outputs and headline are kept."""
        mode = channel_mode or info.channel_mode
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO episodes (video_id, title, channel, upload_date, duration_seconds,
                                      url, channel_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    title = excluded.title, channel = excluded.channel,
                    upload_date = excluded.upload_date,
                    duration_seconds = excluded.duration_seconds,
                    url = excluded.url, channel_mode = excluded.channel_mode
                """,
                (
                    info.video_id,
                    info.title,
                    info.channel,
                    info.upload_date.isoformat() if info.upload_date else None,
                    info.duration_seconds,
                    info.url,
                    mode.value,
                    self._now(),
                ),
            )

    def update_episode_outputs(
        self,
        video_id: str,
        headline: str | None = None,
        transcript_path: Path | str | None = None,
        analysis_path: Path | str | None = None,
    ) -> bool:
        """Record where the outputs are. Only the given values change. False if no such episode."""
        with self._tx() as conn:
            cursor = conn.execute(
                """
                UPDATE episodes SET
                    headline = COALESCE(?, headline),
                    transcript_path = COALESCE(?, transcript_path),
                    analysis_path = COALESCE(?, analysis_path)
                WHERE video_id = ?
                """,
                (headline, _path_text(transcript_path), _path_text(analysis_path), video_id),
            )
            return cursor.rowcount > 0

    def get_episode(self, video_id: str) -> EpisodeRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE video_id = ?", (video_id,)
            ).fetchone()
        return _episode_from_row(row) if row else None

    def list_episodes(self, channel_mode: ChannelMode | None = None) -> list[EpisodeRecord]:
        """Newest upload first; episodes without a date come last, newest saved first."""
        sql = "SELECT * FROM episodes"
        params: tuple = ()
        if channel_mode is not None:
            sql += " WHERE channel_mode = ?"
            params = (channel_mode.value,)
        sql += " ORDER BY upload_date IS NULL, upload_date DESC, created_at DESC, rowid DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_episode_from_row(row) for row in rows]

    # ------------------------------------------------------------------ jobs

    def create_job(self, video_id: str) -> int:
        """Start a job for an existing episode, with every step pending."""
        now = self._now()
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM episodes WHERE video_id = ?", (video_id,)).fetchone() is None:
                raise StorageError(f"Unknown episode: {video_id}")
            cursor = conn.execute(
                "INSERT INTO jobs (video_id, status, created_at, updated_at) VALUES (?, 'pending', ?, ?)",
                (video_id, now, now),
            )
            job_id = cursor.lastrowid
            conn.executemany(
                "INSERT INTO job_steps (job_id, step, state, updated_at) VALUES (?, ?, 'pending', ?)",
                [(job_id, step, now) for step in STEPS],
            )
        return job_id

    def update_step(self, job_id: int, step: str, state: StepState, error: str | None = None) -> None:
        """Set one step's state and refresh the job status. Clears the error unless one is given."""
        if step not in STEPS:
            raise StorageError(f"Unknown step: {step}")
        now = self._now()
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE job_steps SET state = ?, error = ?, updated_at = ? WHERE job_id = ? AND step = ?",
                (state, error, now, job_id, step),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"Unknown job: {job_id}")
            states = [
                row["state"]
                for row in conn.execute("SELECT state FROM job_steps WHERE job_id = ?", (job_id,))
            ]
            conn.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?",
                (_job_status(states), now, job_id),
            )

    def get_job(self, job_id: int) -> JobRecord | None:
        with self._lock:
            job = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if job is None:
                return None
            step_rows = self._conn.execute(
                "SELECT step, state, error FROM job_steps WHERE job_id = ?", (job_id,)
            ).fetchall()
        by_step = {row["step"]: StepRecord(state=row["state"], error=row["error"]) for row in step_rows}
        return JobRecord(
            id=job["id"],
            video_id=job["video_id"],
            status=job["status"],
            steps={step: by_step[step] for step in STEPS},  # always in pipeline order
            created_at=job["created_at"],
            updated_at=job["updated_at"],
        )

    def latest_job_id(self, video_id: str) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM jobs WHERE video_id = ? ORDER BY id DESC LIMIT 1", (video_id,)
            ).fetchone()
        return row["id"] if row else None

    # ------------------------------------------------------------------ cards

    def replace_cards(self, video_id: str, cards: Sequence[StockCard]) -> None:
        """Replace all of an episode's cards; list order becomes the display order."""
        with self._tx() as conn:
            conn.execute("DELETE FROM cards WHERE video_id = ?", (video_id,))
            for position, card in enumerate(cards):
                _insert_card(conn, video_id, position, card)

    def upsert_card(self, video_id: str, position: int, card: StockCard) -> None:
        with self._tx() as conn:
            _insert_card(conn, video_id, position, card)

    def list_cards(self, video_id: str) -> list[StockCard]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT card_json FROM cards WHERE video_id = ? ORDER BY position", (video_id,)
            ).fetchall()
        return [StockCard.model_validate_json(row["card_json"]) for row in rows]

    def update_card_status(
        self, video_id: str, position: int, status: CardStatus, note: str | None = None
    ) -> StockCard | None:
        """Change a card's status and note. The new card must still be valid (e.g. ``ready`` needs numbers)."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT card_json FROM cards WHERE video_id = ? AND position = ?", (video_id, position)
            ).fetchone()
            if row is None:
                return None
            data = StockCard.model_validate_json(row["card_json"]).model_dump()
            data.update(status=status, note=note)
            try:
                card = StockCard.model_validate(data)
            except ValidationError as exc:
                raise StorageError(f"Card cannot be set to {status!r}: {exc.errors()[0]['msg']}") from exc
            _insert_card(conn, video_id, position, card)
        return card


def _insert_card(conn: sqlite3.Connection, video_id: str, position: int, card: StockCard) -> None:
    conn.execute(
        """
        INSERT INTO cards (video_id, position, name, ticker, status, card_json)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(video_id, position) DO UPDATE SET
            name = excluded.name, ticker = excluded.ticker,
            status = excluded.status, card_json = excluded.card_json
        """,
        (
            video_id,
            position,
            card.mention.name,
            card.mention.ticker,
            card.status,
            card.model_dump_json(),
        ),
    )


def _job_status(states: Sequence[str]) -> JobStatus:
    if "failed" in states:
        return "failed"
    if all(state in ("done", "skipped") for state in states):
        return "done"
    if "running" in states or "done" in states or "skipped" in states:
        return "running"
    return "pending"


def _episode_from_row(row: sqlite3.Row) -> EpisodeRecord:
    return EpisodeRecord(
        info=VideoInfo(
            video_id=row["video_id"],
            title=row["title"],
            channel=row["channel"],
            upload_date=date.fromisoformat(row["upload_date"]) if row["upload_date"] else None,
            duration_seconds=row["duration_seconds"],
            url=row["url"],
        ),
        channel_mode=ChannelMode(row["channel_mode"]),
        headline=row["headline"],
        transcript_path=row["transcript_path"],
        analysis_path=row["analysis_path"],
        created_at=row["created_at"],
    )
