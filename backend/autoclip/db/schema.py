"""SQLite schema and migrations.

Migrations are driven by SQLite's ``user_version`` pragma: each entry in
:data:`MIGRATIONS` moves the database forward one version. Applying them is
idempotent, so :func:`migrate` runs safely on every startup.

We use raw ``sqlite3`` rather than an ORM. The schema is six small tables read
by one local process, so an ORM would add a dependency and a layer of
indirection without buying anything.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

_V1 = """
CREATE TABLE sources (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL CHECK (type IN ('youtube', 'upload')),
    url         TEXT,
    filename    TEXT,
    path        TEXT NOT NULL,
    title       TEXT NOT NULL DEFAULT '',
    channel     TEXT,
    duration_s  REAL NOT NULL DEFAULT 0,
    width       INTEGER,
    height      INTEGER,
    fps         REAL,
    has_audio   INTEGER NOT NULL DEFAULT 1,
    has_video   INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL
);

CREATE TABLE jobs (
    id            TEXT PRIMARY KEY,
    source_id     TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    status        TEXT NOT NULL CHECK (status IN ('queued','running','failed','done','cancelled')),
    current_stage TEXT NOT NULL DEFAULT '',
    progress      REAL NOT NULL DEFAULT 0,
    error         TEXT,
    provider      TEXT NOT NULL DEFAULT '',
    settings_json TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX idx_jobs_source ON jobs(source_id);
CREATE INDEX idx_jobs_status ON jobs(status);

CREATE TABLE transcripts (
    job_id          TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    json_path       TEXT NOT NULL,
    language        TEXT NOT NULL DEFAULT '',
    model           TEXT NOT NULL DEFAULT '',
    has_diarization INTEGER NOT NULL DEFAULT 0,
    word_count      INTEGER NOT NULL DEFAULT 0,
    source          TEXT NOT NULL DEFAULT 'whisper',
    created_at      TEXT NOT NULL
);

CREATE TABLE clips (
    id           TEXT PRIMARY KEY,
    job_id       TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    rank         INTEGER NOT NULL DEFAULT 0,
    start_s      REAL NOT NULL,
    end_s        REAL NOT NULL,
    start_word   INTEGER NOT NULL DEFAULT 0,
    end_word     INTEGER NOT NULL DEFAULT 0,
    title        TEXT NOT NULL DEFAULT '',
    hook         TEXT NOT NULL DEFAULT '',
    score        INTEGER NOT NULL DEFAULT 0,
    reason       TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'candidate'
                 CHECK (status IN ('candidate','kept','discarded','exported')),
    user_trimmed INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL
);
CREATE INDEX idx_clips_job ON clips(job_id, rank);

CREATE TABLE clip_edits (
    clip_id           TEXT PRIMARY KEY REFERENCES clips(id) ON DELETE CASCADE,
    edited_words_json TEXT,
    caption_style     TEXT NOT NULL DEFAULT 'bold_pop',
    ratio             TEXT NOT NULL DEFAULT '9:16',
    updated_at        TEXT NOT NULL
);

CREATE TABLE exports (
    id         TEXT PRIMARY KEY,
    clip_id    TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    path       TEXT NOT NULL,
    ratio      TEXT NOT NULL DEFAULT '9:16',
    style      TEXT NOT NULL DEFAULT 'bold_pop',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_exports_clip ON exports(clip_id);
"""


def _migration_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(_V1)


#: Ordered migrations. Index + 1 is the resulting ``user_version``.
#: Append only — never edit a migration that has shipped.
def _migration_v2(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE clips ADD COLUMN descriptive_title TEXT NOT NULL DEFAULT ''")
    conn.execute("ALTER TABLE clips ADD COLUMN title_suggestions_json TEXT NOT NULL DEFAULT '[]'")
    conn.execute("UPDATE clips SET descriptive_title = title")


def _migration_v3(conn: sqlite3.Connection) -> None:
    conn.execute(
        "ALTER TABLE clips ADD COLUMN editorial_state TEXT NOT NULL DEFAULT 'legacy' "
        "CHECK (editorial_state IN ('legacy', 'approved', 'pending'))"
    )


def _migration_v4(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE clips ADD COLUMN editorial_assessed INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "UPDATE clips SET editorial_assessed = 1 WHERE score > 0 OR editorial_state = 'approved'"
    )


def _migration_v5(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS clip_appearance (
            clip_id TEXT PRIMARY KEY REFERENCES clips(id) ON DELETE CASCADE,
            caption_scale INTEGER NOT NULL DEFAULT 100 CHECK (caption_scale BETWEEN 60 AND 160),
            overlay_text TEXT NOT NULL DEFAULT '',
            watermark_png BLOB
        )
    """)


def _migration_v6(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(clip_appearance)")}
    if "overlay_position" in columns:
        return
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    conn.execute("""
        CREATE TABLE clip_appearance_next (
            clip_id TEXT PRIMARY KEY REFERENCES clips(id) ON DELETE CASCADE,
            caption_scale INTEGER NOT NULL DEFAULT 100 CHECK (caption_scale BETWEEN 10 AND 160),
            overlay_text TEXT NOT NULL DEFAULT '',
            watermark_png BLOB,
            captions_enabled INTEGER NOT NULL DEFAULT 1 CHECK (captions_enabled IN (0, 1)),
            overlay_position TEXT NOT NULL DEFAULT 'default',
            watermark_position TEXT NOT NULL DEFAULT 'bottom-right'
        )
    """)
    conn.execute("""
        INSERT INTO clip_appearance_next (clip_id, caption_scale, overlay_text, watermark_png)
        SELECT clip_id, caption_scale, overlay_text, watermark_png FROM clip_appearance
    """)
    conn.execute("DROP TABLE clip_appearance")
    conn.execute("ALTER TABLE clip_appearance_next RENAME TO clip_appearance")


def _migration_v7(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(clip_appearance)")}
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    if "overlay_style" not in columns:
        conn.execute(
            "ALTER TABLE clip_appearance ADD COLUMN overlay_style TEXT NOT NULL DEFAULT 'default'"
        )
    for column in ("overlay_opacity", "watermark_opacity"):
        if column not in columns:
            conn.execute(
                f"ALTER TABLE clip_appearance ADD COLUMN {column} INTEGER NOT NULL DEFAULT 100 "
                f"CHECK ({column} BETWEEN 0 AND 100)"
            )


def _migration_v8(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(clip_appearance)")}
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    for column in ("overlay_scale", "watermark_scale"):
        if column not in columns:
            conn.execute(
                f"ALTER TABLE clip_appearance ADD COLUMN {column} INTEGER NOT NULL DEFAULT 100 "
                f"CHECK ({column} BETWEEN 10 AND 200)"
            )


def _migration_v9(conn: sqlite3.Connection) -> None:
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(clip_appearance)")}
    for column in ("overlay_xy", "watermark_xy"):
        if column not in columns:
            conn.execute(f"ALTER TABLE clip_appearance ADD COLUMN {column} TEXT")


def _migration_v10(conn: sqlite3.Connection) -> None:
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(clip_appearance)")}
    for column in ("caption_xy", "caption_color", "overlay_color"):
        if column not in columns:
            conn.execute(f"ALTER TABLE clip_appearance ADD COLUMN {column} TEXT")


def _migration_v11(conn: sqlite3.Connection) -> None:
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(clips)")}
    if "manual_score" not in columns:
        conn.execute(
            "ALTER TABLE clips ADD COLUMN manual_score INTEGER CHECK (manual_score BETWEEN "
            "0 AND 100)"
        )
    if "manually_created" not in columns:
        conn.execute("ALTER TABLE clips ADD COLUMN manually_created INTEGER NOT NULL DEFAULT 0")


MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [
    _migration_v1,
    _migration_v2,
    _migration_v3,
    _migration_v4,
    _migration_v5,
    _migration_v6,
    _migration_v7,
    _migration_v8,
    _migration_v9,
    _migration_v10,
    _migration_v11,
]

SCHEMA_VERSION = len(MIGRATIONS)


def migrate(conn: sqlite3.Connection) -> int:
    """Apply any outstanding migrations. Returns the resulting schema version."""
    current: int = conn.execute("PRAGMA user_version").fetchone()[0]

    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema version {current} is newer than this AutoClip "
            f"build supports ({SCHEMA_VERSION}). Upgrade AutoClip."
        )

    for version in range(current, SCHEMA_VERSION):
        migration = MIGRATIONS[version]
        with conn:
            migration(conn)
            # PRAGMA doesn't accept bound parameters; version is loop-controlled.
            conn.execute(f"PRAGMA user_version = {version + 1}")

    return SCHEMA_VERSION
