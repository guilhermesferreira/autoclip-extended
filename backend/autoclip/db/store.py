"""CRUD operations over the AutoClip database.

Every function opens its own transaction via :func:`autoclip.db.connection`,
so callers don't manage commits. Functions are synchronous; async callers should
wrap them in ``asyncio.to_thread``.
"""

from __future__ import annotations

import json
from typing import Any

from . import connection
from .models import (
    Clip,
    ClipAppearance,
    ClipEdit,
    ClipStatus,
    Export,
    Job,
    JobStatus,
    Source,
    Transcript,
    utcnow,
)

# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------


def create_source(source: Source) -> Source:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO sources (id, type, url, filename, path, title, channel,
                                 duration_s, width, height, fps, has_audio,
                                 has_video, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source.id,
                source.type,
                source.url,
                source.filename,
                source.path,
                source.title,
                source.channel,
                source.duration_s,
                source.width,
                source.height,
                source.fps,
                int(source.has_audio),
                int(source.has_video),
                source.created_at,
            ),
        )
    return source


def get_source(source_id: str) -> Source | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    return Source.from_row(row) if row else None


def list_sources(limit: int = 50) -> list[Source]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM sources ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [Source.from_row(r) for r in rows]


def list_youtube_sources() -> list[Source]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM sources WHERE type = 'youtube' ORDER BY created_at DESC"
        ).fetchall()
    return [Source.from_row(row) for row in rows]


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------


def create_job(job: Job) -> Job:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, source_id, status, current_stage, progress, error,
                              provider, settings_json, created_at, updated_at,
                              started_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job.id,
                job.source_id,
                job.status,
                job.current_stage,
                job.progress,
                job.error,
                job.provider,
                json.dumps(job.settings),
                job.created_at,
                job.updated_at,
                job.started_at,
                job.finished_at,
            ),
        )
    return job


def get_job(job_id: str) -> Job | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return Job.from_row(row) if row else None


def list_jobs(limit: int = 50, status: JobStatus | None = None) -> list[Job]:
    query = "SELECT * FROM jobs"
    params: list[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)

    with connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [Job.from_row(r) for r in rows]


class _Unset:
    """Sentinel distinguishing "leave this alone" from "set this to NULL".

    Without it, nullable columns can only ever be written, never cleared — a
    retried job would keep displaying the error message from its failed run.
    """

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "UNSET"


UNSET = _Unset()


def update_job(
    job_id: str,
    *,
    status: JobStatus | None = None,
    current_stage: str | None = None,
    progress: float | None = None,
    error: str | None | _Unset = UNSET,
    started_at: str | None | _Unset = UNSET,
    finished_at: str | None | _Unset = UNSET,
) -> None:
    """Patch the supplied fields. Omitted fields are left untouched.

    Nullable fields take :data:`UNSET` as their default, so passing ``None``
    explicitly clears them.

    ``updated_at`` is always refreshed so the UI can detect staleness.
    """
    fields: dict[str, Any] = {"updated_at": utcnow()}
    for name, value in (
        ("status", status),
        ("current_stage", current_stage),
        ("progress", progress),
    ):
        if value is not None:
            fields[name] = value

    for name, value in (
        ("error", error),
        ("started_at", started_at),
        ("finished_at", finished_at),
    ):
        if not isinstance(value, _Unset):
            fields[name] = value

    assignments = ", ".join(f"{name} = ?" for name in fields)
    with connection() as conn:
        conn.execute(
            f"UPDATE jobs SET {assignments} WHERE id = ?",
            (*fields.values(), job_id),
        )


def next_queued_job() -> Job | None:
    """Return the oldest queued job — the FIFO the worker pulls from."""
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
    return Job.from_row(row) if row else None


# --------------------------------------------------------------------------
# Transcripts
# --------------------------------------------------------------------------


def upsert_transcript(transcript: Transcript) -> Transcript:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO transcripts (job_id, json_path, language, model,
                                     has_diarization, word_count, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                json_path = excluded.json_path,
                language = excluded.language,
                model = excluded.model,
                has_diarization = excluded.has_diarization,
                word_count = excluded.word_count,
                source = excluded.source
            """,
            (
                transcript.job_id,
                transcript.json_path,
                transcript.language,
                transcript.model,
                int(transcript.has_diarization),
                transcript.word_count,
                transcript.source,
                transcript.created_at,
            ),
        )
    return transcript


def get_transcript(job_id: str) -> Transcript | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM transcripts WHERE job_id = ?", (job_id,)).fetchone()
    return Transcript.from_row(row) if row else None


# --------------------------------------------------------------------------
# Clips
# --------------------------------------------------------------------------


def replace_clips(job_id: str, clips: list[Clip]) -> list[Clip]:
    """Swap in a fresh set of clips for a job.

    Used when highlight detection reruns — a retry should not leave the previous
    run's candidates behind.
    """
    with connection() as conn:
        conn.execute("DELETE FROM clips WHERE job_id = ?", (job_id,))
        conn.executemany(
            """
            INSERT INTO clips (id, job_id, rank, start_s, end_s, start_word, end_word,
                               title, hook, score, reason, status, user_trimmed, created_at,
                               descriptive_title, title_suggestions_json, editorial_state,
                                   editorial_assessed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.id,
                    c.job_id,
                    c.rank,
                    c.start_s,
                    c.end_s,
                    c.start_word,
                    c.end_word,
                    c.title,
                    c.hook,
                    c.score,
                    c.reason,
                    c.status,
                    int(c.user_trimmed),
                    c.created_at,
                    c.descriptive_title or c.title,
                    json.dumps(c.title_suggestions, ensure_ascii=False),
                    c.editorial_state,
                    int(c.editorial_assessed or c.score > 0),
                )
                for c in clips
            ],
        )
    return clips


def get_clip(clip_id: str) -> Clip | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    return Clip.from_row(row) if row else None


def create_manual_clip(clip: Clip) -> Clip:
    with connection() as conn:
        conn.execute(
            """INSERT INTO clips (id, job_id, rank, start_s, end_s, start_word, end_word,
                                  title, descriptive_title, reason, user_trimmed, created_at,
                                  editorial_state, manual_score, manually_created)
               VALUES (?, ?, (SELECT COALESCE(MAX(rank), 0) + 1 FROM clips WHERE job_id = ?),
                       ?, ?, ?, ?, ?, ?, ?, 1, ?, 'pending', ?, 1)""",
            (
                clip.id,
                clip.job_id,
                clip.job_id,
                clip.start_s,
                clip.end_s,
                clip.start_word,
                clip.end_word,
                clip.title,
                clip.title,
                clip.reason,
                clip.created_at,
                clip.manual_score,
            ),
        )
        return Clip.from_row(
            conn.execute("SELECT * FROM clips WHERE id = ?", (clip.id,)).fetchone()
        )


def timeline_clips(job_id: str) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT id, title, start_s, end_s, status, manual_score, manually_created,
                      CASE WHEN editorial_assessed OR score > 0 THEN score END AS editorial_score,
                      EXISTS (SELECT 1 FROM exports e WHERE e.clip_id = clips.id) AS has_export
               FROM clips WHERE job_id = ? ORDER BY start_s, end_s, id""",
            (job_id,),
        )
        return [dict(row) for row in rows]


def job_exports(job_id: str) -> list[Export]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT e.* FROM exports e JOIN clips c ON e.clip_id = c.id WHERE c.job_id = ?
               ORDER BY c.rank, e.created_at DESC, e.id DESC""",
            (job_id,),
        )
        return [Export.from_row(row) for row in rows]


def list_clips(job_id: str) -> list[Clip]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM clips WHERE job_id = ? ORDER BY rank ASC", (job_id,)
        ).fetchall()
    return [Clip.from_row(r) for r in rows]


def page_clips(job_id: str, limit: int, offset: int, view: str, sort: str):
    conditions = {
        "approved": " AND editorial_state = 'approved'",
        "pending": " AND editorial_state = 'pending'",
        "kept": " AND status = 'kept'",
    }
    where = "WHERE job_id = ?" + conditions.get(view, "")
    order = "score DESC, rank, id" if sort == "score" else "rank, id"
    with connection() as conn:
        stats = conn.execute(
            """SELECT COUNT(*) AS total, COUNT(CASE WHEN status = 'kept' THEN 1 END) AS kept,
               COUNT(CASE WHEN editorial_state = 'pending' AND status = 'candidate' THEN 1
                   END) AS pending
               FROM clips WHERE job_id = ?""",
            (job_id,),
        ).fetchone()
        matched = (
            stats["total"]
            if view == "all"
            else conn.execute(
                "SELECT COUNT(*) FROM clips " + where,
                (job_id,),
            ).fetchone()[0]
        )
        rows = conn.execute(
            f"SELECT * FROM clips {where} ORDER BY {order} LIMIT ? OFFSET ?",
            (job_id, limit, offset),
        ).fetchall()
    return [Clip.from_row(row) for row in rows], {**dict(stats), "matched": matched}


def update_clip(
    clip_id: str,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    start_word: int | None = None,
    end_word: int | None = None,
    title: str | None = None,
    status: ClipStatus | None = None,
    user_trimmed: bool | None = None,
    manual_score: int | None = None,
    update_manual_score: bool = False,
) -> None:
    fields: dict[str, Any] = {}
    for name, value in (
        ("start_s", start_s),
        ("end_s", end_s),
        ("start_word", start_word),
        ("end_word", end_word),
        ("title", title),
        ("status", status),
    ):
        if value is not None:
            fields[name] = value
    if user_trimmed is not None:
        fields["user_trimmed"] = int(user_trimmed)
    if update_manual_score:
        fields["manual_score"] = manual_score

    if not fields:
        return

    assignments = ", ".join(f"{name} = ?" for name in fields)
    with connection() as conn:
        conn.execute(
            f"UPDATE clips SET {assignments} WHERE id = ?",
            (*fields.values(), clip_id),
        )


def save_editorial_review(previous: list[Clip], reviewed: list[Clip]) -> None:
    with connection() as conn:
        conn.executemany(
            """UPDATE clips SET score = ?, reason = ?, editorial_state = ?, editorial_assessed = ?
               WHERE id = ? AND start_s = ? AND end_s = ? AND status != 'discarded'
                 AND score = ? AND editorial_assessed = ?""",
            [
                (
                    new.score,
                    new.reason,
                    new.editorial_state,
                    int(new.editorial_assessed or new.score > 0),
                    old.id,
                    old.start_s,
                    old.end_s,
                    old.score,
                    int(old.editorial_assessed),
                )
                for old, new in zip(previous, reviewed, strict=True)
            ],
        )


def save_title_suggestions(clip: Clip, suggestions: list[str]) -> bool:
    with connection() as conn:
        updated = conn.execute(
            """UPDATE clips SET title_suggestions_json = ?
               WHERE id = ? AND start_s = ? AND end_s = ? AND title_suggestions_json = ?""",
            (
                json.dumps(suggestions, ensure_ascii=False),
                clip.id,
                clip.start_s,
                clip.end_s,
                json.dumps(clip.title_suggestions, ensure_ascii=False),
            ),
        )
        return updated.rowcount == 1


# --------------------------------------------------------------------------
# Clip edits
# --------------------------------------------------------------------------


def upsert_clip_edit(edit: ClipEdit) -> ClipEdit:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO clip_edits (clip_id, edited_words_json, caption_style, ratio, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                edited_words_json = excluded.edited_words_json,
                caption_style = excluded.caption_style,
                ratio = excluded.ratio,
                updated_at = excluded.updated_at
            """,
            (
                edit.clip_id,
                json.dumps(edit.edited_words) if edit.edited_words is not None else None,
                edit.caption_style,
                edit.ratio,
                utcnow(),
            ),
        )
    return edit


def get_clip_edit(clip_id: str) -> ClipEdit | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM clip_edits WHERE clip_id = ?", (clip_id,)).fetchone()
    return ClipEdit.from_row(row) if row else None


def get_clip_appearance(clip_id: str) -> ClipAppearance:
    with connection() as conn:
        row = conn.execute(
            """SELECT caption_scale, overlay_text, watermark_png, captions_enabled,
                      overlay_position, watermark_position, overlay_style, overlay_opacity,
                          watermark_opacity,
                      overlay_scale, watermark_scale, overlay_xy, watermark_xy,
                      caption_xy, caption_color, overlay_color
               FROM clip_appearance WHERE clip_id=?""",
            (clip_id,),
        ).fetchone()
    if row is None:
        return ClipAppearance()
    return ClipAppearance(
        caption_scale=row["caption_scale"],
        overlay_text=row["overlay_text"],
        watermark_png=row["watermark_png"],
        captions_enabled=bool(row["captions_enabled"]),
        overlay_position=row["overlay_position"],
        watermark_position=row["watermark_position"],
        overlay_style=row["overlay_style"],
        overlay_opacity=row["overlay_opacity"],
        watermark_opacity=row["watermark_opacity"],
        overlay_scale=row["overlay_scale"],
        watermark_scale=row["watermark_scale"],
        overlay_xy=tuple(json.loads(row["overlay_xy"])) if row["overlay_xy"] else None,
        watermark_xy=tuple(json.loads(row["watermark_xy"])) if row["watermark_xy"] else None,
        caption_xy=tuple(json.loads(row["caption_xy"])) if row["caption_xy"] else None,
        caption_color=row["caption_color"],
        overlay_color=row["overlay_color"],
    )


def update_clip_appearance(
    clip_id: str,
    *,
    caption_scale: int | None,
    overlay_text: str | None,
    captions_enabled: bool | None,
    overlay_position: str | None,
    watermark_position: str | None,
    overlay_style: str | None,
    overlay_opacity: int | None,
    watermark_opacity: int | None,
    overlay_scale: int | None,
    watermark_scale: int | None,
    overlay_xy: tuple[int, int] | None = None,
    watermark_xy: tuple[int, int] | None = None,
    overrides: dict[str, Any] | None = None,
) -> None:
    overrides = overrides or {}
    caption_xy = overrides.get("caption_xy")
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO clip_appearance
                (clip_id, caption_scale, overlay_text, captions_enabled, overlay_position,
                    watermark_position,
                 overlay_style, overlay_opacity, watermark_opacity, overlay_scale, watermark_scale,
                 overlay_xy, watermark_xy, caption_xy, caption_color, overlay_color)
            VALUES (:clip_id, coalesce(:caption_scale, 100), coalesce(:overlay_text, ''),
                    coalesce(:captions_enabled, 1), coalesce(:overlay_position, 'default'),
                    coalesce(:watermark_position, 'bottom-right'), coalesce(:overlay_style,
                        'default'),
                    coalesce(:overlay_opacity, 100), coalesce(:watermark_opacity, 100),
                    coalesce(:overlay_scale, 100), coalesce(:watermark_scale, 100),
                    :overlay_xy, :watermark_xy, :caption_xy, :caption_color, :overlay_color)
            ON CONFLICT(clip_id) DO UPDATE SET
                caption_scale=coalesce(:caption_scale, clip_appearance.caption_scale),
                overlay_text=coalesce(:overlay_text, clip_appearance.overlay_text),
                captions_enabled=coalesce(:captions_enabled, clip_appearance.captions_enabled),
                overlay_position=coalesce(:overlay_position, clip_appearance.overlay_position),
                watermark_position=coalesce(:watermark_position,
                    clip_appearance.watermark_position),
                overlay_style=coalesce(:overlay_style, clip_appearance.overlay_style),
                overlay_opacity=coalesce(:overlay_opacity, clip_appearance.overlay_opacity),
                watermark_opacity=coalesce(:watermark_opacity, clip_appearance.watermark_opacity),
                overlay_scale=coalesce(:overlay_scale, clip_appearance.overlay_scale),
                watermark_scale=coalesce(:watermark_scale, clip_appearance.watermark_scale),
                overlay_xy=coalesce(:overlay_xy, clip_appearance.overlay_xy),
                watermark_xy=coalesce(:watermark_xy, clip_appearance.watermark_xy),
                caption_xy=CASE WHEN :set_caption_xy THEN :caption_xy ELSE
                    clip_appearance.caption_xy END,
                caption_color=CASE WHEN :set_caption_color THEN :caption_color ELSE
                    clip_appearance.caption_color END,
                overlay_color=CASE WHEN :set_overlay_color THEN :overlay_color ELSE
                    clip_appearance.overlay_color END
        """,
            {
                "clip_id": clip_id,
                "caption_scale": caption_scale,
                "overlay_text": overlay_text,
                "captions_enabled": captions_enabled,
                "overlay_position": overlay_position,
                "watermark_position": watermark_position,
                "overlay_style": overlay_style,
                "overlay_opacity": overlay_opacity,
                "watermark_opacity": watermark_opacity,
                "overlay_scale": overlay_scale,
                "watermark_scale": watermark_scale,
                "overlay_xy": json.dumps(overlay_xy) if overlay_xy is not None else None,
                "watermark_xy": json.dumps(watermark_xy) if watermark_xy is not None else None,
                "caption_xy": json.dumps(caption_xy) if caption_xy is not None else None,
                "caption_color": overrides.get("caption_color"),
                "overlay_color": overrides.get("overlay_color"),
                "set_caption_xy": "caption_xy" in overrides,
                "set_caption_color": "caption_color" in overrides,
                "set_overlay_color": "overlay_color" in overrides,
            },
        )


def set_clip_watermark(clip_id: str, png: bytes | None) -> None:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO clip_appearance (clip_id, watermark_png) VALUES (?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET watermark_png=excluded.watermark_png
        """,
            (clip_id, png),
        )


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------


def create_export(export: Export) -> Export:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO exports (id, clip_id, path, ratio, style, size_bytes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                export.id,
                export.clip_id,
                export.path,
                export.ratio,
                export.style,
                export.size_bytes,
                export.created_at,
            ),
        )
    return export


def get_export(export_id: str) -> Export | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM exports WHERE id = ?", (export_id,)).fetchone()
    return Export.from_row(row) if row else None


def list_exports(clip_id: str) -> list[Export]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM exports WHERE clip_id = ? ORDER BY created_at DESC", (clip_id,)
        ).fetchall()
    return [Export.from_row(r) for r in rows]
