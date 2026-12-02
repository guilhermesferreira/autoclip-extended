"""Pydantic request and response models for the REST API.

Kept separate from the dataclasses in ``db.models``: those mirror SQLite rows,
these are the wire contract. Splitting them means a schema change doesn't
silently reshape the API, and the API can expose derived fields (durations,
export URLs) that don't belong in storage.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from ..db import models


class SourceOut(BaseModel):
    id: str
    type: str
    title: str
    url: str | None = None
    filename: str | None = None
    channel: str | None = None
    duration_s: float
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    has_audio: bool
    has_video: bool
    created_at: str

    @classmethod
    def of(cls, source: models.Source) -> SourceOut:
        # Built field by field rather than from vars(): the row carries an
        # absolute filesystem path that has no business leaving the process.
        return cls(
            id=source.id,
            type=source.type,
            title=source.title,
            url=source.url,
            filename=source.filename,
            channel=source.channel,
            duration_s=source.duration_s,
            width=source.width,
            height=source.height,
            fps=source.fps,
            has_audio=source.has_audio,
            has_video=source.has_video,
            created_at=source.created_at,
        )


class YouTubeIngestIn(BaseModel):
    url: str
    cookies_from_browser: str | None = None


class JobSettingsIn(BaseModel):
    """Per-job overrides. Anything omitted falls back to saved settings."""

    provider: str | None = None
    whisper_model: str | None = None
    language: str | None = None
    diarization: bool | None = None
    min_duration_s: float | None = Field(default=None, gt=0)
    max_duration_s: float | None = Field(default=None, gt=0)
    max_clips: int | None = Field(default=None, strict=True, ge=1)
    max_review_candidates: int | None = Field(default=None, strict=True, ge=1)
    max_speech_gap_s: float | None = Field(default=None, ge=0, le=60)
    caption_style: str | None = None
    ratio: Literal["9:16", "1:1", "16:9"] | None = None


class JobCreateIn(BaseModel):
    source_id: str
    settings: JobSettingsIn = Field(default_factory=JobSettingsIn)


class JobOut(BaseModel):
    id: str
    source_id: str
    status: str
    current_stage: str
    progress: float
    error: str | None = None
    provider: str
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    source: SourceOut | None = None

    @classmethod
    def of(cls, job: models.Job, source: models.Source | None = None) -> JobOut:
        return cls(
            id=job.id,
            source_id=job.source_id,
            status=job.status,
            current_stage=job.current_stage,
            progress=job.progress,
            error=job.error,
            provider=job.provider,
            created_at=job.created_at,
            updated_at=job.updated_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            source=SourceOut.of(source) if source else None,
        )


class WordOut(BaseModel):
    text: str
    start: float
    end: float
    speaker: str | None = None


class ExportOut(BaseModel):
    id: str
    clip_id: str
    ratio: str
    style: str
    size_bytes: int
    created_at: str
    download_url: str

    @classmethod
    def of(cls, export: models.Export) -> ExportOut:
        return cls(
            id=export.id,
            clip_id=export.clip_id,
            ratio=export.ratio,
            style=export.style,
            size_bytes=export.size_bytes,
            created_at=export.created_at,
            download_url=f"/api/exports/{export.id}/download",
        )


class ClipOut(BaseModel):
    id: str
    job_id: str
    rank: int
    start_s: float
    end_s: float
    duration_s: float
    start_word: int
    end_word: int
    title: str
    descriptive_title: str = ""
    title_suggestions: list[str] = Field(default_factory=list)
    editorial_state: Literal["legacy", "approved", "pending"] = "legacy"
    editorial_assessed: bool = False
    hook: str
    score: int
    manual_score: int | None = None
    manually_created: bool = False
    reason: str
    status: str
    user_trimmed: bool
    caption_style: str = "bold_pop"
    ratio: str = "9:16"
    exports: list[ExportOut] = Field(default_factory=list)

    @classmethod
    def of(
        cls,
        clip: models.Clip,
        *,
        edit: models.ClipEdit | None = None,
        exports: list[models.Export] | None = None,
    ) -> ClipOut:
        return cls(
            id=clip.id,
            job_id=clip.job_id,
            rank=clip.rank,
            start_s=clip.start_s,
            end_s=clip.end_s,
            duration_s=clip.duration_s,
            start_word=clip.start_word,
            end_word=clip.end_word,
            title=clip.title,
            descriptive_title=clip.descriptive_title or clip.title,
            title_suggestions=clip.title_suggestions,
            editorial_state=clip.editorial_state,
            editorial_assessed=clip.editorial_assessed or clip.score > 0,
            hook=clip.hook,
            score=clip.score,
            manual_score=clip.manual_score,
            manually_created=clip.manually_created,
            reason=clip.reason,
            status=clip.status,
            user_trimmed=clip.user_trimmed,
            caption_style=edit.caption_style if edit else "bold_pop",
            ratio=edit.ratio if edit else "9:16",
            exports=[ExportOut.of(e) for e in (exports or [])],
        )


ManualScore = Annotated[int, Field(ge=0, le=100, strict=True)]
ClipTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class ClipPatchIn(BaseModel):
    start_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    title: ClipTitle | None = None
    status: Literal["candidate", "kept", "discarded", "exported"] | None = None
    manual_score: ManualScore | None = None


class ManualClipIn(BaseModel):
    start_s: float = Field(ge=0, allow_inf_nan=False)
    end_s: float = Field(gt=0, allow_inf_nan=False)
    title: ClipTitle
    manual_score: ManualScore | None = None


class TimelineClipOut(BaseModel):
    id: str
    title: str
    start_s: float
    end_s: float
    status: str
    manual_score: int | None
    manually_created: bool
    editorial_score: int | None
    has_export: bool


class CaptionPatchIn(BaseModel):
    """Word-level caption edits for one clip."""

    words: list[WordOut] | None = None
    caption_style: str | None = None
    ratio: Literal["9:16", "1:1", "16:9"] | None = None


class TitleContextIn(BaseModel):
    context: str = Field(default="", max_length=500)


AppearancePosition = Literal[
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "middle-center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
    "custom",
]
LayerCoordinate = Annotated[int, Field(ge=0, le=10_000, strict=True)]
LayerPoint = tuple[LayerCoordinate, LayerCoordinate]
LayerColor = Annotated[
    str, StringConstraints(strict=True, pattern=r"^#[0-9a-fA-F]{6}$", min_length=7, max_length=7)
]


class ClipAppearance(BaseModel):
    caption_scale: int
    captions_enabled: bool
    overlay_text: str
    overlay_position: AppearancePosition | Literal["default"]
    watermark_position: AppearancePosition
    has_watermark: bool
    overlay_style: str
    overlay_opacity: int
    watermark_opacity: int
    overlay_scale: int
    watermark_scale: int
    overlay_xy: LayerPoint | None = None
    watermark_xy: LayerPoint | None = None
    caption_xy: LayerPoint | None = None
    caption_color: LayerColor | None = None
    overlay_color: LayerColor | None = None


class AppearancePatchIn(BaseModel):
    caption_scale: int | None = Field(default=None, ge=10, le=160, strict=True)
    captions_enabled: bool | None = Field(default=None, strict=True)
    overlay_text: str | None = Field(default=None, max_length=120)
    overlay_position: AppearancePosition | Literal["default"] | None = None
    watermark_position: AppearancePosition | None = None
    overlay_style: str | None = Field(default=None, max_length=40)
    overlay_opacity: int | None = Field(default=None, ge=0, le=100, strict=True)
    watermark_opacity: int | None = Field(default=None, ge=0, le=100, strict=True)
    overlay_scale: int | None = Field(default=None, ge=10, le=200, strict=True)
    watermark_scale: int | None = Field(default=None, ge=10, le=200, strict=True)
    overlay_xy: LayerPoint | None = None
    watermark_xy: LayerPoint | None = None
    caption_xy: LayerPoint | None = None
    caption_color: LayerColor | None = None
    overlay_color: LayerColor | None = None


class ExportRequestIn(BaseModel):
    ratio: Literal["9:16", "1:1", "16:9"] = "9:16"
    style: str = "bold_pop"
    write_srt: bool = False
    framing: Literal["auto", "full"] = "auto"


class CaptionStyleOut(BaseModel):
    key: str
    label: str
    description: str
    #: Enough for the UI to approximate the look in HTML/CSS before rendering.
    preview: dict[str, Any]


class ProviderStatusOut(BaseModel):
    name: str
    available: bool
    detail: str = ""
    models: list[str] = Field(default_factory=list)
    requires_key: bool = True
    has_key: bool = False


class SettingsOut(BaseModel):
    active_provider: str
    providers: dict[str, dict[str, Any]]
    whisper: dict[str, Any]
    clips: dict[str, Any]
    ingest: dict[str, Any]
    export: dict[str, Any]
    insecure_secret_storage: bool
    #: Which providers have a key stored. The keys themselves never leave the
    #: keyring, so the UI shows presence, not value.
    keys_present: dict[str, bool] = Field(default_factory=dict)


class SettingsIn(BaseModel):
    active_provider: str | None = None
    providers: dict[str, dict[str, Any]] | None = None
    whisper: dict[str, Any] | None = None
    clips: dict[str, Any] | None = None
    ingest: dict[str, Any] | None = None
    export: dict[str, Any] | None = None


class SecretIn(BaseModel):
    key: str
    value: str


class SystemOut(BaseModel):
    ready: bool
    python_version: str
    platform: str
    ffmpeg_version: str | None
    has_libass: bool
    nvenc_works: bool
    accel: str
    gpu_name: str | None
    compute_type: str
    diarization_available: bool
