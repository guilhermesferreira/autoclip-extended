"""Clip review, editing, preview media, and export."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path
from subprocess import TimeoutExpired

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

from .. import paths
from ..config import load as load_settings
from ..db import store
from ..db.models import Clip, Export, new_id
from ..pipeline import captions as captions_module
from ..pipeline import editorial, ffmpeg, frame_cache, headlines, preview, scene_context
from ..pipeline import export as export_module
from ..pipeline.reframe import ReframeConfig, build_crop_path
from ..pipeline.reframe.croppath import CropPath, centre_crop
from ..pipeline.runner import JobWorkspace
from ..pipeline.transcript import Transcript, Word
from ..providers import ProviderError, build_provider, detection_config
from .schemas import (
    AppearancePatchIn,
    CaptionPatchIn,
    CaptionStyleOut,
    ClipAppearance,
    ClipOut,
    ClipPatchIn,
    ExportOut,
    ExportRequestIn,
    ManualClipIn,
    TimelineClipOut,
    TitleContextIn,
    WordOut,
)

log = logging.getLogger(__name__)
_framing_slots = asyncio.Semaphore(2)
_thumbnail_slots = asyncio.Semaphore(2)
_generating_titles: set[str] = set()

router = APIRouter(prefix="/api", tags=["clips"])


def _clip_out(clip) -> ClipOut:
    edit = store.get_clip_edit(clip.id)
    exports = store.list_exports(clip.id)
    return ClipOut.of(clip, edit=edit, exports=exports)


@router.get("/jobs/{job_id}/timeline", response_model=list[TimelineClipOut])
async def job_timeline(job_id: str) -> list[dict]:
    if not await asyncio.to_thread(store.get_job, job_id):
        raise HTTPException(status_code=404, detail="Job não encontrado.")
    return await asyncio.to_thread(store.timeline_clips, job_id)


def _word_bounds(
    job_id: str, start_s: float, end_s: float, *, manual: bool = False
) -> tuple[int, int]:
    first, last = _load_transcript(job_id, allow_missing=manual).indices_in_range(start_s, end_s)
    return first, last - 1


def _check_bounds(start_s: float, end_s: float, source) -> None:
    if end_s <= start_s:
        raise HTTPException(status_code=400, detail="O fim deve vir depois do início.")
    if not source or end_s > source.duration_s:
        raise HTTPException(
            status_code=400, detail="O corte deve estar dentro da duração do vídeo original."
        )


@router.post("/jobs/{job_id}/manual-clips", response_model=ClipOut, status_code=201)
async def create_manual_clip(job_id: str, payload: ManualClipIn) -> ClipOut:
    job = await asyncio.to_thread(store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job não encontrado.")
    if job.status != "done":
        raise HTTPException(
            status_code=409, detail="Aguarde o fim do processamento para criar cortes."
        )
    source = await asyncio.to_thread(store.get_source, job.source_id)
    _check_bounds(payload.start_s, payload.end_s, source)
    first, last = await asyncio.to_thread(
        _word_bounds, job_id, payload.start_s, payload.end_s, manual=True
    )
    clip = Clip(
        id=new_id(),
        job_id=job_id,
        start_s=payload.start_s,
        end_s=payload.end_s,
        start_word=first,
        end_word=last,
        title=payload.title,
        manual_score=payload.manual_score,
        reason="Corte criado manualmente na linha do tempo.",
    )
    created = await asyncio.to_thread(store.create_manual_clip, clip)
    return ClipOut.of(created)


@router.get("/clips/{clip_id}/thumbnail")
async def clip_thumbnail(clip_id: str) -> FileResponse:
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    job = await asyncio.to_thread(store.get_job, clip.job_id) if clip else None
    source = await asyncio.to_thread(store.get_source, job.source_id) if job else None
    if not clip or not source or not source.has_video or not Path(source.path).is_file():
        raise HTTPException(status_code=404, detail="Miniatura indisponível.")
    try:
        async with _thumbnail_slots:
            second = frame_cache.frame_times(clip.start_s, clip.end_s)[1]
            path = await asyncio.to_thread(frame_cache.get_frame, Path(source.path), second)
    except (OSError, ffmpeg.FFmpegError, TimeoutExpired):
        raise HTTPException(status_code=404, detail="Miniatura indisponível.") from None
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"}
    )


async def list_clips_for_job(job_id: str) -> list[ClipOut]:
    job = await asyncio.to_thread(store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    clips = await asyncio.to_thread(store.list_clips, job_id)
    return [await asyncio.to_thread(_clip_out, clip) for clip in clips]


@router.get("/clips/{clip_id}", response_model=ClipOut)
async def get_clip(clip_id: str) -> ClipOut:
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")
    return await asyncio.to_thread(_clip_out, clip)


@router.get("/clips/{clip_id}/words", response_model=list[WordOut])
async def clip_words(clip_id: str) -> list[WordOut]:
    """Words for a clip — the caption editor's source of truth.

    Returns the user's edited words when they exist, falling back to the
    transcript's originals.
    """
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")

    transcript = await asyncio.to_thread(
        _load_transcript, clip.job_id, allow_missing=clip.manually_created
    )
    first, last = transcript.indices_in_range(clip.start_s, clip.end_s)
    edit = await asyncio.to_thread(store.get_clip_edit, clip_id)
    replacements = (
        {(w["start"], w["end"]): w["text"] for w in (edit.edited_words or [])} if edit else {}
    )
    return [
        WordOut(
            text=replacements.get((w.start, w.end), w.text),
            start=w.start,
            end=w.end,
            speaker=w.speaker,
        )
        for w in transcript.words[first:last]
        if w.end > clip.start_s and w.start < clip.end_s
    ]


@router.get("/clips/{clip_id}/crop-path")
async def clip_crop_path(clip_id: str) -> dict:
    """The computed crop path for a clip, so the preview can match the export.

    Without this the review player can only centre-crop, which on a tracked shot
    shows different framing from the file that gets rendered — sometimes with
    the speaker half out of frame. Reviewing framing against the wrong framing
    is worse than not previewing it at all.
    """
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")

    workspace = JobWorkspace(clip.job_id)
    cached = workspace.crop_path(clip.id)
    edit = await asyncio.to_thread(store.get_clip_edit, clip.id)
    ratio = edit.ratio if edit else "9:16"
    if (
        clip.editorial_state == "legacy"
        and not clip.user_trimmed
        and ratio == "9:16"
        and cached.exists()
    ):
        return (await asyncio.to_thread(CropPath.load, cached)).to_dict()
    job = await asyncio.to_thread(store.get_job, clip.job_id)
    source = await asyncio.to_thread(store.get_source, job.source_id) if job else None
    if not source or not source.has_video or not Path(source.path).is_file():
        raise HTTPException(status_code=404, detail="No video crop path available.")
    async with _framing_slots:
        return (await asyncio.to_thread(_crop_path_for, workspace, clip, source, ratio)).to_dict()


@router.patch("/clips/{clip_id}", response_model=ClipOut)
async def patch_clip(clip_id: str, payload: ClipPatchIn) -> ClipOut:
    """Trim, retitle, or keep/discard a clip.

    A trim re-derives the word range from the new times, so captions stay in
    step with the boundaries without the client having to compute indices.
    """
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")
    if clip.editorial_state == "pending" and payload.status == "exported":
        raise HTTPException(
            status_code=409, detail="O estado exportado é registrado ao renderizar o corte."
        )

    start_s = payload.start_s if payload.start_s is not None else clip.start_s
    end_s = payload.end_s if payload.end_s is not None else clip.end_s
    trimmed = payload.start_s is not None or payload.end_s is not None
    start_word = end_word = None

    if trimmed:
        job = await asyncio.to_thread(store.get_job, clip.job_id)
        source = await asyncio.to_thread(store.get_source, job.source_id) if job else None
        _check_bounds(start_s, end_s, source)
        start_word, end_word = await asyncio.to_thread(
            _word_bounds, clip.job_id, start_s, end_s, manual=clip.manually_created
        )

    await asyncio.to_thread(
        store.update_clip,
        clip_id,
        start_s=start_s if trimmed else None,
        end_s=end_s if trimmed else None,
        start_word=start_word,
        end_word=end_word,
        title=payload.title,
        status=payload.status,
        user_trimmed=True if trimmed else None,
        manual_score=payload.manual_score,
        update_manual_score="manual_score" in payload.model_fields_set,
    )

    updated = await asyncio.to_thread(store.get_clip, clip_id)
    return await asyncio.to_thread(_clip_out, updated)


_reviewing: set[str] = set()


@router.post("/jobs/{job_id}/reevaluate", response_model=list[ClipOut] | dict[str, int])
async def reevaluate(job_id: str, summary: bool = False) -> list[ClipOut] | dict[str, int]:
    job = await asyncio.to_thread(store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job não encontrado.")
    if job.status != "done" or job_id in _reviewing:
        raise HTTPException(status_code=409, detail="Aguarde o processamento em andamento.")
    _reviewing.add(job_id)
    try:
        candidates = [
            clip
            for clip in await asyncio.to_thread(store.list_clips, job_id)
            if clip.status != "discarded"
        ]
        clips = [
            clip for clip in candidates if not clip.editorial_assessed and not clip.manually_created
        ]
        assessed = 0
        if clips:
            transcript = await asyncio.to_thread(_load_transcript, job_id)
            settings = load_settings()
            provider = build_provider(job.provider or settings.active_provider, settings)
            cfg = replace(detection_config(settings), job_id=job_id)
            limit = job.settings.get("clips", {}).get("max_clips", cfg.max_clips)
            slots = max(0, limit - sum(clip.editorial_state == "approved" for clip in candidates))
            for offset in range(0, len(clips), 24):
                batch = clips[offset : offset + 24]
                updated = await editorial.select(
                    transcript,
                    provider,
                    cfg,
                    [],
                    [],
                    None,
                    [],
                    existing=batch,
                    checkpoint_path=JobWorkspace(job_id).root / "editorial.sqlite3",
                )
                for index, clip in enumerate(updated):
                    if clip.editorial_state != "approved":
                        continue
                    if slots:
                        updated[index] = await editorial.verify_recommendation(
                            clip, transcript, provider, cfg
                        )
                        slots -= updated[index].editorial_state == "approved"
                    else:
                        updated[index] = replace(
                            clip,
                            editorial_state="pending",
                            reason=clip.reason + " Limite de recomendações atingido.",
                        )
                await asyncio.to_thread(store.save_editorial_review, batch, updated)
                assessed += sum(clip.editorial_assessed for clip in updated)
        if summary:
            return {"attempted": len(clips), "assessed": assessed}
        return await list_clips_for_job(job_id)
    finally:
        _reviewing.discard(job_id)


@router.post("/clips/{clip_id}/title-suggestions", response_model=ClipOut)
async def fill_title_suggestions(
    clip_id: str, regenerate: bool = False, payload: TitleContextIn | None = None
) -> ClipOut:
    if clip_id in _generating_titles:
        raise HTTPException(
            status_code=409, detail="As sugestões deste corte já estão sendo geradas."
        )
    _generating_titles.add(clip_id)
    try:
        return await _fill_title_suggestions(clip_id, regenerate, payload)
    finally:
        _generating_titles.discard(clip_id)


async def _fill_title_suggestions(
    clip_id: str, regenerate: bool, payload: TitleContextIn | None
) -> ClipOut:
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")
    if len(clip.title_suggestions) >= 3 and not regenerate:
        return await asyncio.to_thread(_clip_out, clip)
    job = await asyncio.to_thread(store.get_job, clip.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    transcript = await asyncio.to_thread(_load_transcript, clip.job_id)
    before, speech, after = headlines.speech_context(transcript, clip.start_s, clip.end_s)
    context = payload.context.strip() if payload else ""
    settings = load_settings()
    try:
        provider = build_provider(job.provider or settings.active_provider, settings)
        config = replace(detection_config(settings), job_id=job.id)
        source = await asyncio.to_thread(store.get_source, job.source_id)
        if not context and source and source.has_video:
            workspace = JobWorkspace(clip.job_id)
            camera = None
            cached = workspace.crop_path(clip.id)
            if cached.is_file() and not clip.user_trimmed:
                framing = await asyncio.to_thread(CropPath.load, cached)
                camera = next(
                    (segment.facecam for segment in framing.segments if segment.facecam), None
                )
            context = await scene_context.describe(
                Path(source.path),
                clip.start_s,
                clip.end_s,
                workspace.root / "visual-context",
                provider,
                config,
                camera=camera,
                speech=speech.split(),
            )
        if not speech and not context:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Sem fala ou evidência visual suficiente. O corte está disponível para revisão."
                ),
            )
        if (
            not context
            and source
            and source.has_video
            and len(speech.split()) < clip.duration_s * 0.75
        ):
            raise HTTPException(
                status_code=422,
                detail=(
                    "A fala esparsa não descreve a cena e a análise visual não foi conclusiva. "
                    "Revise o trecho."
                ),
            )
        titles = await headlines.generate(
            provider,
            config,
            clip_id=clip.id,
            before=before,
            speech=speech,
            after=after,
            scene=context,
            original=clip.descriptive_title,
        )
    except (ProviderError, ValueError):
        raise HTTPException(
            status_code=502, detail="O provedor não entregou sugestões válidas."
        ) from None
    if not titles:
        raise HTTPException(
            status_code=422,
            detail=(
                "A fala e os quadros analisados não sustentam novas sugestões. "
                "Revise a cena ou edite o título."
            ),
        )
    if titles == clip.title_suggestions or (
        len(titles) < len(clip.title_suggestions) and not regenerate
    ):
        return await asyncio.to_thread(_clip_out, clip)
    if not await asyncio.to_thread(store.save_title_suggestions, clip, titles):
        raise HTTPException(
            status_code=409, detail="O corte mudou. Reabra o item antes de gerar os títulos."
        )
    updated = await asyncio.to_thread(store.get_clip, clip_id)
    return await asyncio.to_thread(_clip_out, updated)


@router.patch("/clips/{clip_id}/captions", response_model=ClipOut)
async def patch_captions(clip_id: str, payload: CaptionPatchIn) -> ClipOut:
    """Store word-level caption edits and style choices for a clip."""
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")

    if payload.caption_style is not None:
        try:
            captions_module.get_style(payload.caption_style)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing = await asyncio.to_thread(store.get_clip_edit, clip_id)
    from ..db.models import ClipEdit

    edit = ClipEdit(
        clip_id=clip_id,
        edited_words=(
            [w.model_dump() for w in payload.words]
            if payload.words is not None
            else (existing.edited_words if existing else None)
        ),
        caption_style=payload.caption_style or (existing.caption_style if existing else "bold_pop"),
        ratio=payload.ratio or (existing.ratio if existing else "9:16"),
    )
    await asyncio.to_thread(store.upsert_clip_edit, edit)

    return await asyncio.to_thread(_clip_out, clip)


@router.get("/clips/{clip_id}/appearance", response_model=ClipAppearance)
async def clip_appearance(clip_id: str) -> ClipAppearance:
    if not await asyncio.to_thread(store.get_clip, clip_id):
        raise HTTPException(status_code=404, detail="Corte não encontrado.")
    appearance = await asyncio.to_thread(store.get_clip_appearance, clip_id)
    return ClipAppearance(
        caption_scale=appearance.caption_scale,
        captions_enabled=appearance.captions_enabled,
        overlay_text=appearance.overlay_text,
        overlay_position=appearance.overlay_position,
        watermark_position=appearance.watermark_position,
        has_watermark=bool(appearance.watermark_png),
        overlay_style=appearance.overlay_style,
        overlay_opacity=appearance.overlay_opacity,
        watermark_opacity=appearance.watermark_opacity,
        overlay_scale=appearance.overlay_scale,
        watermark_scale=appearance.watermark_scale,
        overlay_xy=appearance.overlay_xy,
        watermark_xy=appearance.watermark_xy,
        caption_xy=appearance.caption_xy,
        caption_color=appearance.caption_color,
        overlay_color=appearance.overlay_color,
    )


@router.patch("/clips/{clip_id}/appearance", response_model=ClipAppearance)
async def patch_appearance(clip_id: str, payload: AppearancePatchIn) -> ClipAppearance:
    if not await asyncio.to_thread(store.get_clip, clip_id):
        raise HTTPException(status_code=404, detail="Corte não encontrado.")
    text = " ".join(payload.overlay_text.split()) if payload.overlay_text is not None else None
    if text and any(ord(char) < 32 for char in text):
        raise HTTPException(status_code=422, detail="O texto contém caracteres de controle.")
    if (payload.overlay_position == "custom" and payload.overlay_xy is None) or (
        payload.watermark_position == "custom" and payload.watermark_xy is None
    ):
        raise HTTPException(
            status_code=422, detail="Informe as coordenadas da posição personalizada."
        )
    if payload.overlay_style not in (None, "default"):
        try:
            captions_module.get_style(payload.overlay_style)
        except ValueError:
            raise HTTPException(
                status_code=422, detail="Escolha um estilo de texto disponível."
            ) from None
    await asyncio.to_thread(
        store.update_clip_appearance,
        clip_id,
        caption_scale=payload.caption_scale,
        overlay_text=text,
        captions_enabled=payload.captions_enabled,
        overlay_position=payload.overlay_position,
        watermark_position=payload.watermark_position,
        overlay_style=payload.overlay_style,
        overlay_opacity=payload.overlay_opacity,
        watermark_opacity=payload.watermark_opacity,
        overlay_scale=payload.overlay_scale,
        watermark_scale=payload.watermark_scale,
        overlay_xy=payload.overlay_xy,
        watermark_xy=payload.watermark_xy,
        overrides=payload.model_dump(
            include={"caption_xy", "caption_color", "overlay_color"}, exclude_unset=True
        ),
    )
    return await clip_appearance(clip_id)


def _watermark_png(raw: bytes) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
        if image.width * image.height > 12_000_000 or getattr(image, "is_animated", False):
            raise ValueError("Use uma imagem estática de até 12 megapixels.")
        image = ImageOps.exif_transpose(image).convert("RGBA")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        return encoded.getvalue()


@router.put("/clips/{clip_id}/watermark", response_model=ClipAppearance)
async def upload_watermark(clip_id: str, file: UploadFile = File(...)) -> ClipAppearance:
    from PIL import Image

    if not await asyncio.to_thread(store.get_clip, clip_id):
        raise HTTPException(status_code=404, detail="Corte não encontrado.")
    limit = 2 * 1024 * 1024
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(status_code=413, detail="A marca d’água deve ter até 2 MB.")
    try:
        png = await asyncio.to_thread(_watermark_png, raw)
    except (ValueError, OSError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=422,
            detail="Envie uma imagem PNG, JPEG ou WebP estática de até 12 megapixels.",
        ) from None
    await asyncio.to_thread(store.set_clip_watermark, clip_id, png)
    return await clip_appearance(clip_id)


@router.get("/clips/{clip_id}/watermark")
async def get_watermark(clip_id: str) -> Response:
    appearance = await asyncio.to_thread(store.get_clip_appearance, clip_id)
    png = appearance.watermark_png
    if not png:
        raise HTTPException(status_code=404, detail="Marca d’água não encontrada.")
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.delete("/clips/{clip_id}/watermark", response_model=ClipAppearance)
async def delete_watermark(clip_id: str) -> ClipAppearance:
    if not await asyncio.to_thread(store.get_clip, clip_id):
        raise HTTPException(status_code=404, detail="Corte não encontrado.")
    await asyncio.to_thread(store.set_clip_watermark, clip_id, None)
    return await clip_appearance(clip_id)


@router.post("/clips/{clip_id}/export", response_model=ExportOut, status_code=201)
async def export_clip(clip_id: str, payload: ExportRequestIn) -> ExportOut:
    """Render one clip and return its download link."""
    clip = await asyncio.to_thread(store.get_clip, clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found.")
    if clip.editorial_state in ("approved", "pending") and clip.status not in ("kept", "exported"):
        raise HTTPException(
            status_code=409, detail="Selecione Manter após revisar o corte para exportá-lo."
        )

    job = await asyncio.to_thread(store.get_job, clip.job_id)
    source = await asyncio.to_thread(store.get_source, job.source_id) if job else None
    if job is None or source is None:
        raise HTTPException(status_code=404, detail="The clip's source is missing.")

    try:
        style = captions_module.get_style(payload.style)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    appearance = await asyncio.to_thread(store.get_clip_appearance, clip_id)
    words = (
        [
            Word(text=w.text, start=w.start, end=w.end, speaker=w.speaker)
            for w in await clip_words(clip_id)
        ]
        if appearance.captions_enabled
        else []
    )

    settings = load_settings()
    settings.export.write_srt = payload.write_srt and appearance.captions_enabled

    workspace = JobWorkspace(clip.job_id)
    if payload.framing == "full":
        crop_path = centre_crop(source.width or 1920, source.height or 1080, clip.duration_s)
        for segment in crop_path.segments:
            segment.fit = True
    else:
        async with _framing_slots:
            crop_path = await asyncio.to_thread(
                _crop_path_for, workspace, clip, source, payload.ratio
            )

    export_id = new_id()
    destination = (
        paths.exports_dir()
        / clip.job_id
        / export_id
        / export_module.output_filename(clip.title or f"clip-{clip.rank}", payload.ratio)
    )

    request = export_module.ExportRequest(
        source=Path(source.path),
        destination=destination,
        start_s=clip.start_s,
        end_s=clip.end_s,
        crop_path=crop_path,
        words=words,
        style=style,
        ratio=payload.ratio,
        title=clip.title,
        burn_captions=appearance.captions_enabled,
        caption_scale=appearance.caption_scale,
        overlay_text=appearance.overlay_text,
        overlay_position=appearance.overlay_position,
        watermark_png=appearance.watermark_png,
        watermark_position=appearance.watermark_position,
        overlay_style=appearance.overlay_style,
        overlay_opacity=appearance.overlay_opacity,
        watermark_opacity=appearance.watermark_opacity,
        overlay_scale=appearance.overlay_scale,
        watermark_scale=appearance.watermark_scale,
        overlay_xy=appearance.overlay_xy,
        watermark_xy=appearance.watermark_xy,
        caption_xy=appearance.caption_xy,
        caption_color=appearance.caption_color,
        overlay_color=appearance.overlay_color,
    )

    try:
        await asyncio.to_thread(
            export_module.export_clip,
            request,
            work_dir=workspace.captions_dir / export_id,
            settings=settings.export,
        )
    except export_module.ExportError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    record = Export(
        id=export_id,
        clip_id=clip_id,
        path=str(destination),
        ratio=payload.ratio,
        style=style.key,
        size_bytes=destination.stat().st_size,
    )
    await asyncio.to_thread(store.create_export, record)
    await asyncio.to_thread(store.update_clip, clip_id, status="exported")

    return ExportOut.of(record)


@router.get("/exports/{export_id}/download")
async def download_export(export_id: str) -> FileResponse:
    record = await asyncio.to_thread(store.get_export, export_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Export not found.")

    path = Path(record.path)
    if not path.exists():
        raise HTTPException(status_code=410, detail="The exported file has been moved or deleted.")

    return FileResponse(path, media_type="video/mp4", filename=path.name)


def _job_archive(job_id: str) -> Path:
    files = {}
    for record in store.job_exports(job_id):
        path = Path(record.path)
        if path.is_file():
            files.setdefault(record.clip_id, path)
    if not files:
        raise HTTPException(status_code=404, detail="Este job ainda não tem vídeos exportados.")
    with tempfile.NamedTemporaryFile(
        dir=paths.exports_dir(), suffix=".zip", delete=False
    ) as temporary:
        archive = Path(temporary.name)
    try:
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as output:
            for index, path in enumerate(files.values(), 1):
                output.write(path, f"{index:03d}-{path.name}")
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return archive


@router.get("/jobs/{job_id}/exports.zip")
async def download_job_exports(job_id: str) -> FileResponse:
    try:
        archive = await asyncio.to_thread(_job_archive, job_id)
    except OSError:
        log.exception("Could not create export archive for job %s", job_id)
        raise HTTPException(
            status_code=507, detail="Não foi possível preparar o ZIP no armazenamento."
        ) from None
    return FileResponse(
        archive,
        media_type="application/zip",
        filename=f"autoclip-{job_id}.zip",
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )


@router.get("/jobs/{job_id}/media")
async def job_media(
    job_id: str,
    compatible: bool = False,
    preview_start: int | None = None,
    preview_end: int | None = None,
) -> FileResponse:
    """Serve the source video, so the review player can scrub the original.

    Range requests are handled by FileResponse, which is what makes seeking in
    the preview player usable on a long source.
    """
    job = await asyncio.to_thread(store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    source = await asyncio.to_thread(store.get_source, job.source_id)
    if source is None or not Path(source.path).exists():
        raise HTTPException(status_code=404, detail="Source media not found.")

    path = Path(source.path)
    window = None
    if preview_start is not None or preview_end is not None:
        if (
            not compatible
            or not source.has_video
            or preview_start is None
            or preview_end is None
            or preview_start < 0
            or not 0 < preview_end - preview_start <= 300
            or (source.duration_s and preview_start >= source.duration_s)
        ):
            raise HTTPException(status_code=422, detail="Intervalo de prévia inválido.")
        window = (preview_start, preview_end)
    if compatible and source.has_video:
        try:
            path = await asyncio.to_thread(
                preview.browser_media, path, paths.work_dir() / "previews", window=window
            )
        except (OSError, ffmpeg.FFmpegError):
            log.exception("Could not prepare preview for job %s", job_id)
            raise HTTPException(
                status_code=503, detail="Não foi possível preparar a prévia do vídeo."
            ) from None
    return FileResponse(path)


@router.get("/caption-styles", response_model=list[CaptionStyleOut])
async def caption_styles() -> list[CaptionStyleOut]:
    """Style presets, with enough detail for the UI to approximate them in CSS."""
    return [
        CaptionStyleOut(
            key=style.key,
            label=style.label,
            description=style.description,
            preview={
                "font": style.font,
                "primary": style.primary,
                "accent": style.accent,
                "outline": style.outline,
                "outlineWidth": style.outline_width,
                "allCaps": style.all_caps,
                "sizeRatio": style.size_ratio,
                "marginRatio": style.margin_v_ratio,
                "boxed": style.boxed,
                "boxColour": style.box_colour,
                "boxOpacity": 1 - style.box_alpha / 255,
                "animation": style.animation,
                "maxWords": style.max_words,
            },
        )
        for style in captions_module.PRESETS.values()
    ]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _load_transcript(job_id: str, *, allow_missing: bool = False) -> Transcript:
    workspace = JobWorkspace(job_id)
    if not workspace.transcript.exists():
        if allow_missing:
            return Transcript()
        raise HTTPException(status_code=404, detail="This job has no transcript yet.")
    return Transcript.load(workspace.transcript)


def _crop_path_for(workspace: JobWorkspace, clip, source, ratio: str) -> CropPath:
    """Reuse the job's cached crop path, falling back to a centre crop.

    A re-export at a different ratio can't reuse a path computed for the
    original one, so the geometry is recomputed rather than stretched.
    """
    cached = workspace.crop_path(clip.id)
    if not clip.user_trimmed and ratio == "9:16" and cached.exists():
        stored = CropPath.load(cached)
        if stored.facecam_checked or clip.editorial_state == "legacy":
            return stored

    aspect = {"9:16": (9, 16), "1:1": (1, 1), "16:9": (16, 9)}[ratio]
    if source.has_video and clip.editorial_state in ("approved", "pending"):
        media = Path(source.path)
        stat = media.stat()
        fingerprint = (
            f"v1:{clip.start_s!r}:{clip.end_s!r}:{ratio}:{stat.st_size}:{stat.st_mtime_ns}"
        )
        key = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
        specific = cached.with_name(f"{clip.id}-{key}.json")
        if specific.is_file():
            try:
                return CropPath.load(specific)
            except (OSError, ValueError, KeyError):
                log.warning("Invalid framing cache for clip %s", clip.id)
        crop = build_crop_path(
            media,
            start_s=clip.start_s,
            end_s=clip.end_s,
            transcript=_load_transcript(clip.job_id, allow_missing=clip.manually_created),
            config=ReframeConfig(aspect_w=aspect[0], aspect_h=aspect[1]),
        )
        crop.facecam_checked = True
        specific.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=specific.parent, suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            crop.save(temporary)
            temporary.replace(specific)
        finally:
            temporary.unlink(missing_ok=True)
        return crop
    return centre_crop(
        source.width or 1920,
        source.height or 1080,
        clip.end_s - clip.start_s,
        aspect_w=aspect[0],
        aspect_h=aspect[1],
    )
