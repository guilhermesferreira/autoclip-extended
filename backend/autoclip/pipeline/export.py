"""Export stage — crop path plus captions plus audio normalisation to an MP4.

The whole render is a single ffmpeg pass. Per-shot crop segments are trimmed out
of the source, cropped independently, scaled to a common output size, and
concatenated in the filtergraph — which is what allows a wide two-shot and a
tight single to sit in one clip without a mid-stream frame-size change.
"""

from __future__ import annotations

import logging
import re
import shutil
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import ExportSettings
from ..system import report
from . import captions as captions_module
from . import ffmpeg
from .captions import CaptionStyle
from .reframe.croppath import CropPath, segment_crop_filter
from .transcript import Word

log = logging.getLogger(__name__)

#: Output dimensions per aspect ratio. 1080-wide is the platform sweet spot:
#: high enough to avoid re-encode mush, low enough to upload quickly.
RATIOS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}

#: Loudness targets. -14 LUFS integrated with -1.5 dBTP is what every major
#: platform normalises toward, so hitting it ourselves avoids their processing.
LOUDNESS_TRUE_PEAK = -1.5
LOUDNESS_RANGE = 11.0

AUDIO_BITRATE = "192k"
AUDIO_SAMPLE_RATE = 48_000


class ExportError(RuntimeError):
    """Rendering a clip failed."""


@dataclass
class ExportRequest:
    source: Path
    destination: Path
    start_s: float
    end_s: float
    crop_path: CropPath
    words: list[Word]
    style: CaptionStyle
    ratio: str = "9:16"
    burn_captions: bool = True
    title: str = ""
    caption_scale: int = 100
    overlay_text: str = ""
    overlay_position: str = "default"
    overlay_style: str = "default"
    overlay_opacity: int = 100
    overlay_scale: int = 100
    watermark_png: bytes | None = None
    watermark_position: str = "bottom-right"
    watermark_opacity: int = 100
    watermark_scale: int = 100
    overlay_xy: tuple[int, int] | None = None
    watermark_xy: tuple[int, int] | None = None
    caption_xy: tuple[int, int] | None = None
    caption_color: str | None = None
    overlay_color: str | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def ratio_dimensions(ratio: str) -> tuple[int, int]:
    if ratio not in RATIOS:
        raise ExportError(f"Unknown ratio {ratio!r}. Available: {', '.join(RATIOS)}")
    return RATIOS[ratio]


def slugify_title(title: str, *, max_length: int = 50) -> str:
    """Filename-safe slug for a clip title."""
    slug = re.sub(r"[^\w\s-]", "", title, flags=re.UNICODE).strip().lower()
    slug = re.sub(r"[\s_-]+", "-", slug).strip("-")
    return slug[:max_length] or "clip"


def output_filename(title: str, ratio: str) -> str:
    return f"{slugify_title(title)}_{ratio.replace(':', 'x')}.mp4"


# --------------------------------------------------------------------------
# Filtergraph construction
# --------------------------------------------------------------------------


def _layer_coordinates(
    position: str,
    width: str,
    height: str,
    layer_w: str,
    layer_h: str,
    margin: float,
    xy: tuple[int, int] | None = None,
) -> tuple[str, str]:
    if position == "custom":
        # The coordinates measure how far the object can move inside the frame.
        x, y = xy if xy is not None else (5000, 5000)
        return f"({width}-{layer_w})*{x}/10000", f"({height}-{layer_h})*{y}/10000"
    vertical, horizontal = position.split("-", 1)
    x = {
        "left": f"{width}*{margin}",
        "center": f"({width}-{layer_w})/2",
        "right": f"{width}-{layer_w}-{width}*{margin}",
    }[horizontal]
    y = {
        "top": f"{height}*{margin}",
        "middle": f"({height}-{layer_h})/2",
        "bottom": f"{height}-{layer_h}-{height}*{margin}",
    }[vertical]
    return x, y


def _overlay_preset(request: ExportRequest) -> CaptionStyle | None:
    return (
        None
        if request.overlay_style == "default"
        else captions_module.get_style(request.overlay_style)
    )


def _overlay_font_size(request: ExportRequest) -> int:
    width, height = ratio_dimensions(request.ratio)
    style = _overlay_preset(request)
    base = height * 0.029 if style is None else min(height * style.size_ratio, width * 0.095)
    return max(1, round(base * request.overlay_scale / 100))


def build_video_filtergraph(
    request: ExportRequest,
    *,
    subtitle_name: str | None,
    fonts_name: str = "fonts",
) -> str:
    """Build the ``-filter_complex`` video chain for one clip."""
    out_w, out_h = ratio_dimensions(request.ratio)
    segments = request.crop_path.segments
    if not segments:
        raise ExportError("The crop path has no segments.")

    parts: list[str] = []
    labels: list[str] = []

    for index, segment in enumerate(segments):
        label = f"v{index}"
        labels.append(f"[{label}]")

        if len(segments) == 1:
            # No trim needed; the input is already seeked to the clip.
            source_label = "[0:v]"
            prefix = ""
        else:
            source_label = f"[s{index}]"
            prefix = (
                f"[0:v]trim=start={segment.start_s:.4f}:end={segment.end_s:.4f},"
                f"setpts=PTS-STARTPTS{source_label}"
            )
            parts.append(prefix)

        if segment.fit:
            parts.extend(_fit_chain(source_label, index, out_w, out_h))
            continue

        if segment.facecam:
            face = segment.facecam
            face_w = (round(out_w * 0.36) // 8) * 8
            face_h = face_w * 3 // 4
            parts.extend(
                [
                    f"{source_label}split=2[game{index}][cam{index}]",
                    f"[game{index}]{segment_crop_filter(segment)},scale={out_w}:{out_h}:flags=lanczos,setsar=1[g{index}]",
                    f"[cam{index}]crop={face.width}:{face.height}:{face.x}:{face.y},"
                    f"scale={face_w}:{face_h}:flags=lanczos,setsar=1[f{index}]",
                    f"[g{index}][f{index}]overlay=W-w-W*0.04:H*0.04,format=yuv420p[v{index}]",
                ]
            )
            continue

        chain = [segment_crop_filter(segment)]
        if segment.zoom > 0:
            chain.append(_zoom_filter(segment.zoom, out_w, out_h))
        chain.append(f"scale={out_w}:{out_h}:flags=lanczos")
        chain.append("setsar=1,format=yuv420p")

        parts.append(f"{source_label}{','.join(chain)}[{label}]")

    if len(segments) == 1:
        current = "[v0]"
    else:
        parts.append(f"{''.join(labels)}concat=n={len(segments)}:v=1:a=0[vcat]")
        current = "[vcat]"

    if request.burn_captions and subtitle_name is not None:
        # Bare relative names — ffmpeg runs with its cwd set to the render
        # workspace, so there is nothing here that needs escaping.
        parts.append(f"{current}ass=filename={subtitle_name}:fontsdir={fonts_name}[captioned]")
        current = "[captioned]"

    if request.overlay_text and request.overlay_opacity:
        if request.overlay_position == "default":
            x, y = "(w-tw)/2", "h*.46" if request.ratio == "16:9" else "h*.38"
        else:
            x, y = _layer_coordinates(
                request.overlay_position, "w", "h", "tw", "th", 0.05, request.overlay_xy
            )
        style = _overlay_preset(request)
        opacity = request.overlay_opacity / 100
        font = "fontfile=overlay-font.ttf" if style and style.font_path.is_file() else "font=Sans"
        fill = request.overlay_color or (
            ((style.accent or style.primary) if style.animation == "karaoke" else style.primary)
            if style
            else "#FFFFFF"
        )
        border = style.outline if style else "#000000"
        border_width = (
            style.outline_width * out_h / captions_module.REFERENCE_HEIGHT if style else 2
        )
        border_width = round(border_width * request.overlay_scale / 100)
        line_spacing = max(1, round(6 * request.overlay_scale / 100))
        box = ""
        if style and style.boxed:
            background_opacity = opacity * (1 - style.box_alpha / 255)
            box = (
                f":box=1:boxcolor=0x{style.box_colour[1:]}@{background_opacity:.4f}"
                f":boxborderw={line_spacing}"
            )
        parts.append(
            f"{current}drawtext=textfile=overlay.txt:expansion=none:{font}:fontcolor=0x{fill[1:]}@{opacity}:"
            f"fontsize={_overlay_font_size(request)}:borderw={border_width}:bordercolor=0x{border[1:]}@{opacity}:"
            f"line_spacing={line_spacing}:x={x}:y={y}{box}[withtext]"
        )
        current = "[withtext]"

    if request.watermark_png and request.watermark_opacity:
        alpha = (
            f",colorchannelmixer=aa={request.watermark_opacity / 100}"
            if request.watermark_opacity < 100
            else ""
        )
        logo_w = max(1, round(out_w * 0.18 * request.watermark_scale / 100))
        logo_h = max(1, round(out_h * 0.12 * request.watermark_scale / 100))
        parts.append(
            f"[1:v]format=rgba,scale={logo_w}:{logo_h}:"
            f"force_original_aspect_ratio=decrease,setsar=1{alpha}[logo]"
        )
        x, y = _layer_coordinates(
            request.watermark_position,
            "main_w",
            "main_h",
            "overlay_w",
            "overlay_h",
            0.04,
            request.watermark_xy,
        )
        parts.append(f"{current}[logo]overlay={x}:{y}:eof_action=repeat[branded]")
        current = "[branded]"
    parts.append(f"{current}null[vout]")

    return ";".join(parts)


def _fit_chain(source_label: str, index: int, out_w: int, out_h: int) -> list[str]:
    """Fit the whole frame into the output over a blurred copy of itself.

    Used when the subjects are spread wider than any crop can hold. Plain black
    bars would be honest but look cheap on a phone; a blurred fill is what
    viewers are used to seeing and keeps the frame full-bleed.
    """
    return [
        f"{source_label}split=2[fitbg{index}][fitfg{index}]",
        (
            f"[fitbg{index}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=24:2[bg{index}]"
        ),
        (
            f"[fitfg{index}]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:"
            f"flags=lanczos[fg{index}]"
        ),
        (f"[bg{index}][fg{index}]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[v{index}]"),
    ]


def _zoom_filter(zoom: float, out_w: int, out_h: int) -> str:
    """A slow push-in over the segment.

    Uses ``zoompan``, which is the only filter that can change apparent scale
    while holding a fixed output size. Off by default — at very small
    increments it can step visibly, and a locked frame beats a stuttering one.
    """
    end_zoom = 1.0 + zoom
    return f"zoompan=z='min(zoom+{zoom / 240:.6f},{end_zoom:.4f})':d=1:s={out_w}x{out_h}:fps=30"


def build_audio_filtergraph(settings: ExportSettings) -> str:
    return f"loudnorm=I={settings.loudness_lufs}:TP={LOUDNESS_TRUE_PEAK}:LRA={LOUDNESS_RANGE}"


def encoder_args(settings: ExportSettings) -> list[str]:
    """Pick the video encoder and its quality settings.

    NVENC is materially faster where available. Its quality knob is ``-cq``
    rather than ``-crf``, and the two scales are close enough that reusing the
    configured value keeps output consistent between machines.
    """
    if settings.prefer_hardware_encoder and report().ffmpeg.nvenc_works:
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-rc",
            "vbr",
            "-cq",
            str(settings.crf),
            "-b:v",
            "0",
            "-profile:v",
            "high",
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(settings.crf),
        "-profile:v",
        "high",
    ]


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def export_clip(
    request: ExportRequest,
    *,
    work_dir: Path,
    settings: ExportSettings | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Render one clip to an MP4 and return the output path.

    Preconditions:
        request.source exists; request.crop_path segments span the clip duration
        in clip-relative seconds.
    """
    settings = settings or ExportSettings()
    out_w, out_h = ratio_dimensions(request.ratio)

    # Each clip renders in its own workspace so concurrent exports can't collide
    # on the shared `captions.ass` name that the relative-path scheme requires.
    workspace = work_dir / request.destination.stem
    workspace.mkdir(parents=True, exist_ok=True)

    subtitle_name: str | None = None
    fonts_name = "fonts"
    render_cwd: Path | None = None

    if request.burn_captions and request.words:
        scaled_style = replace(
            request.style,
            size_ratio=request.style.size_ratio * request.caption_scale / 100,
            primary=request.caption_color or request.style.primary,
        )
        ass_path = captions_module.write_ass(
            workspace / "captions.ass",
            request.words,
            scaled_style,
            width=out_w,
            height=out_h,
            position=request.caption_xy,
            time_offset_s=request.start_s,
            clip_end_s=request.end_s,
        )
        render_cwd, subtitle_name, fonts_name = ffmpeg.relative_filter_workspace(
            ass_path, captions_module.FONT_DIR
        )

    if request.overlay_text and request.overlay_opacity:
        preset = _overlay_preset(request)
        text = request.overlay_text.upper() if preset and preset.all_caps else request.overlay_text
        if preset:
            line_length = max(4, int(out_w * 0.90 / (_overlay_font_size(request) * 0.8)))
            if preset.font_path.is_file():
                shutil.copyfile(preset.font_path, workspace / "overlay-font.ttf")
        else:
            line_length = round(
                (48 if request.ratio == "16:9" else 34) * 100 / request.overlay_scale
            )
        (workspace / "overlay.txt").write_text(
            textwrap.fill(text, width=line_length), encoding="utf-8"
        )
        render_cwd = workspace
    logo_path = workspace / "watermark.png"
    if request.watermark_png and request.watermark_opacity:
        logo_path.write_bytes(request.watermark_png)

    filtergraph = build_video_filtergraph(
        request, subtitle_name=subtitle_name, fonts_name=fonts_name
    )

    request.destination.parent.mkdir(parents=True, exist_ok=True)

    # Input and output paths are ordinary argv arguments, so they stay absolute
    # and need no escaping regardless of the working directory.
    args = [
        # Seeking before -i decodes from the nearest keyframe and is far faster
        # than an output-side seek; modern ffmpeg keeps it frame-accurate.
        "-ss",
        f"{request.start_s:.4f}",
        "-t",
        f"{request.duration_s:.4f}",
        "-i",
        str(request.source),
        *(
            ["-i", str(logo_path.resolve())]
            if request.watermark_png and request.watermark_opacity
            else []
        ),
        "-filter_complex",
        filtergraph,
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        "-af",
        build_audio_filtergraph(settings),
        *encoder_args(settings),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        AUDIO_BITRATE,
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-movflags",
        "+faststart",
        *(["-metadata", f"title={request.title}"] if request.title else []),
        str(request.destination),
    ]

    try:
        ffmpeg.run(
            args,
            total_duration_s=request.duration_s,
            on_progress=on_progress,
            cancelled=cancelled,
            cwd=render_cwd,
        )
    except ffmpeg.FFmpegError as exc:
        raise ExportError(f"Could not render {request.destination.name}.\n{exc}") from exc

    if not request.destination.exists() or request.destination.stat().st_size == 0:
        raise ExportError(f"ffmpeg reported success but {request.destination.name} is empty.")

    if settings.write_srt and request.words:
        captions_module.write_srt(
            request.destination.with_suffix(".srt"),
            request.words,
            time_offset_s=request.start_s,
            clip_end_s=request.end_s,
        )

    log.info(
        "Exported %s (%.1fs, %s)",
        request.destination.name,
        request.duration_s,
        request.ratio,
    )
    return request.destination
