"""Prepare a seekable browser copy when the source uses a less portable codec."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path
from threading import Lock

from . import ffmpeg

_encode_lock = Lock()


def browser_media(source: Path, cache: Path, *, window: tuple[int, int] | None = None) -> Path:
    """Ensure a compatible preview, optionally for a bounded source interval."""
    stat = source.stat()
    signature = f"{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    if window:
        signature += f":{window[0]}:{window[1]}"
    key = hashlib.sha256(signature.encode()).hexdigest()
    target = cache / f"{key}.mp4"
    if target.is_file():
        return target
    info = ffmpeg.probe(source)
    if not info.has_video or (not window and info.video_codec not in {"av1", "hevc"}):
        return source

    with _encode_lock:
        if target.is_file():
            return target
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".mp4", delete=False) as temp:
            staging = Path(temp.name)
        seek = ["-ss", str(window[0])] if window else []
        duration = ["-t", str(window[1] - window[0])] if window else []
        command = [
            ffmpeg.ffmpeg_path(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "4",
            *seek,
            "-i",
            str(source),
            *duration,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-filter_threads",
            "2",
            "-vf",
            "scale='min(iw,960)':'min(ih,960)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "4",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(staging),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=150 if window else None,
            )
            if result.returncode or not staging.stat().st_size:
                raise ffmpeg.FFmpegError(
                    "Não foi possível preparar a prévia.", command=command, stderr=result.stderr
                )
            staging.replace(target)
        except subprocess.TimeoutExpired as exc:
            raise ffmpeg.FFmpegError(
                "Tempo esgotado ao preparar a prévia.", command=command
            ) from exc
        finally:
            staging.unlink(missing_ok=True)
        return target
