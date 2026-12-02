"""Seek directly to frames shared by review thumbnails and editorial analysis."""

from __future__ import annotations

import hashlib
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from threading import Lock

from .. import paths
from . import ffmpeg

log = logging.getLogger(__name__)
_locks = [Lock() for _ in range(32)]


def frame_times(start_s: float, end_s: float) -> tuple[float, ...]:
    return tuple(
        round(start_s + ratio * (end_s - start_s), 3) for ratio in (0.14, 0.34, 0.56, 0.77)
    )


def get_frame(source: Path, second: float) -> Path:
    source = source.resolve()
    stat = source.stat()
    fingerprint = hashlib.sha256(f"{source}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
    cache = paths.work_dir() / ".frames" / fingerprint
    target = cache / f"{second:.3f}.jpg"
    with _locks[int(fingerprint[:8], 16) % len(_locks)]:
        if target.is_file() and target.stat().st_size:
            log.info("Editorial frame cache=hit second=%.3f", second)
            return target
        start = time.monotonic()
        command = [
            ffmpeg.ffmpeg_path(),
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-ss",
            f"{second:.3f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            "scale='min(iw,768)':-2",
            "-an",
            "-c:v",
            "mjpeg",
            "-q:v",
            "5",
            "-threads",
            "1",
            "-f",
            "image2pipe",
            "-",
        ]
        result = subprocess.run(command, capture_output=True, timeout=15, check=False)
        if result.returncode or not result.stdout:
            raise ffmpeg.FFmpegError("Não foi possível buscar o frame.", command=command)
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(result.stdout)
        try:
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        log.info(
            "Editorial frame cache=miss second=%.3f frames_extracted=1 seconds=%.3f",
            second,
            time.monotonic() - start,
        )
        return target
