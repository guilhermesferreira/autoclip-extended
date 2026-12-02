"""Sample a small number of frames for clips that need visual context."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import subprocess
from dataclasses import replace
from pathlib import Path

from ..providers.base import DetectionConfig, LLMProvider, ProviderError, extract_json_object
from . import ffmpeg, frame_cache
from .reframe.croppath import Facecam

log = logging.getLogger(__name__)


def _sample(source: Path, start_s: float, end_s: float, camera: Facecam | None) -> tuple[str, int]:
    import cv2
    import numpy as np

    cell_w, cell_h = 576, 324
    sheet = np.zeros((cell_h * 2, cell_w * 2, 3), dtype=np.uint8)
    original = ffmpeg.probe(source) if camera else None
    gamma = np.array([round(255 * (i / 255) ** (1 / 1.28)) for i in range(256)], dtype=np.uint8)
    count = 0
    for second in frame_cache.frame_times(start_s, end_s):
        try:
            frame = cv2.imread(str(frame_cache.get_frame(source, second)), cv2.IMREAD_COLOR)
        except (OSError, ffmpeg.FFmpegError, subprocess.TimeoutExpired):
            continue
        if frame is None:
            continue
        height, width = frame.shape[:2]
        if camera and original and original.width and original.height:
            sx, sy = width / original.width, height / original.height
            x0 = round(max(0, camera.x - camera.width) * sx)
            y0 = round(max(0, camera.y - camera.height) * sy)
            x1 = round((camera.x + camera.width * 2) * sx)
            y1 = round((camera.y + camera.height * 2) * sy)
            frame[y0:y1, x0:x1] = 0
        frame = cv2.LUT(frame, gamma)
        scale = min(cell_w / width, cell_h / height)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        x, y = (count % 2) * cell_w, (count // 2) * cell_h
        left, top = x + (cell_w - width) // 2, y + (cell_h - height) // 2
        sheet[top : top + height, left : left + width] = frame
        cv2.rectangle(sheet, (x + 5, y + 5), (x + 30, y + 26), (0, 0, 0), -1)
        cv2.putText(
            sheet,
            str(count + 1),
            (x + 10, y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        count += 1
    ok, buffer = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 81])
    if not ok:
        return "", 0
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"), count


async def describe(
    source: Path,
    start_s: float,
    end_s: float,
    cache: Path,
    provider: LLMProvider,
    config: DetectionConfig,
    *,
    camera: Facecam | None = None,
    speech: list[str] | None = None,
) -> str:
    if type(provider).describe_frames is LLMProvider.describe_frames:
        return ""
    try:
        stat = source.stat()
        utterance = " ".join(speech or [])[:1600]
        signature = (
            f"v7:{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{start_s:.3f}:{end_s:.3f}"
            f":{provider.model}:{camera}:{utterance}"
        )
        location = cache / (hashlib.sha256(signature.encode()).hexdigest() + ".json")
        if location.exists():
            return json.loads(location.read_text(encoding="utf-8"))["scene"]
        storyboard, count = await asyncio.to_thread(_sample, source, start_s, end_s, camera)
        if count < 2:
            return ""
        phase = replace(config, phase="visual_context")
        data = extract_json_object(
            await provider.describe_frames([storyboard], phase, speech=utterance)
        )
        scene = data.get("scene")
        references = data.get("frames")
        if (
            not isinstance(scene, str)
            or not 16 <= len(scene.strip()) <= 450
            or not isinstance(references, list)
            or any(type(ref) is not int or not 1 <= ref <= count for ref in references)
            or not references
        ):
            return ""
        material = scene.strip()
        reaction, quote = data.get("reaction"), data.get("quote")
        if (
            isinstance(reaction, str)
            and 12 <= len(reaction.strip()) <= 300
            and isinstance(quote, str)
            and speech
        ):
            from .highlights import _literal_quote

            if anchored := _literal_quote(speech, quote):
                material += (
                    f" Relação da fala com a cena: {reaction.strip()} Fala registrada: {anchored}"
                )
        if utterance:
            material += f" Transcrição automática da fala, com nomes incertos: {utterance}"
        cache.mkdir(parents=True, exist_ok=True)
        location.write_text(
            json.dumps({"scene": material, "frames": references}, ensure_ascii=False),
            encoding="utf-8",
        )
        log.info("Scene context job=%s start=%.2f frames=%s", config.job_id, start_s, references)
        return material
    except (
        ImportError,
        OSError,
        TimeoutError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        ProviderError,
    ) as exc:
        log.info(
            "Scene context unavailable job=%s start=%.2f reason=%s",
            config.job_id,
            start_s,
            getattr(exc, "code", type(exc).__name__),
        )
        return ""
