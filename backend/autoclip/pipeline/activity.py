"""Measure motion and audio dynamics without attempting to recognize events."""

from __future__ import annotations

import array
import json
import logging
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

log = logging.getLogger(__name__)
FPS = 2


@dataclass(frozen=True)
class Activity:
    t: float
    motion: float
    audio_change: float


def scan(source: Path, audio: Path, cache: Path, *, video: bool) -> list[Activity]:
    """Cache measurements with the exact inputs that produced them."""
    signatures = [
        [str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
        for path in (source, audio)
    ]
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data["inputs"] == signatures and data["version"] in (2, 3):
                return [Activity(**value) for value in data["activity"]]
        except (ValueError, KeyError, TypeError):
            pass

    energies = _audio_energy(audio)
    values = []
    for i, level in enumerate(energies):
        prior = energies[max(0, i - 10) : i]
        # Relative energy can indicate a change, but cannot identify a voice.
        change = max(0.0, level - median(prior)) if prior else 0.0
        values.append(Activity(i / FPS, 0.0, round(change, 4)))
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"version": 3, "inputs": signatures, "activity": [asdict(value) for value in values]}
        ),
        encoding="utf-8",
    )
    tmp.replace(cache)
    log.info("Activity audio_only video=%s frames_extracted=0 samples=%d", video, len(values))
    return values


def _audio_energy(audio: Path) -> list[float]:
    values = []
    with wave.open(str(audio), "rb") as reader:
        if reader.getsampwidth() != 2:
            return []
        chunk = reader.getframerate() // FPS
        while raw := reader.readframes(chunk):
            samples = array.array("h", raw)
            # Sparse samples are sufficient for half-second energy envelopes.
            selected = samples[::8]
            if selected:
                values.append(
                    (sum(value * value for value in selected) / len(selected)) ** 0.5 / 32768
                )
    return values


def visual_peaks(values: list[Activity]) -> list[Activity]:
    """Return sustained peaks spread across the timeline. Audio alone cannot nominate."""
    ranked = []
    for offset in range(0, len(values), 60 * FPS):
        group = values[offset : offset + 60 * FPS]
        peaks = []
        for i in range(2, len(group) - 2):
            local = median(point.motion for point in group[i - 2 : i + 3])
            if local >= 0.055:
                point = group[i]
                peaks.append(Activity(point.t, local, point.audio_change))
        if peaks:
            ranked.append(
                max(peaks, key=lambda point: point.motion + min(0.04, point.audio_change))
            )
    return ranked


def audio_peaks(values: list[Activity]) -> list[Activity]:
    """Propose positions for review without claiming a visual event."""
    peaks = []
    for offset in range(0, len(values), 60 * FPS):
        group = values[offset : offset + 60 * FPS]
        peak = max(group, key=lambda point: point.audio_change)
        if peak.audio_change >= 0.045:
            peaks.append(peak)
    return peaks
