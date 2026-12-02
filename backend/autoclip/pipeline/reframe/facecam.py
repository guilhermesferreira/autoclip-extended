"""Recognise a stable webcam-size face in a corner of a landscape source."""

from statistics import median

from .croppath import Facecam
from .faces import FaceObservation
from .tracker import build_tracks


def corner_facecam(
    observations: list[FaceObservation], width: int, height: int, duration: float
) -> Facecam | None:
    tracks = build_tracks(observations, max_gap_s=2.2)
    stable = []
    for track in tracks:
        faces = track.observations
        if len(faces) < max(4, duration * 0.43):
            continue
        xs, ys = [f.cx for f in faces], [f.cy for f in faces]
        x, y = median(xs), median(ys)
        fw, fh = median(f.width for f in faces), median(f.height for f in faces)
        if (
            fw < width * 0.025
            or fw > width * 0.18
            or 0.26 * width < x < 0.74 * width
            or 0.27 * height < y < 0.73 * height
            or max(xs) - min(xs) > width * 0.075
            or max(ys) - min(ys) > height * 0.11
        ):
            continue
        stable.append((faces, x, y, fw, fh))
    if not stable:
        return None
    _, x, y, fw, fh = max(stable, key=lambda item: len(item[0]))
    # Give the face room for head movement. Keep a 4:3 tile so browser and
    # FFmpeg show the same region.
    tile_w = max(
        4, min(int(max(fw * 2.8, fh * 1.9 * 4 / 3)), int(width * 0.30), int(height * 0.41 * 4 / 3))
    )
    tile_w -= tile_w % 4
    tile_h = tile_w * 3 // 4
    left = int(max(0, min(x - tile_w / 2, width - tile_w)))
    top = int(max(0, min(y - tile_h * 0.44, height - tile_h)))
    return Facecam(left - left % 2, top - top % 2, tile_w, tile_h - tile_h % 2)
