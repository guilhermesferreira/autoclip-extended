"""End-to-end render tests against real ffmpeg.

These are the tests that catch what unit tests structurally cannot: a
filtergraph that parses but produces the wrong thing, a font libass can't
resolve, a path escaping bug that only appears on Windows, an encoder flag the
local build rejects. Marked ``slow`` — they shell out and encode video.
"""

from __future__ import annotations

import io
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from autoclip.config import ExportSettings
from autoclip.pipeline import captions, export, ffmpeg
from autoclip.pipeline.reframe.croppath import (
    CropKeyframe,
    CropPath,
    CropSegment,
    Strategy,
    centre_crop,
)
from autoclip.pipeline.transcript import Word

pytestmark = pytest.mark.slow

SOURCE_W, SOURCE_H = 1280, 720
SOURCE_DURATION = 10.0


@pytest.fixture(scope="module")
def source_video(tmp_path_factory) -> Path:
    """A synthetic 1280x720 test clip with a tone, generated once per session."""
    path = tmp_path_factory.mktemp("media") / "source.mp4"
    subprocess.run(
        [
            ffmpeg.ffmpeg_path(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={SOURCE_W}x{SOURCE_H}:rate=30:duration={SOURCE_DURATION}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={SOURCE_DURATION}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.fixture
def words() -> list[Word]:
    """Words spanning 2.0-7.0s of the source, matching the clip under test."""
    texts = [
        "this",
        "is",
        "a",
        "test",
        "of",
        "the",
        "caption",
        "rendering",
        "pipeline",
        "right",
        "now",
    ]
    step = 5.0 / len(texts)
    return [
        Word(text=text, start=2.0 + i * step, end=2.0 + i * step + step * 0.85)
        for i, text in enumerate(texts)
    ]


def make_request(source: Path, destination: Path, crop_path: CropPath, words, **kwargs):
    return export.ExportRequest(
        source=source,
        destination=destination,
        start_s=2.0,
        end_s=7.0,
        crop_path=crop_path,
        words=words,
        style=kwargs.pop("style", captions.get_style("bold_pop")),
        **kwargs,
    )


class TestSingleSegmentRender:
    @pytest.mark.parametrize(
        ("text_scale", "logo_scale", "font_size", "logo_width", "logo_height"),
        [
            (200, 50, 111, 97, 115),
            (10, 10, 6, 19, 23),
        ],
    )
    def test_overlay_and_logo_have_independent_sizes(
        self,
        tmp_path,
        text_scale,
        logo_scale,
        font_size,
        logo_width,
        logo_height,
    ) -> None:
        request = make_request(
            Path("source.mp4"),
            tmp_path / "out.mp4",
            centre_crop(SOURCE_W, SOURCE_H, 5),
            [],
            overlay_text="Gameplay",
            overlay_scale=text_scale,
            watermark_png=b"image",
            watermark_scale=logo_scale,
        )
        graph = export.build_video_filtergraph(request, subtitle_name=None)
        assert f"fontsize={font_size}:" in graph
        assert f"scale={logo_width}:{logo_height}:force_original_aspect_ratio=decrease" in graph

    def test_renders_a_vertical_clip(self, source_video, words, tmp_path) -> None:
        destination = tmp_path / "out.mp4"
        request = make_request(
            source_video, destination, centre_crop(SOURCE_W, SOURCE_H, 5.0), words
        )

        export.export_clip(request, work_dir=tmp_path / "work")

        assert destination.exists()
        info = ffmpeg.probe(destination)
        assert (info.width, info.height) == (1080, 1920)
        assert info.has_audio
        assert info.duration_s == pytest.approx(5.0, abs=0.35)

    def test_renders_custom_layer_positions(self, source_video, tmp_path) -> None:
        from PIL import Image

        logo = io.BytesIO()
        Image.new("RGBA", (140, 60), (235, 20, 195, 255)).save(logo, format="PNG")
        out = tmp_path / "custom.mp4"
        request = make_request(
            source_video,
            out,
            centre_crop(SOURCE_W, SOURCE_H, 2),
            [],
            burn_captions=False,
            overlay_text="CLIP",
            overlay_position="custom",
            overlay_xy=(7500, 2200),
            watermark_png=logo.getvalue(),
            watermark_position="custom",
            watermark_xy=(1400, 6500),
            watermark_scale=60,
        )
        request.end_s = 4.0
        graph = export.build_video_filtergraph(request, subtitle_name=None)
        assert "x=(w-tw)*7500/10000:y=(h-th)*2200/10000" in graph

        export.export_clip(request, work_dir=tmp_path / "work")
        frame = subprocess.check_output(
            [
                ffmpeg.ffmpeg_path(),
                "-v",
                "error",
                "-ss",
                "1",
                "-i",
                str(out),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-c:v",
                "png",
                "-",
            ]
        )
        with Image.open(io.BytesIO(frame)) as image:
            pixels = image.convert("RGB")
            # 117×50 logo, at approximately (135, 1215) in the output.
            for coordinate in ((140, 1220), (245, 1255)):
                r, g, b = pixels.getpixel(coordinate)
                assert r > 170 and g < 70 and b > 130
            r, g, b = pixels.getpixel((120, 1235))
            assert not (r > 170 and g < 70 and b > 130)

    def test_renders_custom_caption_anchor_and_independent_colors(
        self, source_video, tmp_path
    ) -> None:
        import pysubs2
        from PIL import Image

        out = tmp_path / "custom-colors.mp4"
        request = make_request(
            source_video,
            out,
            centre_crop(SOURCE_W, SOURCE_H, 2),
            [Word(text="Teste de cor.", start=2.0, end=3.5)],
            style=captions.get_style("clean_lower"),
            caption_xy=(4500, 3000),
            caption_color="#1CD45A",
            overlay_color="#E1218E",
            overlay_text="SHORT",
            overlay_position="bottom-right",
        )
        request.end_s = 4.0
        export.export_clip(request, work_dir=tmp_path / "work")
        ass = pysubs2.load(str(tmp_path / "work" / out.stem / "captions.ass"))
        assert ass.events[0].text.startswith(r"{\pos(486,576)}")
        assert ass.styles["AutoClip"].primarycolor == captions.hex_to_ass("#1CD45A")

        frame = subprocess.check_output(
            [
                ffmpeg.ffmpeg_path(),
                "-v",
                "error",
                "-ss",
                "0.5",
                "-i",
                str(out),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-c:v",
                "png",
                "-",
            ]
        )
        with Image.open(io.BytesIO(frame)) as image:
            caption_pixels = image.convert("RGB").crop((280, 460, 700, 577))
            overlay_pixels = image.convert("RGB").crop((740, 1690, 1029, 1835))
            assert (
                sum(
                    10 < r < 70 and 165 < g < 245 and 65 < b < 120
                    for r, g, b in caption_pixels.getdata()
                )
                > 100
            )
            assert (
                sum(
                    180 < r < 245 and 14 < g < 70 and 100 < b < 170
                    for r, g, b in overlay_pixels.getdata()
                )
                > 100
            )

    def test_watermark_text_and_larger_subtitles_render(
        self, source_video, words, tmp_path
    ) -> None:
        from PIL import Image

        logo = io.BytesIO()
        Image.new("RGBA", (140, 60), (235, 20, 195, 255)).save(logo, format="PNG")
        out = tmp_path / "out.mp4"
        request = make_request(
            source_video,
            out,
            centre_crop(SOURCE_W, SOURCE_H, 5.0),
            words,
            caption_scale=145,
            overlay_text="Ação: 100% {texto}",
            watermark_png=logo.getvalue(),
        )
        export.export_clip(request, work_dir=tmp_path / "work")
        import pysubs2

        subtitles = pysubs2.load(str(tmp_path / "work" / "out" / "captions.ass"))
        assert subtitles.styles["AutoClip"].fontsize == round(
            1920 * request.style.size_ratio * 1.45
        )
        for second in (1, 4):
            frame = subprocess.check_output(
                [
                    ffmpeg.ffmpeg_path(),
                    "-v",
                    "error",
                    "-ss",
                    str(second),
                    "-i",
                    str(out),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-c:v",
                    "png",
                    "-",
                ]
            )
            with Image.open(io.BytesIO(frame)) as image:
                r, g, b = image.convert("RGB").getpixel((1000, 1780))
                assert r > 170 and g < 70 and b > 130
        assert ffmpeg.probe(out).has_audio

    def test_moves_layers_with_captions_hidden(self, source_video, words, tmp_path) -> None:
        from PIL import Image

        logo = io.BytesIO()
        Image.new("RGBA", (140, 60), (235, 20, 195, 255)).save(logo, format="PNG")
        out = tmp_path / "out.mp4"
        request = make_request(
            source_video,
            out,
            centre_crop(SOURCE_W, SOURCE_H, 5),
            words,
            burn_captions=False,
            caption_scale=10,
            overlay_text="Ação ao vivo",
            overlay_position="bottom-center",
            watermark_png=logo.getvalue(),
            watermark_position="top-left",
        )
        export.export_clip(request, work_dir=tmp_path / "work")
        assert not (tmp_path / "work" / "out" / "captions.ass").exists()
        frame = subprocess.check_output(
            [
                ffmpeg.ffmpeg_path(),
                "-v",
                "error",
                "-ss",
                "4",
                "-i",
                str(out),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-c:v",
                "png",
                "-",
            ]
        )
        with Image.open(io.BytesIO(frame)) as image:
            r, g, b = image.convert("RGB").getpixel((110, 105))
            assert r > 170 and g < 70 and b > 130
        assert ffmpeg.probe(out).has_audio

    def test_text_style_and_watermark_have_independent_opacity(
        self, source_video, tmp_path
    ) -> None:
        from PIL import Image, ImageChops, ImageStat

        logo = io.BytesIO()
        Image.new("RGBA", (140, 60), (235, 20, 195, 255)).save(logo, format="PNG")
        base = make_request(
            source_video,
            tmp_path / "base.mp4",
            centre_crop(SOURCE_W, SOURCE_H, 2),
            [],
            overlay_text="Ação ao vivo",
            overlay_style="boxed",
            overlay_position="top-center",
            watermark_png=logo.getvalue(),
        )
        frames = []
        for name, text, mark in (("base", 0, 0), ("opaque", 100, 100), ("faded", 25, 70)):
            request = replace(
                base,
                destination=tmp_path / f"{name}.mp4",
                overlay_opacity=text,
                watermark_opacity=mark,
                end_s=4.0,
            )
            export.export_clip(request, work_dir=tmp_path / "work")
            image = subprocess.check_output(
                [
                    ffmpeg.ffmpeg_path(),
                    "-v",
                    "error",
                    "-ss",
                    "1",
                    "-i",
                    str(request.destination),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-c:v",
                    "png",
                    "-",
                ]
            )
            with Image.open(io.BytesIO(image)) as frame:
                frames.append(frame.convert("RGB"))

        def difference(frame, region):
            diff = ImageChops.difference(frames[0].crop(region), frame.crop(region))
            return sum(ImageStat.Stat(diff).mean)

        for region, expected in (((120, 88, 960, 280), 0.25), ((860, 1745, 1035, 1845), 0.70)):
            opaque = difference(frames[1], region)
            assert opaque > 5
            assert difference(frames[2], region) / opaque == pytest.approx(expected, abs=0.17)
        assert (tmp_path / "work" / "faded" / "overlay.txt").read_text(
            encoding="utf-8"
        ) == "AÇÃO AO VIVO"

    @pytest.mark.parametrize("ratio", ["9:16", "1:1", "16:9"])
    def test_every_ratio_renders(self, source_video, words, tmp_path, ratio: str) -> None:
        destination = tmp_path / f"out_{ratio.replace(':', 'x')}.mp4"
        aspect = tuple(int(part) for part in ratio.split(":"))
        crop_path = centre_crop(SOURCE_W, SOURCE_H, 5.0, aspect_w=aspect[0], aspect_h=aspect[1])

        export.export_clip(
            make_request(source_video, destination, crop_path, words, ratio=ratio),
            work_dir=tmp_path / "work",
        )

        info = ffmpeg.probe(destination)
        assert (info.width, info.height) == export.ratio_dimensions(ratio)

    @pytest.mark.parametrize("style_key", list(captions.PRESETS))
    def test_every_caption_style_burns_in(
        self, source_video, words, tmp_path, style_key: str
    ) -> None:
        # A style whose font libass can't resolve still "succeeds" but renders
        # in a substituted face, so this checks the render completes for each.
        destination = tmp_path / f"out_{style_key}.mp4"
        request = make_request(
            source_video,
            destination,
            centre_crop(SOURCE_W, SOURCE_H, 5.0),
            words,
            style=captions.get_style(style_key),
        )

        export.export_clip(request, work_dir=tmp_path / "work")

        assert destination.stat().st_size > 1000

    def test_captions_visibly_change_the_output(self, source_video, words, tmp_path) -> None:
        """Burned captions must actually alter the pixels.

        Without this, a silently-failing `ass` filter would leave every other
        assertion passing while shipping clips with no captions on them.
        """
        with_captions = tmp_path / "with.mp4"
        without_captions = tmp_path / "without.mp4"

        export.export_clip(
            make_request(source_video, with_captions, centre_crop(SOURCE_W, SOURCE_H, 5.0), words),
            work_dir=tmp_path / "work",
        )
        export.export_clip(
            make_request(
                source_video,
                without_captions,
                centre_crop(SOURCE_W, SOURCE_H, 5.0),
                words,
                burn_captions=False,
            ),
            work_dir=tmp_path / "work",
        )

        assert _frame_signature(with_captions, 2.5) != _frame_signature(without_captions, 2.5)


class TestMultiSegmentRender:
    def test_concatenated_segments_render(self, source_video, words, tmp_path) -> None:
        crop_w, crop_h = 404, 720
        crop_path = CropPath(
            source_width=SOURCE_W,
            source_height=SOURCE_H,
            segments=[
                CropSegment(
                    start_s=0.0,
                    end_s=2.5,
                    width=crop_w,
                    height=crop_h,
                    keyframes=[CropKeyframe(0.0, 100.0, 0.0)],
                    strategy=Strategy.TRACK,
                ),
                CropSegment(
                    start_s=2.5,
                    end_s=5.0,
                    width=crop_w,
                    height=crop_h,
                    keyframes=[CropKeyframe(2.5, 700.0, 0.0)],
                    strategy=Strategy.TRACK,
                ),
            ],
        )
        destination = tmp_path / "multi.mp4"

        export.export_clip(
            make_request(source_video, destination, crop_path, words),
            work_dir=tmp_path / "work",
        )

        info = ffmpeg.probe(destination)
        assert (info.width, info.height) == (1080, 1920)
        assert info.duration_s == pytest.approx(5.0, abs=0.35)

    def test_segments_actually_show_different_regions(self, source_video, words, tmp_path) -> None:
        """A crop that doesn't move would make the two segments identical."""
        crop_w, crop_h = 404, 720
        crop_path = CropPath(
            source_width=SOURCE_W,
            source_height=SOURCE_H,
            segments=[
                CropSegment(
                    start_s=0.0,
                    end_s=2.5,
                    width=crop_w,
                    height=crop_h,
                    keyframes=[CropKeyframe(0.0, 0.0, 0.0)],
                ),
                CropSegment(
                    start_s=2.5,
                    end_s=5.0,
                    width=crop_w,
                    height=crop_h,
                    keyframes=[CropKeyframe(2.5, 876.0, 0.0)],
                ),
            ],
        )
        destination = tmp_path / "regions.mp4"

        export.export_clip(
            make_request(source_video, destination, crop_path, words, burn_captions=False),
            work_dir=tmp_path / "work",
        )

        assert _frame_signature(destination, 1.0) != _frame_signature(destination, 4.0)

    def test_animated_crop_expression_renders(self, source_video, words, tmp_path) -> None:
        crop_path = CropPath(
            source_width=SOURCE_W,
            source_height=SOURCE_H,
            segments=[
                CropSegment(
                    start_s=0.0,
                    end_s=5.0,
                    width=404,
                    height=720,
                    keyframes=[
                        CropKeyframe(0.0, 0.0, 0.0),
                        CropKeyframe(2.5, 400.0, 0.0),
                        CropKeyframe(5.0, 876.0, 0.0),
                    ],
                    strategy=Strategy.TRACK,
                )
            ],
        )
        destination = tmp_path / "animated.mp4"

        export.export_clip(
            make_request(source_video, destination, crop_path, words, burn_captions=False),
            work_dir=tmp_path / "work",
        )

        # A broken expression would evaluate to a constant, leaving these equal.
        assert _frame_signature(destination, 0.5) != _frame_signature(destination, 4.5)

    def test_fit_segment_renders_with_blurred_background(
        self, source_video, words, tmp_path
    ) -> None:
        crop_path = CropPath(
            source_width=SOURCE_W,
            source_height=SOURCE_H,
            segments=[
                CropSegment(
                    start_s=0.0,
                    end_s=5.0,
                    width=SOURCE_W,
                    height=SOURCE_H,
                    keyframes=[CropKeyframe(0.0, 0.0, 0.0)],
                    strategy=Strategy.WIDE,
                    fit=True,
                )
            ],
        )
        destination = tmp_path / "fit.mp4"

        export.export_clip(
            make_request(source_video, destination, crop_path, words),
            work_dir=tmp_path / "work",
        )

        info = ffmpeg.probe(destination)
        assert (info.width, info.height) == (1080, 1920)


class TestEncoding:
    def test_software_encoder_path(self, source_video, words, tmp_path) -> None:
        settings = ExportSettings(prefer_hardware_encoder=False)
        destination = tmp_path / "x264.mp4"

        export.export_clip(
            make_request(source_video, destination, centre_crop(SOURCE_W, SOURCE_H, 5.0), words),
            work_dir=tmp_path / "work",
            settings=settings,
        )

        assert ffmpeg.probe(destination).video_codec == "h264"

    def test_output_is_yuv420p(self, source_video, words, tmp_path) -> None:
        # Anything else fails to play on a surprising number of phones.
        destination = tmp_path / "pixfmt.mp4"
        export.export_clip(
            make_request(source_video, destination, centre_crop(SOURCE_W, SOURCE_H, 5.0), words),
            work_dir=tmp_path / "work",
        )

        result = subprocess.run(
            [
                ffmpeg.ffprobe_path(),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=pix_fmt",
                "-of",
                "csv=p=0",
                str(destination),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        assert result.stdout.strip() == "yuv420p"

    def test_srt_sidecar_is_written_when_requested(self, source_video, words, tmp_path) -> None:
        settings = ExportSettings(write_srt=True)
        destination = tmp_path / "sidecar.mp4"

        export.export_clip(
            make_request(source_video, destination, centre_crop(SOURCE_W, SOURCE_H, 5.0), words),
            work_dir=tmp_path / "work",
            settings=settings,
        )

        assert destination.with_suffix(".srt").exists()

    def test_progress_reaches_completion(self, source_video, words, tmp_path) -> None:
        seen: list[float] = []

        export.export_clip(
            make_request(
                source_video, tmp_path / "progress.mp4", centre_crop(SOURCE_W, SOURCE_H, 5.0), words
            ),
            work_dir=tmp_path / "work",
            on_progress=seen.append,
        )

        assert seen
        assert seen[-1] == 1.0
        assert all(0.0 <= value <= 1.0 for value in seen)


class TestPathsWithSpecialCharacters:
    def test_directory_with_spaces_and_punctuation(self, source_video, words, tmp_path) -> None:
        """The escaping test that actually matters on Windows.

        A drive letter plus a space plus an apostrophe is the combination that
        breaks naive filtergraph quoting.
        """
        awkward = tmp_path / "My Clips (2026)" / "it's here"
        awkward.mkdir(parents=True)
        destination = awkward / "out.mp4"

        export.export_clip(
            make_request(source_video, destination, centre_crop(SOURCE_W, SOURCE_H, 5.0), words),
            work_dir=awkward / "work",
        )

        assert destination.exists()
        assert ffmpeg.probe(destination).width == 1080


def _frame_signature(video: Path, timestamp: float) -> str:
    """Hash one frame's pixels, for comparing rendered output."""
    result = subprocess.run(
        [
            ffmpeg.ffmpeg_path(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(timestamp),
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-f",
            "hash",
            "-hash",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()
