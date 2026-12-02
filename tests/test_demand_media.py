import json
from dataclasses import replace
from subprocess import CompletedProcess

import pytest
from autoclip.pipeline import frame_cache, headlines
from autoclip.providers.base import DetectionConfig


def test_preview_thumbnail_and_visual_sampling_share_cached_seek(tmp_path, monkeypatch):
    source = tmp_path / "live.mp4"
    source.write_bytes(b"source")
    commands = []

    def ffmpeg(command, **kwargs):
        commands.append(command)
        return CompletedProcess(command, 0, b"jpeg", b"")

    monkeypatch.setattr(frame_cache.paths, "work_dir", lambda: tmp_path)
    monkeypatch.setattr(frame_cache.ffmpeg, "ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(frame_cache.subprocess, "run", ffmpeg)
    second = frame_cache.frame_times(12500, 12540)[1]
    result = frame_cache.get_frame(source, second)
    assert result == frame_cache.get_frame(source, second)
    assert result.read_bytes() == b"jpeg"
    assert len(commands) == 1
    assert commands[0].index("-ss") < commands[0].index("-i")
    assert commands[0][commands[0].index("-frames:v") + 1] == "1"


@pytest.mark.asyncio
async def test_headlines_recover_missing_style_and_review_actual_clip():
    payloads = []

    class Provider:
        async def editorial_json(self, system, payload, config, key, **kwargs):
            payloads.append(json.loads(payload))
            if len(payloads) == 1:
                return [
                    {
                        "tipo": "impactante",
                        "titulo": "O susto veio de dentro da porta",
                        "evidencia": "a porta se abriu",
                    },
                    {
                        "tipo": "engracado",
                        "titulo": "Tinha um papagaio cantor ali",
                        "evidencia": "um papagaio cantou",
                    },
                    {
                        "tipo": "direto",
                        "titulo": "Sensação de ação é genial!",
                        "evidencia": "sensação de ação",
                    },
                ]
            if config.phase == "titles":
                return [
                    {
                        "tipo": "direto",
                        "titulo": "Ela abre a porta e tropeça na mala",
                        "evidencia": "tropeçou na mala",
                    },
                    {
                        "tipo": "reacao",
                        "titulo": "A mala ganhou de novo nesse corredor",
                        "evidencia": "tropeçou na mala",
                    },
                ]
            return ["impactante", "direto"]

    result = await headlines.generate(
        Provider(),
        DetectionConfig(),
        clip_id="test",
        before="logo antes um papagaio cantou",
        speech="a porta se abriu e ela tropeçou na mala",
        after="",
        scene="sensação de ação",
        original="Trecho",
    )
    assert payloads[1]["pendentes"] == ["engracado", "direto"]
    assert result == ["O susto veio de dentro da porta", "Ela abre a porta e tropeça na mala"]


@pytest.mark.asyncio
async def test_reevaluation_preserves_job_recommendation_limit(monkeypatch):
    from autoclip.api import clips as route
    from autoclip.db.models import Clip, Job

    job = Job(id="qa", source_id="source", status="done", settings={"clips": {"max_clips": 1}})
    existing = Clip(
        id="recommended",
        job_id=job.id,
        start_s=20,
        end_s=50,
        editorial_state="approved",
        editorial_assessed=True,
    )
    target = Clip(
        id="pending",
        job_id=job.id,
        start_s=80,
        end_s=110,
        editorial_state="pending",
        editorial_assessed=False,
    )
    saved = []

    async def assess(*args, **kwargs):
        assert kwargs["existing"] == [target]
        return [replace(target, editorial_assessed=True, editorial_state="approved", score=88)]

    async def review(*args, **kwargs):
        raise AssertionError("The job already reached its configured limit")

    monkeypatch.setattr(route.store, "get_job", lambda key: job)
    monkeypatch.setattr(route.store, "list_clips", lambda key: [existing, target])
    monkeypatch.setattr(
        route.store, "save_editorial_review", lambda original, updated: saved.extend(updated)
    )
    monkeypatch.setattr(route, "_load_transcript", lambda key: None)
    monkeypatch.setattr(route, "build_provider", lambda *args: None)
    monkeypatch.setattr(route.editorial, "select", assess)
    monkeypatch.setattr(route.editorial, "verify_recommendation", review)

    assert await route.reevaluate(job.id, summary=True) == {"attempted": 1, "assessed": 1}
    assert saved[0].editorial_state == "pending" and saved[0].score == 88
