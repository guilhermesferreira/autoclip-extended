import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from autoclip.api import sources
from autoclip.api.schemas import JobCreateIn, YouTubeIngestIn
from autoclip.db import store
from autoclip.db.models import Clip, Job, Source
from autoclip.pipeline import preview
from autoclip.pipeline.editorial import coverage_order, select, verify_recommendation
from autoclip.pipeline.highlights import title_suggestions, verify_visual_headlines
from autoclip.pipeline.reframe.facecam import corner_facecam
from autoclip.pipeline.reframe.faces import FaceObservation
from autoclip.pipeline.transcript import Transcript, Word
from autoclip.providers.base import ClipCandidate, DetectionConfig, LLMProvider, TitleSuggestion
from pydantic import ValidationError


def test_equal_score_review_quota_samples_both_ends_of_a_long_recording():
    entries = []
    for index in range(58):
        start = 300 * index
        clip = Clip(id=str(index), job_id="live", start_s=start, end_s=start + 25)
        entries.append((clip.id, ("pending", "", clip)))

    selected = list(coverage_order(entries))[:50]
    assert len({key for key, _ in selected}) == 50
    assert [key for key, _ in selected[:4]] == ["0", "57", "1", "56"]


@pytest.mark.parametrize("limit", [100, 300, 500, 2_000_000])
def test_review_limit_accepts_positive_integers(limit):
    result = JobCreateIn(
        source_id="cached", settings={"max_clips": 5, "max_review_candidates": limit}
    )
    assert result.settings.max_review_candidates == limit
    assert result.settings.max_clips == 5


@pytest.mark.parametrize("limit", [0, -1, 2.5, True])
def test_review_limit_rejects_invalid_inputs(limit):
    with pytest.raises(ValidationError):
        JobCreateIn(source_id="cached", settings={"max_review_candidates": limit})


def test_title_can_paraphrase_verified_visual_context():
    candidate = ClipCandidate(
        start_word_index=0,
        end_word_index=0,
        title_suggestions=[
            TitleSuggestion(
                title="O fisiculturista apareceu na pista de dança",
                evidence="um fisiculturista apareceu dançando",
            ),
            TitleSuggestion(
                title="Descubra o que aconteceu com o fisiculturista",
                evidence="um fisiculturista apareceu dançando",
            ),
            TitleSuggestion(
                title="O fisiculturista bateu recorde",
                evidence="um fisiculturista apareceu dançando",
            ),
            TitleSuggestion(
                title="O fisiculturista explodiu o prédio",
                evidence="o fisiculturista explodiu o prédio",
            ),
        ],
    )
    assert title_suggestions(
        [],
        candidate,
        "Cena da live",
        extractive_fallback=False,
        context="Um fisiculturista apareceu dançando no jogo.",
    ) == [
        "O fisiculturista apareceu na pista de dança",
    ]


def test_reaction_and_generic_action_do_not_ground_an_event_title():
    candidate = ClipCandidate(
        start_word_index=0,
        end_word_index=0,
        title_suggestions=[
            TitleSuggestion(
                title="Ô, louco! Peguei a chave que abre o futuro", evidence="Ô, louco! Peguei"
            ),
        ],
    )
    assert (
        title_suggestions(
            [],
            candidate,
            "Cena da live",
            extractive_fallback=False,
            context="Ô, louco! Peguei, peguei!",
        )
        == []
    )


def test_browser_preview_uses_a_range_and_reuses_its_cache(tmp_path, monkeypatch):
    source = tmp_path / "live.mp4"
    source.write_bytes(b"source")
    cache = tmp_path / "previews"
    calls = []

    def encode(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(b"preview")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(
        preview.ffmpeg, "probe", lambda path: SimpleNamespace(has_video=True, video_codec="av1")
    )
    monkeypatch.setattr(preview.ffmpeg, "ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(preview.subprocess, "run", encode)
    first = preview.browser_media(source, cache, window=(1290, 1350))
    assert preview.browser_media(source, cache, window=(1290, 1350)) == first
    assert len(calls) == 1
    command = calls[0]
    assert command[command.index("-ss") : command.index("-ss") + 4] == [
        "-ss",
        "1290",
        "-i",
        str(source),
    ]
    assert command[command.index("-t") + 1] == "60"
    assert preview.browser_media(source, cache, window=(1320, 1350)) != first


def test_ingest_reuses_registered_youtube_source_from_another_url_format(tmp_path, monkeypatch):
    media = tmp_path / "existing.mp4"
    media.write_bytes(b"already downloaded")
    source = Source(
        id="cached",
        type="youtube",
        url="https://www.youtube.com/watch?v=aBcD1234_-X",
        path=str(media),
    )
    monkeypatch.setattr(sources.store, "list_youtube_sources", lambda: [source])

    def fail(*args, **kwargs):
        pytest.fail("A registered, present source should not be downloaded again")

    monkeypatch.setattr(sources.ingest, "ingest_youtube", fail)
    result = asyncio.run(
        sources.ingest_youtube(YouTubeIngestIn(url="https://youtu.be/aBcD1234_-X?t=17"))
    )
    assert result.id == source.id


def test_pages_are_disjoint_with_stable_sort_and_global_counts(initialised_db):
    store.create_source(Source(id="media", type="upload", path="/cached.mp4"))
    store.create_job(Job(id="job", source_id="media"))
    clips = [
        Clip(
            id=str(i),
            job_id="job",
            start_s=i * 25,
            end_s=i * 25 + 22,
            rank=i,
            status="kept" if i in (1, 310) else "candidate",
            score=i % 10,
        )
        for i in range(325)
    ]
    store.replace_clips("job", clips)
    left, first = store.page_clips("job", 30, 0, "all", "score")
    right, second = store.page_clips("job", 30, 30, "all", "score")
    assert not {c.id for c in left}.intersection(c.id for c in right)
    assert first == second == {"total": 325, "matched": 325, "kept": 2, "pending": 0}
    kept, counts = store.page_clips("job", 30, 0, "kept", "rank")
    assert [c.id for c in kept] == ["1", "310"] and counts["matched"] == 2


@pytest.mark.asyncio
async def test_missing_verdict_recovers_isolated_and_zero_has_an_assessment():
    class Provider(LLMProvider):
        name = "test"

        async def health_check(self):
            raise NotImplementedError

        async def _complete(self, system, user, config):
            row = {
                "id": 1,
                "decision": "reject",
                "reason": "no_event",
                "value": 0,
                "context": 0,
                "ending": 0,
                "event": "Conversa de rotina.",
                "interest": "Nenhum acontecimento distinto.",
            }
            if config.phase == "audit":
                return json.dumps({"verdicts": [row]})
            assert "IDs esperados: 2" in user and "ID 1:" not in user
            return json.dumps(
                {
                    "verdicts": [
                        row,
                        {
                            **row,
                            "id": 2,
                            "decision": "approve",
                            "reason": "clear_moment",
                            "value": 3,
                            "context": 3,
                            "ending": 3,
                            "evidence_ref": 1,
                        },
                    ]
                }
            )

    tr = Transcript(words=[Word("Jogador", i, i + 0.7) for i in range(61)])
    existing = [
        Clip(id=str(i), job_id="test", start_s=start, end_s=start + 25, title="Título mantido")
        for i, start in enumerate((0, 30))
    ]
    output = await select(
        tr,
        Provider("fake"),
        DetectionConfig(max_review_candidates=300),
        [],
        [],
        None,
        [],
        existing=existing,
    )
    assert output[0].editorial_assessed and output[0].score == 0
    assert output[1].editorial_assessed and output[1].score == 75
    assert [clip.title for clip in output] == ["Título mantido", "Título mantido"]


def test_facecam_requires_a_stable_corner_and_keeps_the_face_inside():
    def observations(cx):
        return [
            FaceObservation(float(i), cx + i % 3, 135 + i % 2, 107, 134, 120, 0.08)
            for i in range(22)
        ]

    camera = corner_facecam(observations(150), 1920, 1080, 25)
    assert camera is not None and camera.x < 150 < camera.x + camera.width
    assert camera.y < 135 < camera.y + camera.height
    assert corner_facecam(observations(935), 1920, 1080, 25) is None
    assert corner_facecam(observations(150)[:2], 1920, 1080, 25) is None


@pytest.mark.asyncio
async def test_routine_candidate_keeps_its_score_and_moves_to_manual_review():
    class Provider(LLMProvider):
        name = "test"

        async def health_check(self):
            raise NotImplementedError

        async def _complete(self, system, user, config):
            assert config.phase == "recommend_verify"
            return (
                '{"checks":[{"decision":"routine","reason":"O aviso descreve uma ação futura."}]}'
            )

    tr = Transcript(words=[Word("Amanhã", 1, 2)])
    clip = Clip(id="c", job_id="j", start_s=0, end_s=25, score=88, editorial_state="approved")
    reviewed = await verify_recommendation(clip, tr, Provider("fake"), DetectionConfig())
    assert reviewed.editorial_state == "pending"
    assert reviewed.score == 88 and "ação futura" in reviewed.reason
    assert reviewed.id == clip.id and clip.editorial_state == "approved"


@pytest.mark.asyncio
async def test_visual_headline_review_preserves_only_known_ids():
    class Provider(LLMProvider):
        name = "test"

        async def health_check(self):
            raise NotImplementedError

        async def _complete(self, system, user, config):
            assert config.phase == "headline_verify"
            return '{"ids":[true,2,2,400,"1"]}'

    result = await verify_visual_headlines(
        Provider("fake"), "Carro em rua iluminada.", ["ruim", "válido"], job_id="test"
    )
    assert result == ["válido"]
