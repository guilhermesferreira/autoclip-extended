import asyncio
import json
import re
import sqlite3
from dataclasses import replace

import pytest
from autoclip.db.models import Clip
from autoclip.pipeline.editorial import select, verify_recommendation
from autoclip.pipeline.editorial_checkpoint import EditorialCheckpoint
from autoclip.pipeline.highlights import title_suggestions
from autoclip.pipeline.transcript import Transcript, Word
from autoclip.providers.base import (
    ClipCandidate,
    DetectionConfig,
    LLMProvider,
    ProviderError,
    TitleSuggestion,
    complete_verdict_prefix,
)
from autoclip.providers.editorial_limit import EditorialLimit


class Reviewer(LLMProvider):
    name = "test"

    def __init__(self, refuses=None):
        super().__init__("dynamic")
        self.refuses = refuses
        self.calls = []

    async def health_check(self):
        raise NotImplementedError

    async def _complete(self, system, user, config):
        ids = [int(item) for item in re.findall(r"\bID (\d+)", user)]
        self.calls.extend((config.phase, item) for item in ids)
        return json.dumps(
            {
                "verdicts": [
                    {
                        "id": item,
                        "decision": "reject",
                        "reason": "no_event",
                        "value": 0,
                        "context": 0,
                        "ending": 0,
                        "event": "Conversa rotineira.",
                        "interest": "O trecho é informativo.",
                    }
                    for item in ids
                    if item != self.refuses
                ]
            }
        )


def test_checkpoint_reuses_old_nominations_without_importing_old_verdicts(tmp_path):
    path = tmp_path / "resume.sqlite3"
    checkpoint = EditorialCheckpoint(
        path, Transcript(words=[Word("teste", 0.0, 0.8)]), Reviewer(), DetectionConfig()
    )
    with sqlite3.connect(path) as connection:
        connection.executemany(
            "INSERT INTO decisions VALUES (?,?,?,?)",
            [
                (checkpoint._nomination_namespace, "nomination", "0:25", '["C0E25"]'),
                (checkpoint._nomination_namespace, "audit", "C0E25", "[]"),
            ],
        )
    assert checkpoint.records("nomination") == {"0:25": ["C0E25"]}
    assert not checkpoint.records("audit")
    checkpoint.save("nomination", "0:25", ["C1E25"])
    assert checkpoint.records("nomination") == {"0:25": ["C1E25"]}


@pytest.mark.asyncio
async def test_checkpoint_keeps_valid_zero_and_recovers_only_pending(tmp_path):
    transcript = Transcript(words=[Word("teste", i, i + 0.8) for i in range(90)])
    config = DetectionConfig(max_review_candidates=300, job_id="test")
    original = [
        Clip(id=str(i), job_id="test", title="manual", start_s=s, end_s=s + 25)
        for i, s in enumerate((0, 35))
    ]
    db = tmp_path / "resume.sqlite3"
    result = await select(
        transcript,
        Reviewer(refuses=2),
        config,
        [],
        [],
        None,
        [],
        existing=original,
        checkpoint_path=db,
    )
    assert [item.editorial_assessed for item in result] == [True, False]
    resumed = Reviewer()
    result = await select(
        transcript, resumed, config, [], [], None, [], existing=original, checkpoint_path=db
    )
    assert resumed.calls == [("audit", 2)]
    assert all(
        item.editorial_assessed and item.score == 0 and item.title == "manual" for item in result
    )
    resumed.calls.clear()
    await select(
        transcript,
        resumed,
        config,
        [],
        [],
        None,
        [],
        existing=[replace(original[0], end_s=26), original[1]],
        checkpoint_path=db,
    )
    assert resumed.calls == [("audit", 1)]


@pytest.mark.asyncio
async def test_transient_error_gets_deferred_retry(tmp_path):
    class TimeoutOnce(Reviewer):
        manages_editorial_timeout = True

        async def _complete(self, system, user, config):
            if config.phase == "audit":
                raise ProviderError("simulated", code="timeout")
            return await super()._complete(system, user, config)

    provider = TimeoutOnce()
    transcript = Transcript(words=[Word("teste", i, i + 0.8) for i in range(27)])
    clip = Clip(id="x", job_id="test", start_s=0, end_s=24)
    [out] = await select(
        transcript,
        provider,
        DetectionConfig(max_review_candidates=300),
        [],
        [],
        None,
        [],
        existing=[clip],
        checkpoint_path=tmp_path / "resume.sqlite3",
    )
    assert provider.calls == [("audit_recovery", 1)]
    assert out.editorial_assessed and out.score == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid,feedback",
    [
        ({"event": "Descrição do evento."}, "placeholder"),
        ({"evidence_ref": "L99"}, "unknown_evidence_line"),
    ],
)
async def test_rubric_never_uses_placeholder_or_nonexistent_line(invalid, feedback):
    class InvalidApproval(Reviewer):
        async def _complete(self, system, user, config):
            if config.phase == "audit_repair":
                assert f"[{feedback}]" in user
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "id": 1,
                            "decision": "approve",
                            "reason": "clear_moment",
                            "event": "A jogadora escapou da fase.",
                            "interest": "A fuga teve desfecho.",
                            "value": 4,
                            "context": 4,
                            "ending": 4,
                            "evidence_ref": 1,
                            "evidence": "a jogadora",
                            **invalid,
                        }
                    ]
                }
            )

    transcript = Transcript(
        words=[
            Word(word, i, i + 0.8)
            for i, word in enumerate(("a jogadora escapou da fase " * 6).split())
        ]
    )
    clip = Clip(id="invalid", job_id="test", start_s=0, end_s=24, title="Título escolhido")
    [out] = await select(
        transcript,
        InvalidApproval(),
        DetectionConfig(max_review_candidates=500),
        [],
        [],
        None,
        [],
        existing=[clip],
    )
    assert not out.editorial_assessed
    assert out.editorial_state == "pending"
    assert out.title == "Título escolhido"


@pytest.mark.asyncio
async def test_gateway_limit_is_shared_between_instances(tmp_path):
    database = tmp_path / "admission.sqlite3"
    limits = [EditorialLimit(database, "test") for _ in range(4)]
    active = peak = 0

    async def use(limiter):
        nonlocal active, peak
        async with limiter.slot(2):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.9)
            active -= 1

    await asyncio.gather(*(use(limiter) for limiter in limits))
    assert peak == 3


def test_truncated_response_only_recovers_complete_rows():
    raw = '{"verdicts":[{"id":1,"decision":"approve"},{"id":2,"decision":'
    assert complete_verdict_prefix(raw) == [{"id": 1, "decision": "approve"}]
    assert complete_verdict_prefix('{"extra": [{"id": 80}]}') == []


@pytest.mark.asyncio
async def test_an_announcement_stays_for_review_even_if_recommender_approves():
    class Announcer(Reviewer):
        async def _complete(self, system, user, config):
            return (
                '{"checks":[{"decision":"recommend","kind":"announcement","evidence_ref":1,'
                '"reason":"É um anúncio informativo.",'
                '"payoff":"O jogador anuncia uma promoção futura."}]}'
            )

    tr = Transcript(words=[Word("notícia", 1, 2)])
    clip = Clip(
        id="manual", job_id="test", start_s=0, end_s=24, score=88, editorial_state="approved"
    )
    out = await verify_recommendation(clip, tr, Announcer(), DetectionConfig())
    assert out.editorial_state == "pending" and out.score == 88


def test_title_may_use_transcript_as_evidence_without_repeating_it():
    words = [
        Word(word, i, i + 0.8)
        for i, word in enumerate(["Eu", "encontrei", "a", "lanterna", "perdida"])
    ]
    candidate = ClipCandidate(
        start_word_index=0,
        end_word_index=4,
        title_suggestions=[
            TitleSuggestion(title="Encontrei a lanterna perdida", evidence="a lanterna perdida"),
            TitleSuggestion(
                title="Onde foi parar a lanterna perdida?", evidence="a lanterna perdida"
            ),
        ],
    )
    assert title_suggestions(words, candidate, "Recorte", extractive_fallback=False) == [
        "Onde foi parar a lanterna perdida?",
    ]
