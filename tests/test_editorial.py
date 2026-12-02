import asyncio
import json
import re
from dataclasses import replace

import pytest
from autoclip.pipeline.activity import Activity, visual_peaks
from autoclip.pipeline.editorial import inventory
from autoclip.pipeline.highlights import detect, grounded_titles
from autoclip.pipeline.transcript import Transcript, Word
from autoclip.providers import DetectionConfig
from autoclip.providers.base import LLMProvider, ProviderError


class EditorialFixture(LLMProvider):
    name = "fixture"

    def __init__(self, responses):
        super().__init__("fixture")
        self.responses = iter(responses)
        self.calls = []

    async def health_check(self):
        raise NotImplementedError

    async def _complete(self, system, user, config):
        self.calls.append(config.phase)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        result = response(user) if callable(response) else response
        return await result if asyncio.iscoroutine(result) else result


CONFIG = DetectionConfig(prompt_version="highlight_v2", max_speech_gap_s=10)


def speech(start=0, count=42):
    # Repeated emotional speech is a legitimate input. No lexical-density gate.
    words = ["Melhor", "jogo!", "Melhor", "jogo!"] * ((count + 3) // 4)
    return [Word(text, start + i, start + i + 0.7) for i, text in enumerate(words[:count])]


def nominate(user):
    key = re.search(r"C\d+E\d+", user).group()
    return json.dumps({"ids": [1.5, "C1000E1030", key]})


def audit(user, decision="approve", evidence="Melhor jogo!"):
    key = int(re.search(r"ID (\d+)", user).group(1))
    return json.dumps(
        {
            "verdicts": [
                {
                    "id": key,
                    "decision": decision,
                    "evidence": evidence,
                    "reason": "clear_moment" if decision == "approve" else "no_event",
                    "score": 81 if decision == "approve" else 23,
                }
            ]
        }
    )


def test_inventory_covers_continuous_runs_and_bounds():
    transcript = Transcript(
        words=speech(count=141) + speech(start=170, count=17) + speech(start=200, count=52)
    )
    ranges = inventory(transcript, 0, len(transcript.words) - 1, CONFIG, [])
    assert len(ranges) > 4
    assert any(c.end_word < 141 for c in ranges.values())
    assert any(c.start_word >= 158 for c in ranges.values())
    for boundary in ranges.values():
        assert 20 <= boundary.duration_s <= 90
        assert (
            max(
                transcript.pause_before(i)
                for i in range(boundary.start_word + 1, boundary.end_word + 1)
            )
            <= 10
        )


@pytest.mark.asyncio
async def test_review_keeps_reaction_and_ranks_using_independent_scores():
    provider = EditorialFixture([nominate, audit])
    [clip] = await detect(Transcript(words=speech()), provider, CONFIG, job_id="fixture")
    assert clip.editorial_state == "approved"
    assert clip.score == 81 and clip.rank == 1
    assert 20 <= clip.end_s - clip.start_s <= 90
    assert provider.calls == ["nominate", "audit"]


@pytest.mark.asyncio
async def test_editorial_rejection_is_a_legitimate_empty_result():
    provider = EditorialFixture([nominate, lambda user: audit(user, decision="reject")])
    assert await detect(Transcript(words=speech()), provider, CONFIG, job_id="fixture") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "responses",
    [
        ["", '{"ids":['],
        ['{"ids":["C200E230"]}'],
        [ProviderError("simulated", code="rate_limit")],
        [nominate, '{"verdicts":[]}', '{"verdicts":[]}'],
        [
            nominate,
            lambda user: audit(user, evidence="invented"),
            lambda user: audit(user, evidence="invented"),
        ],
    ],
)
async def test_unavailable_reviewer_preserves_unapproved_candidates(responses):
    clips = await detect(
        Transcript(words=speech()), EditorialFixture(responses), CONFIG, job_id="fixture"
    )
    assert clips
    assert all(
        c.editorial_state == "pending" and c.status == "candidate" and c.score == 0 for c in clips
    )


@pytest.mark.asyncio
async def test_short_runs_skip_inference_and_explicit_empty_is_valid():
    provider = EditorialFixture([])
    transcript = Transcript(words=speech(count=11) + speech(start=26, count=11))
    assert await detect(transcript, provider, CONFIG, job_id="fixture") == []
    assert not provider.calls
    provider = EditorialFixture(['{"ids":[]}'])
    assert await detect(Transcript(words=speech()), provider, CONFIG, job_id="fixture") == []


@pytest.mark.asyncio
async def test_partial_response_uses_stable_ids_and_only_retries_pending():
    def nominate_two(user):
        keys = list(dict.fromkeys(re.findall(r"C\d+E\d+", user)))
        return json.dumps({"ids": keys[:2]})

    def partial(user):
        approved = json.loads(audit(user))["verdicts"][0]
        return json.dumps(
            {
                "verdicts": [
                    0,
                    approved,
                    {"id": 2, "decision": "approve"},
                    {"id": 999, "decision": "reject", "reason": "no_event", "score": 10},
                ]
            }
        )

    def repair(user):
        assert "ID 1:" not in user and "ID 2 [schema:reason,score]" in user
        # The already resolved ID cannot overwrite its prior approval.
        row = {"id": 1, "decision": "reject", "reason": "no_event", "score": 20}
        return json.dumps({"verdicts": [row, {**row, "id": 2}]})

    provider = EditorialFixture([nominate_two, partial, repair])
    [clip] = await detect(Transcript(words=speech()), provider, CONFIG, job_id="fixture")
    assert clip.editorial_state == "approved"
    assert provider.calls == ["nominate", "audit", "audit_repair"]


@pytest.mark.asyncio
async def test_failed_window_does_not_erase_verified_clip():
    transcript = Transcript(words=speech() + speech(start=600))

    class PartialFixture(EditorialFixture):
        async def _complete(self, system, user, config):
            if config.word_range and config.word_range[0] > 0:
                raise ProviderError("simulated", code="rate_limit")
            return await super()._complete(system, user, config)

    clips = await detect(transcript, PartialFixture([nominate, audit]), CONFIG, job_id="fixture")
    assert any(c.editorial_state == "approved" and c.end_s < 100 for c in clips)
    assert any(c.editorial_state == "pending" and c.start_s > 500 for c in clips)


@pytest.mark.asyncio
async def test_per_attempt_timeout_is_bounded():
    async def stall(user):
        await asyncio.sleep(3)

    provider = EditorialFixture([stall])
    with pytest.raises(ProviderError) as error:
        await provider.editorial_json("", "", CONFIG, "verdicts", attempts=1, timeout_s=0.02)
    assert error.value.code == "timeout"


@pytest.mark.asyncio
async def test_validated_title_objects_survive_and_retry_completes_partial_options():
    def title(value, evidence="melhor jogo"):
        return {"title": value, "evidence": evidence}

    provider = EditorialFixture(
        [
            json.dumps(
                {
                    "title_suggestions": [
                        title("Ele comemorou o melhor jogo"),
                        title("Vitória em torneio", "inventei isso"),
                    ]
                }
            ),
            lambda user: (
                json.dumps(
                    {
                        "title_suggestions": [
                            title("O melhor jogo da noite"),
                            title("Por que chamou de melhor jogo?"),
                            title("Ele comemorou o melhor jogo"),
                        ]
                    }
                )
                if "Ele comemorou o melhor jogo" in user
                else ""
            ),
        ]
    )
    titles = await grounded_titles(provider, speech(), "Trecho selecionado", [])
    assert titles == [
        "Ele comemorou o melhor jogo",
        "O melhor jogo da noite",
        "Por que chamou de melhor jogo?",
    ]
    assert provider.calls == ["titles", "titles"]


def test_gap_limit_changes_temporal_inventory():
    transcript = Transcript(words=speech(count=9) + speech(start=30, count=15))
    assert not inventory(
        transcript, 0, len(transcript.words) - 1, replace(CONFIG, max_speech_gap_s=20), []
    )
    assert inventory(
        transcript, 0, len(transcript.words) - 1, replace(CONFIG, max_speech_gap_s=25), []
    )


@pytest.mark.asyncio
async def test_motion_without_speech_reaches_review_and_audio_alone_does_not():
    silent_audio = [Activity(i / 2, 0, 0.5) for i in range(80)]
    assert not visual_peaks(silent_audio)
    motion = [Activity(i / 2, 0.15 if 24 <= i <= 34 else 0.01, 0) for i in range(80)]
    provider = EditorialFixture([lambda user: audit(user, decision="reject")])
    [clip] = await detect(
        Transcript(),
        provider,
        replace(CONFIG, max_review_candidates=15),
        job_id="fixture",
        activity=motion,
    )
    assert clip.editorial_state == "pending"
    assert 20 <= clip.duration_s <= 90 and clip.end_word == -1
    assert "Quadros" in clip.reason


@pytest.mark.asyncio
async def test_generic_approval_needs_evidence_and_rubric_for_recommendation():
    provider = EditorialFixture([nominate, audit, audit])
    [clip] = await detect(
        Transcript(words=speech()),
        provider,
        replace(CONFIG, max_review_candidates=15),
        job_id="fixture",
    )
    assert clip.editorial_state == "pending" and clip.score == 0


@pytest.mark.asyncio
async def test_moderate_evaluated_candidate_stays_for_manual_review():
    def moderate(user):
        parsed = json.loads(audit(user))
        parsed["verdicts"][0].update(
            event="Jogador comemora repetidamente.",
            interest="Reação espontânea.",
            value=2,
            context=3,
            ending=2,
        )
        return json.dumps(parsed)

    provider = EditorialFixture([nominate, moderate])
    [clip] = await detect(
        Transcript(words=speech()),
        provider,
        replace(CONFIG, max_review_candidates=15),
        job_id="fixture",
    )
    assert clip.editorial_state == "pending" and clip.score == 56
    assert "Reação espontânea." in clip.reason
