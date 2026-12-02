from autoclip.pipeline import captions
from autoclip.pipeline.boundaries import natural_end
from autoclip.pipeline.highlights import build_clips, build_windows, grounded_hook
from autoclip.pipeline.transcript import Transcript, Word
from autoclip.providers import ClipCandidate, DetectionConfig, TranscriptWindow, build_provider
from autoclip.providers.base import render_window_prompt


def test_strict_window_keeps_valid_sibling_and_preserves_score():
    provider = build_provider("openai")
    window = TranscriptWindow("excerpt", 30, 100)
    payload = (
        '{"clips":[{"start_word_index":24,"end_word_index":70,"score":99},'
        '{"start_word_index":32,"end_word_index":70,"score":1}]}'
    )
    result = provider._parse(payload, window, strict=True)
    assert [(clip.start_word_index, clip.score) for clip in result.clips] == [(32, 1)]
    assert not provider._parse('{"clips":[]}', window, strict=True).clips


def test_short_candidate_cannot_absorb_next_sentence_and_hooks_are_literal():
    words = [
        Word("Uma" if i == 0 else "história." if i == 1 else "fala.", i, i + 0.9) for i in range(46)
    ]
    transcript = Transcript(words=words)
    config = DetectionConfig(prompt_version="highlight_v2")
    short = ClipCandidate(start_word_index=0, end_word_index=17, score=95)
    valid = ClipCandidate(
        start_word_index=0,
        end_word_index=22,
        score=82,
        hook="Uma história!",
        title="Narrativa que a transcrição não contém",
    )
    clips = build_clips(transcript, [short, valid], config, job_id="fixture")
    assert len(clips) == 1
    assert clips[0].score == 82
    assert clips[0].hook == "Uma história."
    assert clips[0].title == "Uma história."
    assert grounded_hook(transcript, 0, 22, "Inventei uma história") == ""
    assert clips[0].end_word <= 22
    assert 20 <= clips[0].end_s - clips[0].start_s <= 90


def test_timing_markers_are_opt_in_and_gap_does_not_make_a_highlight():
    transcript = Transcript(words=[Word("fala", 0, 1), Word("reação.", 34, 35)])
    window = build_windows(transcript)[0]
    config = DetectionConfig(prompt_version="highlight_v2")
    assert "@34.0s" in render_window_prompt(window, config)
    assert "@34.0s" not in render_window_prompt(window, DetectionConfig())
    clip = ClipCandidate(start_word_index=0, end_word_index=1, score=90)
    assert build_clips(transcript, [clip], config, job_id="fixture") == []


def test_natural_end_respects_pause_and_ceiling():
    transcript = Transcript(
        words=[
            Word("Uma", 0, 1),
            Word("pergunta", 20, 21),
            Word("com", 21, 22),
            Word("resposta.", 22, 23),
            Word("Outro", 29, 30),
        ]
    )
    assert natural_end(transcript, 0, 1, 20, 25) == 3
    assert natural_end(transcript, 0, 1, 20, 22) == 1
    assert natural_end(transcript, 0, 3, 20, 40) == 3


def test_bold_pop_uses_word_ends_and_clips_events_after_trim():
    words = [Word("olá", 9.9, 10.17), Word("mundo", 10.37, 10.63), Word("fora", 11, 12)]
    result = captions.build_ass(
        words,
        captions.get_style("bold_pop"),
        width=1080,
        height=1920,
        time_offset_s=10,
        clip_end_s=10.5,
    )
    assert [(e.start, e.end) for e in result.events] == [(0, 170), (370, 500)]
    assert all("FORA" not in e.text for e in result.events)
    assert all("\\c" in e.text for e in result.events)


def test_zero_width_asr_word_remains_visible_as_context_without_false_highlight():
    words = [Word("uma", 0, 0.1), Word("boa", 0.1, 0.1), Word("ideia", 0.1, 0.3)]
    result = captions.build_ass(
        words,
        captions.get_style("bold_pop"),
        width=1080,
        height=1920,
        time_offset_s=0,
        clip_end_s=0.3,
    )
    assert [(e.start, e.end) for e in result.events] == [(0, 100), (100, 300)]
    assert all("BOA" in e.text and "}BOA{\\r}" not in e.text for e in result.events)


def test_title_suggestions_require_literal_support():
    transcript = Transcript(
        words=[
            Word(word, i, i + 0.8)
            for i, word in enumerate(
                ("meu carro novo chegou. agora vamos cuidar dele. ele ficou azul. " * 3).split()
            )
        ]
    )
    proposal = ClipCandidate(
        start_word_index=0,
        end_word_index=28,
        score=90,
        title="meu carro novo chegou.",
        title_suggestions=[
            {"title": "O carro raríssimo chegou!", "evidence": "meu carro novo chegou"},
            {"title": "O carro novo chegou! 😱", "evidence": "meu carro novo chegou"},
            {"title": "Ele comprou uma moto!", "evidence": "comprou uma moto"},
        ],
    )
    [clip] = build_clips(
        transcript, [proposal], DetectionConfig(prompt_version="highlight_v2"), job_id="test"
    )
    assert clip.descriptive_title == clip.title == proposal.title
    assert clip.title_suggestions[0] == "O carro novo chegou! 😱"
    assert len(clip.title_suggestions) == 3
    assert not any("raríssimo" in x or "moto" in x for x in clip.title_suggestions)
