"""The assistant transcript records what was said, not what was meant (#188).

The tap sits before the TTS. When the TTS can no longer work (a refused key)
nothing the agent "says" is heard, and a transcript entry for it would claim a
greeting the caller never got.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from turncall.orchestrator.observability import AssistantTranscriptTapProcessor

pytestmark = pytest.mark.unit


def _tap(
    tts_usable: bool | None,
) -> tuple[AssistantTranscriptTapProcessor, MagicMock]:
    factory = MagicMock()
    ctx = SimpleNamespace(call_id=uuid4(), project_id=uuid4(), session_factory=factory)
    tts = None if tts_usable is None else SimpleNamespace(is_usable=tts_usable)
    return AssistantTranscriptTapProcessor(call_context=ctx, tts_service=tts), factory


async def test_nothing_is_recorded_when_the_tts_cannot_speak() -> None:
    tap, factory = _tap(tts_usable=False)
    await tap._log_transcript("Buona sera, thank you for calling Nonna!")
    factory.assert_not_called()


async def test_a_working_tts_records_as_before() -> None:
    tap, factory = _tap(tts_usable=True)
    await tap._log_transcript("Buona sera")
    factory.assert_called_once()


async def test_s2s_has_no_tts_and_records_as_before() -> None:
    tap, factory = _tap(tts_usable=None)
    await tap._log_transcript("Buona sera")
    factory.assert_called_once()


async def test_a_voice_tag_is_not_written_down(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from turncall.events import dispatcher
    from turncall.storage.repositories import call_repo

    written = AsyncMock()
    monkeypatch.setattr(call_repo, "get_next_sequence_number", AsyncMock())
    monkeypatch.setattr(call_repo, "create_call_event", written)
    monkeypatch.setattr(dispatcher, "dispatch_event", AsyncMock())
    tap, _ = _tap(tts_usable=True)

    await tap._log_transcript('<emotion value="excited"/>Buona sera!')

    assert written.call_args.kwargs["payload"]["text"] == "Buona sera!"


async def test_a_reply_that_was_only_tags_is_not_written_down() -> None:
    tap, factory = _tap(tts_usable=None)
    await tap._log_transcript("[laughs]")
    factory.assert_not_called()


async def test_an_expressive_reply_is_recorded_as_words_only(monkeypatch) -> None:
    """Expressive conversation (#583): the LLM's reply carries expression tags
    for the voice. The transcript, the call record and the webhook hold only
    the words, so post-call analysis and takeaways never see a tag."""
    from unittest.mock import AsyncMock

    from turncall.events import dispatcher
    from turncall.services import live_transcript
    from turncall.services.call_analysis import _build_transcript_text
    from turncall.storage.repositories import call_repo

    recorded, sent = AsyncMock(), AsyncMock()
    monkeypatch.setattr(call_repo, "get_next_sequence_number", AsyncMock())
    monkeypatch.setattr(call_repo, "create_call_event", recorded)
    monkeypatch.setattr(dispatcher, "dispatch_event", sent)
    tap, factory = _tap(tts_usable=True)
    session = factory.return_value.__aenter__.return_value
    session.begin_nested = MagicMock()  # a sync call returning a context

    await tap._log_transcript(
        "<<warm>> It's [[laugh]] ^^back^^ up. Hold on [[pause 300]] "
        "your code is <<slow: A B 7>>."
    )

    words = "It's back up. Hold on your code is A B 7."
    call_id = tap._call_context.call_id
    assert [line.text for line in live_transcript.lines(call_id)] == [words]
    record = recorded.call_args.kwargs["payload"]
    assert record["text"] == words
    assert sent.call_args.kwargs["payload"]["text"] == words
    assert _build_transcript_text([{**record, "user_id": "assistant"}]) == (
        f"Agent: {words}"
    )
