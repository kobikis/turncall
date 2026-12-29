"""The model's stage directions are never spoken.

Told the call ends after its next reply, gpt-4o-mini wrote
"Goodbye! [Ending the call...]" and "*Ending the call now.*" on the website
demo, and the voice read both aloud. Each provider's TTS carries a transform
that drops them, judged sentence by sentence as pipecat's aggregator hands
them over — so the cases below go through that aggregator too.
"""

import pytest
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

from tests.conftest import creds
from turncall.domain.models import AgentConfig, TTSConfig
from turncall.orchestrator.pipeline_factory import (
    _create_tts_service,
    _create_tts_stage,
)
from turncall.orchestrator.stage_directions import (
    stage_direction_transform,
    strip_stage_directions,
    strip_voice_tags,
)


async def _spoken(reply: str) -> list[str]:
    """What reaches the voice: the reply streamed a few characters at a time,
    aggregated into sentences, transformed, empties dropped (as pipecat does)."""
    aggregator, sentences = SimpleTextAggregator(), []
    for i in range(0, len(reply), 3):
        async for aggregation in aggregator.aggregate(reply[i : i + 3]):
            sentences.append(aggregation.text)
    rest = await aggregator.flush()
    if rest:
        sentences.append(rest.text)
    transform = stage_direction_transform()
    spoken = [await transform(s, "sentence") for s in sentences]
    return [s for s in spoken if s.strip()]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        (
            "You're welcome! Have a great day. Goodbye! [Ending the call...]",
            ["You're welcome!", "Have a great day.", "Goodbye!"],
        ),
        ("*Ending the call now.*", []),
        ("Goodbye! *Ending the call now.* Take care!", ["Goodbye!", "Take care!"]),
        ("Bye now! [Call ended.]", ["Bye now!"]),
    ],
)
async def test_a_narration_is_not_spoken(reply, spoken):
    assert await _spoken(reply) == spoken


@pytest.mark.unit
@pytest.mark.parametrize(
    "sentence",
    [
        "I *really* can help.",
        "*Really* good.",
        "We're open 8 to 6 (Monday to Friday).",
        "5 * 3 is 15.",
        " Thanks for calling,  this is Maya!",
    ],
)
def test_ordinary_text_is_left_exactly_as_it_was(sentence):
    assert strip_stage_directions(sentence) == sentence


@pytest.mark.unit
@pytest.mark.parametrize(
    "provider", ["deepgram", "elevenlabs", "openai", "cartesia", "xai"]
)
async def test_every_tts_provider_leaves_a_narration_unspoken(provider, monkeypatch):
    """Through the service's own text path: the narration emptied, pipecat
    sends nothing (1.14), and `strip_markdown` after it never saw the stars."""
    monkeypatch.setenv("CARTESIA_API_KEY", "x")
    service = _create_tts_service(
        AgentConfig(tts=TTSConfig(provider=provider)), credentials=creds("x")
    )
    assert await service._transform_text("*Ending the call now.*", "sentence") is None
    assert await service._transform_text("[Call ended.]", "sentence") is None
    said = await service._transform_text("I *really* can.", "sentence")
    assert said.strip() == "I really can."


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ('<emotion value="excited"/>Oh wow, that is great!', "Oh wow, that is great!"),
        ('Sure. <break time="1s"/> Done.', "Sure. Done."),
        ("Your code is <spell>A1B</spell>.", "Your code is A1B."),
        ("Nothing to strip <here>.", "Nothing to strip <here>."),
        # Eleven Realtime's expressive tags (#468): lowercase words only.
        ("[friendly] Hello and welcome!", "Hello and welcome!"),
        ("Sure [laughs softly] we are open.", "Sure we are open."),
        ("[Happy] We have sushi.", "We have sushi."),
        # A tool call written out as text is spoken ("End call.", call 9160c705).
        ("[end_call()]", "[end_call()]"),
        ("See note [1], ask [Your Name].", "See note [1], ask [Your Name]."),
        # Expressive conversation's expression tags (#583): the words stay.
        ("<<warm>> It's [[laugh]] back up.", "It's back up."),
        ("Hold on [[pause 300]] got it.", "Hold on got it."),
        ("Your code is <<slow: A B 7>>.", "Your code is A B 7."),
        ("That is ^^really^^ good.", "That is really good."),
        ("[[laugh]]", ""),
    ],
)
def test_voice_tags_come_out(text, plain):
    assert strip_voice_tags(text) == plain


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "spoken"),
    [
        ("cartesia", '<emotion value="excited"/>Oh wow!'),
        ("deepgram", "Oh wow!"),
        ("elevenlabs", "Oh wow!"),
        ("openai", "Oh wow!"),
        ("xai", "Oh wow!"),
    ],
)
async def test_only_cartesia_hears_its_tags(provider, spoken, monkeypatch):
    """Sonic-3 acts on them; any other voice, a Deepgram backup in the same
    failover group included, would read them out."""
    monkeypatch.setenv("CARTESIA_API_KEY", "x")
    service = _create_tts_service(
        AgentConfig(tts=TTSConfig(provider=provider)), credentials=creds("x")
    )
    said = await service._transform_text(
        '<emotion value="excited"/>Oh wow!', "sentence"
    )
    assert said.strip() == spoken


@pytest.mark.unit
async def test_strip_markdown_leaves_the_tags_for_the_voice():
    """The markdown transform runs on Cartesia's text too; it must not eat the
    tag the stage-direction transform kept."""
    from pipecat.utils.text.transforms import strip_markdown

    tagged = '<emotion value="excited"/>That is **great**!'
    assert await strip_markdown(tagged, "sentence") == (
        '<emotion value="excited"/>That is great!'
    )


# Expressive conversation (#583). The LLM writes pipecat's expression tags; a
# voice that can perform them hears them, any other voice only the words.
_TAGGED_REPLY = (
    "<<warm>> Sure, I can help. [[laugh]] That one is easy! "
    "Hold on [[pause 300]] done. Goodbye! [Ending the call...] "
    "*Ending the call now.*"
)


async def _spoken_by(reply: str, transform) -> list[str]:
    aggregator, sentences = SimpleTextAggregator(), []
    for i in range(0, len(reply), 3):
        async for aggregation in aggregator.aggregate(reply[i : i + 3]):
            sentences.append(aggregation.text)
    rest = await aggregator.flush()
    if rest:
        sentences.append(rest.text)
    spoken = [await transform(s, "sentence") for s in sentences]
    return [s.strip() for s in spoken if s.strip()]


@pytest.mark.unit
async def test_a_voice_that_can_express_hears_the_tags_but_no_narration():
    transform = stage_direction_transform(expression="kept")
    assert await _spoken_by(_TAGGED_REPLY, transform) == [
        "<<warm>> Sure, I can help.",
        "[[laugh]] That one is easy!",
        "Hold on [[pause 300]] done.",
        "Goodbye!",
    ]


@pytest.mark.unit
async def test_a_voice_that_cannot_express_hears_only_the_words():
    transform = stage_direction_transform(expression="removed")
    assert await _spoken_by(_TAGGED_REPLY, transform) == [
        "Sure, I can help.",
        "That one is easy!",
        "Hold on done.",
        "Goodbye!",
    ]


@pytest.mark.unit
@pytest.mark.parametrize("expression", ["off", "kept", "removed"])
@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        (
            "You're welcome! Have a great day. Goodbye! [Ending the call...]",
            ["You're welcome!", "Have a great day.", "Goodbye!"],
        ),
        ("*Ending the call now.*", []),
        ("Goodbye! *Ending the call now.* Take care!", ["Goodbye!", "Take care!"]),
        ("Bye now! [Call ended.]", ["Bye now!"]),
        ("I *really* can help.", ["I *really* can help."]),
        ("[friendly] Hello and welcome!", ["Hello and welcome!"]),
    ],
)
async def test_text_without_expression_tags_is_spoken_as_today(
    expression, reply, spoken
):
    """The setting changes nothing for a reply that carries no tags, and with it
    off the transform is the very one every call had before it."""
    transform = stage_direction_transform(expression=expression)
    assert await _spoken_by(reply, transform) == spoken


@pytest.mark.unit
@pytest.mark.parametrize("voice_tags", [True, False])
@pytest.mark.parametrize(
    "sentence",
    ["Press << to go back >> ok", "<<warm>> Hello.", "I said 2^^3", "x << y >> z"],
)
async def test_with_the_setting_off_no_voice_loses_text_that_looks_like_a_tag(
    voice_tags, sentence
):
    """With the setting off, `<<`, `>>` and `^^` are ordinary text, spoken as
    they were before expression tags existed — on Cartesia and on every other
    voice."""
    transform = stage_direction_transform(voice_tags=voice_tags, expression="off")
    assert await transform(sentence, "sentence") == sentence


@pytest.mark.unit
@pytest.mark.parametrize("expression", ["kept", "removed"])
async def test_a_lone_caret_pair_is_not_a_stress_tag(expression):
    """`^^` is a tag only around words, as pipecat reads it: `2^^3` stays."""
    transform = stage_direction_transform(expression=expression)
    assert await transform("I said 2^^3", "sentence") == "I said 2^^3"
    assert strip_voice_tags("I said 2^^3") == "I said 2^^3"


def _tts(provider: str, model: str | None = None) -> TTSConfig:
    return TTSConfig(provider=provider, **({"model": model} if model else {}))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tts", "spoken"),
    [
        (_tts("cartesia"), "<<warm>> Hi [[laugh]] there."),
        (_tts("elevenlabs", "eleven_v3"), "<<warm>> Hi [[laugh]] there."),
        (_tts("elevenlabs", "eleven_flash_v2_5"), "Hi there."),
        (_tts("deepgram"), "Hi there."),
        (_tts("openai"), "Hi there."),
        (_tts("xai"), "Hi there."),
    ],
)
async def test_each_voice_hears_tags_only_if_it_can_express_them(
    tts, spoken, monkeypatch
):
    monkeypatch.setenv("CARTESIA_API_KEY", "x")
    service = _create_tts_service(
        AgentConfig(tts=tts, expressive_conversation=True), credentials=creds("x")
    )
    said = await service._transform_text("<<warm>> Hi [[laugh]] there.", "sentence")
    assert said.strip() == spoken


@pytest.mark.unit
async def test_a_failover_voice_that_cannot_express_hears_only_the_words(
    monkeypatch,
):
    """Each voice in the group is judged on its own: a Deepgram backup taking
    over from Cartesia mid-call never reads the Cartesia voice's tags."""
    monkeypatch.setenv("CARTESIA_API_KEY", "x")
    config = AgentConfig(
        tts=TTSConfig(provider="cartesia", failover=[TTSConfig(provider="deepgram")]),
        expressive_conversation=True,
    )
    primary, backup = _create_tts_stage(config, credentials=creds("x")).services
    text = "<<warm>> Hi [[laugh]] there."
    assert (await primary._transform_text(text, "sentence")).strip() == text
    assert (await backup._transform_text(text, "sentence")).strip() == "Hi there."


@pytest.mark.unit
@pytest.mark.parametrize("expressive", [True, False])
@pytest.mark.parametrize(
    ("provider", "spoken"),
    [
        ("cartesia", '<emotion value="excited"/>Oh wow! <break time="1s"/> Yes.'),
        ("deepgram", "Oh wow! Yes."),
    ],
)
async def test_cartesia_inline_tags_are_handled_as_before(
    expressive, provider, spoken, monkeypatch
):
    monkeypatch.setenv("CARTESIA_API_KEY", "x")
    service = _create_tts_service(
        AgentConfig(
            tts=TTSConfig(provider=provider), expressive_conversation=expressive
        ),
        credentials=creds("x"),
    )
    said = await service._transform_text(
        '<emotion value="excited"/>Oh wow! <break time="1s"/> Yes.', "sentence"
    )
    assert said.strip() == spoken


@pytest.mark.unit
@pytest.mark.parametrize(
    "tts",
    [
        TTSConfig(provider="cartesia", failover=[TTSConfig(provider="deepgram")]),
        TTSConfig(
            provider="elevenlabs",
            model="eleven_flash_v2_5",
            failover=[TTSConfig(provider="openai"), TTSConfig(provider="xai")],
        ),
    ],
)
async def test_no_voice_reads_a_tag_aloud(tts, monkeypatch):
    """Through pipecat's own expressive path, as a call with the setting on
    speaks a reply: the formatter takes out the tags, our transforms run on the
    words, and the request is in the voice's own markup — never `[[`, `<<`
    or `^^`, on the primary voice or any backup."""
    from pipecat.expressive.formatter import ExpressionFormatter

    monkeypatch.setenv("CARTESIA_API_KEY", "x")
    config = AgentConfig(tts=tts, expressive_conversation=True)
    for service in _create_tts_stage(config, credentials=creds("x")).services:
        formatter = ExpressionFormatter(service.get_expression_adapter, service)
        for sentence in await _spoken_by(_TAGGED_REPLY, stage_direction_transform()):
            segments = formatter.parse(sentence, whole=False)
            request = await formatter.format(
                segments, "sentence", service._transform_text, service._trim_text
            )
            for tag in ("[[", "]]", "<<", ">>", "^^"):
                assert tag not in (request.text or ""), (service, request.text)
