"""Keep the model's stage directions out of the caller's ear.

Everything an LLM writes in a voice reply is spoken. Told that the call ends
after its next reply, gpt-4o-mini narrates instead of answering:
"Goodbye! [Ending the call...]", or "*Ending the call now.*" when it has
nothing left to say — and the voice read both out on the website demo.

A narration is bracketed text, or a whole sentence in asterisks. Emphasis
(`I *really* can`) has no sentence ending inside its asterisks and is left for
`strip_markdown`, which drops the asterisks and keeps the word.

A TTS text transform, registered ahead of every other: pipecat (1.14) leaves
a chunk a transform empties unspoken, and `strip_markdown` after it would drop
the asterisks a starred sentence is recognised by. (It was a text filter until
pipecat 1.14 deprecated those, when an emptied transform was still sent.)
Stateless, so it judges each sentence the aggregator hands it alone. The
aggregator ends a sentence inside a starred one, so "*Ending the call now.*"
arrives as "*Ending the call now." and then "*": an opening star with no
closing one is the head of a narration, a star with nothing after it its tail.

Cartesia's inline tags (`<emotion value="excited"/>`, `<break time="1s"/>`,
...) are direction too, but for the voice: Sonic-3 acts on them and an agent's
prompt may ask for them. Every other voice would read them out — including a
Deepgram backup in the same failover group — so only Cartesia's filter keeps
them. They never reach the transcript.

Eleven Realtime voices its replies itself and writes its expressive tags into
the reply's transcript (`[friendly] Hello`, measured in #468). A lowercase
word or words in brackets is such a tag, as is one capitalised word (`[Happy]`,
also measured); `[1]` or `[Your Name]` is not. A tool call written out as text
(`[end_call()]`) is kept: the voice says it ("End call.", call 9160c705).

Expressive conversation's expression tags (#583: `[[laugh]]`, `[[pause 300]]`,
`<<warm>>`, `^^stressed^^`) are direction for the voice as well: a voice that
can perform them gets them intact, past the narration patterns that would turn
`[[laugh]]` into `[]`; any other voice, a failover backup included, only their
words. Like the voice tags, they never reach the transcript.
"""

import re
from collections.abc import Callable
from typing import Literal, get_args

from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.transforms.text_transform import TextTransform

_BRACKETED = re.compile(r"\[[^\[\]]*\]")
# Asterisks around text that ends a sentence: a narration, not emphasis.
_STARRED_SENTENCE = re.compile(r"\*[^*\n]*[.!?…]\s*\*")
# An unclosed bracket or an opening star (one followed by a non-space) that
# runs to the end of the sentence: a narration the aggregator split.
_OPEN_TO_END = re.compile(r"(\[[^\]]*|(?<!\S)\*(?=\S)[^*]*)$")
# A closing star or bracket left over from the sentence before.
_CLOSE_AT_START = re.compile(r"^\s*(\*(?!\S)|[^\[]*\])")
# Cartesia's SSML-style tags, the set pipecat strips from its word timestamps.
_VOICE_TAG = re.compile(r"<\s*/?\s*(?:emotion|speed|volume|break|spell)\b[^>]*>", re.I)
# Eleven Realtime's tags, as they arrive in its transcript.
_AUDIO_TAG = re.compile(r"\[(?:[A-Za-z][a-z]*|[a-z]+(?: [a-z]+)+)\]")
# Expressive conversation's expression tags, pipecat's syntax
# (`pipecat.expressive.formatter`): a `[[sound]]` or `[[pause N]]`, a
# `<<delivery>>`, and a pair of `^^` around stressed words (a lone `^^`, as in
# `2^^3`, is not one). A `<<delivery: words>>` span and a stress keep their
# words.
_EXPRESSION_SPAN = re.compile(r"<<[^<>:\n]+:\s*([^<>\n]*?)\s*>>")
_EXPRESSION_SPAN_WHOLE = re.compile(r"<<[^<>:\n]+:[^<>\n]*>>")
_STRESS = re.compile(r"\^\^([^\n]+?)\^\^")
_EXPRESSION_TAG = re.compile(r"\[\[[^\[\]\n]+\]\]|<<[^<>\n]+>>")


def _tidy(original: str, stripped: str) -> str:
    if stripped == original:
        return original
    return re.sub(r"\s{2,}", " ", stripped).strip()


def _without_expression_tags(text: str) -> str:
    words = _STRESS.sub(r"\1", _EXPRESSION_SPAN.sub(r"\1", text))
    return _EXPRESSION_TAG.sub("", words)


def _without_provider_tags(text: str) -> str:
    return _AUDIO_TAG.sub("", _VOICE_TAG.sub("", text))


def _strip_provider_tags(text: str) -> str:
    """`text` without Cartesia's or Eleven Realtime's tags only: what a voice
    that reads no tags heard before expression tags existed, `<<` and `^^`
    left as the ordinary text they are with the setting off."""
    return _tidy(text, _without_provider_tags(text))


def strip_expression_tags(text: str) -> str:
    """`text` without expression tags: only its words, spans' words included."""
    return _tidy(text, _without_expression_tags(text))


def strip_voice_tags(text: str) -> str:
    """`text` without Cartesia's inline tags (a `<spell>`'s content stays),
    Eleven Realtime's bracketed ones or expression tags: only the words, as a
    transcript, call record or webhook holds them."""
    return _tidy(text, _without_provider_tags(_without_expression_tags(text)))


def strip_stage_directions(text: str) -> str:
    """`text` without bracketed asides or starred sentences, and untouched —
    spacing included — when it has none."""
    stripped = text
    for pattern in (_BRACKETED, _STARRED_SENTENCE, _CLOSE_AT_START, _OPEN_TO_END):
        stripped = pattern.sub("", stripped)
    return _tidy(text, stripped)


ExpressionTags = Literal["off", "kept", "removed"]
"""What the transform does with expression tags: `off` — the agent's
`expressive_conversation` is off, and the transform is today's; `kept` — the
voice performs them; `removed` — the voice cannot, and hears only the words."""

# Stands in for a kept expression tag while the stage directions come out: no
# bracket, star or space in it for a narration pattern to catch.
_HELD = "\x00{}\x00"
_HELD_TAG = re.compile("\x00(\\d+)\x00")


def _keeping_expression_tags(strip: Callable[[str], str], text: str) -> str:
    """`strip(text)` with the expression tags in it left intact."""
    tags: list[str] = []

    def hold(match: re.Match[str]) -> str:
        tags.append(match.group(0))
        return _HELD.format(len(tags) - 1)

    held = _EXPRESSION_SPAN_WHOLE.sub(hold, text)
    held = _EXPRESSION_TAG.sub(hold, _STRESS.sub(hold, held))
    if not tags:
        return strip(text)
    return _HELD_TAG.sub(lambda m: tags[int(m.group(1))], strip(held))


def _strip_with(voice_tags: bool) -> Callable[[str], str]:
    """Today's transform: the stage directions out, and the provider tags too
    unless the voice reads them. Expression tags are not its business — the
    `kept` and `removed` modes deal with them around it — so with the setting
    off `<<`, `>>` and `^^` are spoken as before."""
    if voice_tags:
        return strip_stage_directions
    return lambda text: _strip_provider_tags(strip_stage_directions(text))


def _transform(voice_tags: bool, expression: ExpressionTags) -> TextTransform:
    strip = _strip_with(voice_tags)
    if expression == "kept":

        async def keeping(text: str, text_type: str | TextType) -> str:
            return _keeping_expression_tags(strip, text)

        return keeping
    if expression == "removed":

        async def removing(text: str, text_type: str | TextType) -> str:
            return strip(strip_expression_tags(text))

        return removing

    async def today(text: str, text_type: str | TextType) -> str:
        return strip(text)

    return today


# One function per combination, made once: two builds of one config compare
# equal.
_TRANSFORMS: dict[tuple[bool, str], TextTransform] = {
    (voice_tags, expression): _transform(voice_tags, expression)
    for voice_tags in (True, False)
    for expression in get_args(ExpressionTags)
}


def stage_direction_transform(
    *, voice_tags: bool = False, expression: ExpressionTags = "off"
) -> TextTransform:
    """`strip_stage_directions` as a pipecat TTS text transform, and
    `strip_voice_tags` unless the voice reads them (`voice_tags`).

    `expression` is how the agent's expression tags are treated: kept intact
    for a voice that performs them, removed for one that cannot (only their
    words spoken), and with the setting off left to today's handling. Pipecat
    takes the tags out ahead of every transform when the call has expressive
    conversation on; this makes sure of it for any text that reaches the
    voice without that step."""
    return _TRANSFORMS[(voice_tags, expression)]
