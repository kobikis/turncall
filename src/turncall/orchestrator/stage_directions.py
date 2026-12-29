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
`<<warm>>`, `^^stressed^^`) are direction for the voice as well. Pipecat's
TTS service takes them out of the reply before any text transform runs and
writes them in the voice's own markup, or drops them for a voice that cannot
perform them (ADR-0038's review), so the transform below never sees one. Like
the voice tags, they never reach the transcript.
"""

import re

from pipecat.utils.string import match_endofsentence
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


def _sentences(text: str) -> list[str]:
    """`text` cut where the TTS aggregator cuts it, with pipecat's own
    end-of-sentence matcher (so not at "Dr."); each piece keeps the spacing
    before it, so joining them gives `text` back."""
    pieces: list[str] = []
    rest = text
    while rest.strip():
        end = match_endofsentence(rest)
        if not end or not rest[end:].strip():
            break
        pieces.append(rest[:end])
        rest = rest[end:]
    return [*pieces, rest] if rest else pieces


def _without_narration(text: str) -> str:
    """`strip_stage_directions` over a whole reply, a sentence at a time as
    the TTS aggregator hands them to it: across sentences, a starred
    sentence's pattern would run from one sentence's emphasis to the next
    one's opening star. A reply with no narration comes back untouched,
    paragraph breaks included."""
    sentences = _sentences(text)
    heard = [strip_stage_directions(s.strip()) for s in sentences]
    if heard == [s.strip() for s in sentences]:
        return text
    return " ".join(s for s in heard if s)


def strip_voice_tags(text: str, *, narration_spoken: bool = False) -> str:
    """`text` without Cartesia's inline tags (a `<spell>`'s content stays),
    Eleven Realtime's bracketed ones or expression tags, and without the
    narration the TTS transform leaves unspoken (#594): only the words the
    caller heard, as a transcript, call record or webhook holds them.

    `narration_spoken` is for a voice that speaks the reply's text itself (an
    S2S model): no transform ran, so a bracketed tool call (`[end_call()]`)
    or `[1]` was heard and stays."""
    words = _without_expression_tags(text)
    if not narration_spoken:
        words = _without_narration(words)
    return _tidy(text, _without_provider_tags(words))


def strip_stage_directions(text: str) -> str:
    """`text` without bracketed asides or starred sentences, and untouched —
    spacing included — when it has none."""
    stripped = text
    for pattern in (_BRACKETED, _STARRED_SENTENCE, _CLOSE_AT_START, _OPEN_TO_END):
        stripped = pattern.sub("", stripped)
    return _tidy(text, stripped)


async def _keeping_voice_tags(text: str, text_type: str | TextType) -> str:
    return strip_stage_directions(text)


async def _stripping_voice_tags(text: str, text_type: str | TextType) -> str:
    """With expressive conversation off, `<<`, `>>` and `^^` are ordinary text
    and spoken as before: only the provider tags come out."""
    spoken = strip_stage_directions(text)
    return _tidy(spoken, _without_provider_tags(spoken))


def stage_direction_transform(*, voice_tags: bool = False) -> TextTransform:
    """`strip_stage_directions` as a pipecat TTS text transform, and
    `strip_voice_tags` unless the voice reads them (`voice_tags`). The same
    function every time, so two builds of one config compare equal.

    Expression tags are not its business: with expressive conversation on,
    pipecat's `ExpressionFormatter` hands it only the words between them."""
    return _keeping_voice_tags if voice_tags else _stripping_voice_tags
