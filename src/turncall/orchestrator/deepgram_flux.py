"""Deepgram Flux: the STT that can decide when the caller's turn is over (#204).

Flux is a Deepgram model family (`flux-general-en`, `flux-general-multi`) on its
own endpoint (`/v2/listen`), so pipecat serves it with its own service. Naming a
`flux-*` model on the `deepgram` provider is the whole opt-in: same account,
same key, no new config field.

Who ends the turn is `stt.flux_turns` (#503), on the Flux entry itself:

- **`flux` (the default): Flux owns end-of-turn.** It reports StartOfTurn and
  EndOfTurn itself, as proposals the user aggregator resolves (pipecat's
  `ExternalUserTurnStrategies`), so the turn ends when Flux says it did. Smart
  Turn is not built whatever `smart_turn_detection` says: its stop strategy
  would hold every turn for a verdict of its own after Flux had already given
  one — the same serial stacking that once put end-of-turn 1.8s after the
  caller stopped, when VAD and Smart Turn each waited in turn.
  `silence_timeout_ms` is not read either; Flux's own `eot_threshold` /
  `eot_timeout_ms` are the knobs, through `stt.extra`.
- **`smart_turn`: Flux follows Smart Turn.** Flux only transcribes: VAD and
  Smart Turn decide the turn as on any other STT, and each VAD stop asks Flux
  to finalize what it has heard (pipecat's `vad_force_turn_endpoint`). Its
  `eot_threshold` is pinned at 1.0, so Flux never ends a turn on its own
  confidence — only on that request, or on `eot_timeout_ms`. It needs
  `smart_turn_detection: true` and no `eager_eot_threshold` (pipecat raises on
  the prediction beside pipeline-driven turns): both refused by
  `flux_turns_refusal`.

An opt-in field rather than `smart_turn_detection`: that one defaults to true
and every stored agent holds it, so reading it would have moved every existing
Flux agent onto Smart Turn.

`eager_eot_threshold` in `stt.extra` turns on the speculative reply: Flux's
EagerEndOfTurn starts the LLM while the turn is still open, and pipecat's LLM
holds what it writes until EndOfTurn confirms it — or drops it on TurnResumed.
A speculative tool call is withdrawn rather than run, so `end_call` cannot fire
on a guess. The cost is one inference per guess Flux takes back.

VAD stays, at pipecat's 0.2s, and decides nothing. It is what pipecat's latency
observer measures from (the caller's actual silence), so without it a Flux call
would record no `metrics.turn` at all; it also keeps the user-speaking signal
the idle guard reads.
"""

from typing import Any

from loguru import logger

_FLUX_PREFIX = "flux"


def is_flux(model: str) -> bool:
    """Whether a resolved Deepgram model name is a Flux model."""
    return str(model).startswith(_FLUX_PREFIX)


# Under `flux_turns: smart_turn`, `eot_threshold` at its ceiling: Flux
# commits a turn only when asked (ForceEndTurn) or after `eot_timeout_ms`.
PIPELINE_EOT_THRESHOLD = 1.0

# Under `flux_turns: smart_turn`, the VAD stop window: each stop asks Flux to
# finalize, and asked after 0.2 s of silence (Smart Turn's usual window) Flux
# dropped short utterances whole. Measured 2026-12-04 replaying call
# 1394fb27's caller audio through Flux, 11 utterances: at 0.2 s 9 transcripts,
# two questions lost entirely, twice in a row; at 0.3 and 0.4 s 10, one lost
# or cut to its last word; at 0.5 s all 11, twice, the same as Flux deciding
# its own turns. Smart Turn still decides the turn, 0.3 s later.
PIPELINE_VAD_STOP_SECS = 0.5


FLUX_TURNS = ("flux", "smart_turn")


def _on_flux(stt: Any) -> bool:
    return bool(stt.provider == "deepgram" and is_flux(stt.model))


def follows_smart_turn(stt: Any) -> bool:
    """Whether this STT config is Flux handed to Smart Turn (#503)."""
    return _on_flux(stt) and stt.flux_turns == "smart_turn"


def owns_turn(stt: Any) -> bool:
    """Whether this STT config decides when the caller's turn is over: a Flux
    model not handed to Smart Turn (#204, #503)."""
    return _on_flux(stt) and stt.flux_turns != "smart_turn"


def flux_turns_refusal(
    stt: Any, *, smart_turn_detection: bool
) -> tuple[str, str] | None:
    """The first STT entry whose `flux_turns` cannot run, as (field, reason):
    the agent's `stt`, then each failover entry, which is a whole config of its
    own. Applied by agent acceptance and the API schema (#503)."""
    members = [("stt", stt)] + [
        (f"stt.failover[{i}]", entry) for i, entry in enumerate(stt.failover)
    ]
    for name, entry in members:
        field = f"{name}.flux_turns"
        if entry.flux_turns not in FLUX_TURNS:
            return field, f"{field} must be one of {', '.join(FLUX_TURNS)}"
        if entry.flux_turns == "flux":
            continue
        if not _on_flux(entry):
            return field, (
                f"{field} 'smart_turn' is for a Deepgram Flux model (flux-*); "
                "every other STT already follows Smart Turn"
            )
        if not smart_turn_detection:
            return field, (
                f"{field} 'smart_turn' needs smart_turn_detection: true — "
                "Smart Turn is what ends the turn"
            )
        if is_eager(entry.extra):
            return field, (
                f"{field} 'smart_turn' cannot take {name}.extra."
                "eager_eot_threshold: the prediction is Flux's end of turn, "
                "which Smart Turn replaces"
            )
    return None


# Turn handling is chosen once, at build, from the primary STT (#204): a Flux
# model that owns the turn ends turns itself, every other member needs VAD +
# Smart Turn. After a failover switch across that line nothing would end the
# caller's turns but pipecat's 5s timeout, so a group's members all own the
# turn or none does — a Flux model that follows Smart Turn (#503) shares a
# group with any model. Refused by agent acceptance for every config that runs
# (#481) and by the API schema, in these words.
MIXED_FLUX_GROUP = (
    "stt.failover cannot mix a Deepgram Flux model (flux-*) that decides the "
    "caller's turn with STT models that do not: a switch between them would "
    "leave every turn waiting on a 5s timeout. Set flux_turns to 'smart_turn' "
    "on each Flux entry to have Flux follow Smart Turn, or keep the group all "
    "Flux"
)


def mixes_flux(stt: Any) -> bool:
    """Whether an STT config and its failover entries disagree on who ends
    the caller's turn."""
    return len({owns_turn(entry) for entry in (stt, *stt.failover)}) > 1


def is_eager(settings: dict[str, Any]) -> bool:
    """Whether the agent asked Flux for its predicted end of turn."""
    return settings.get("eager_eot_threshold") is not None


def create_flux_stt(
    *,
    api_key: str,
    settings: dict[str, Any],
    sample_rate: int,
    interruptions: bool,
    follows_smart_turn: bool,
) -> Any:
    """The Flux service, with `settings` mapped onto its declared fields.

    Flux builds its connection URL from declared settings only — its `extra`
    is never sent — so a key in `stt.extra` naming one of them
    (`eot_threshold`, `eot_timeout_ms`, `eager_eot_threshold`, `min_confidence`,
    `language_hints`, ...) is set as that field, and any other is reported
    rather than silently lost.

    `follows_smart_turn` builds pipeline-driven Flux (#503): each VAD stop asks
    it to finalize, and `eot_threshold` is pinned at 1.0 so it ends no turn of
    its own — an `eot_threshold` in `stt.extra` is reported and replaced.
    """
    from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService

    if follows_smart_turn:
        given = settings.get("eot_threshold")
        if given is not None and given != PIPELINE_EOT_THRESHOLD:
            logger.warning(
                "Deepgram Flux follows Smart Turn: eot_threshold {given} in "
                "stt.extra is replaced by {pinned}",
                given=given,
                pinned=PIPELINE_EOT_THRESHOLD,
            )
        settings = {**settings, "eot_threshold": PIPELINE_EOT_THRESHOLD}
    resolved = DeepgramFluxSTTService.Settings.from_mapping(settings)
    if resolved.extra:
        logger.warning(
            "Deepgram Flux ignores stt.extra keys it does not declare: {keys}",
            keys=sorted(resolved.extra),
        )
    return DeepgramFluxSTTService(
        api_key=api_key,
        sample_rate=sample_rate,
        # What Flux recommends to the aggregator. TurnCall passes its own
        # strategies (below), so this only keeps the two in agreement — a
        # disagreement is what pipecat warns about. pipecat ignores it, with a
        # warning when false, once the pipeline drives the turns.
        should_interrupt=interruptions or follows_smart_turn,
        vad_force_turn_endpoint=follows_smart_turn,
        # Without it the threshold only makes Flux send predictions nobody
        # answers. Never beside pipeline-driven turns, where pipecat raises:
        # acceptance refuses the pair (`flux_turns_refusal`).
        enable_eager_end_of_turn=is_eager(settings),
        settings=resolved,
    )


def flux_turn_strategies(*, interruptions: bool, eager: bool = False) -> Any:
    """Turn start and end both Flux's: its StartOfTurn interrupts the agent
    (unless barge-in is off), its EndOfTurn ends the caller's turn — and with
    `eager`, its EagerEndOfTurn starts the reply that EndOfTurn releases.

    Passed explicitly rather than left to the service's recommendation: with no
    strategies given, the aggregator starts on pipecat's defaults — VAD plus a
    freshly loaded Smart Turn model — until the recommendation arrives.
    """
    from pipecat.turns.user_turn_strategies import (
        EagerUserTurnStrategies,
        ExternalUserTurnStrategies,
    )

    logger.info("Deepgram Flux owns end-of-turn; Smart Turn is not built")
    strategies = EagerUserTurnStrategies if eager else ExternalUserTurnStrategies
    return strategies(enable_interruptions=interruptions)
