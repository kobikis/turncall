"""What a `deepgram` LLM config cannot run as, and what training it opts out of (#571).

Deepgram-hosted models (`/v1/think`) on the `deepgram` account. One rule,
applied by agent acceptance (#474, #481) to every config that runs and by the
API schema in the same words; the build assumes it passed. Imports no pipecat,
so API validation and the text path load none (#389).

The training opt-out is the owner's decision (2026-12-12): every request opts
out of Deepgram's Model Improvement Program, `think-fast` (the house model)
included, with no setting to change it. `MIP_OPT_OUT` is the single place that
says so, for the voice route and the text route alike.
"""

from typing import Protocol

PROVIDER = "deepgram"
# Sent on every Deepgram LLM request, whatever the model (owner, 2026-12-12).
MIP_OPT_OUT = True


class LLMSettings(Protocol):
    """What the rule reads: the API's LLM schema and the domain's LLMConfig."""

    @property
    def base_url(self) -> str | None: ...

    @property
    def reasoning_effort(self) -> str | None: ...


def llm_refusal(llm: LLMSettings) -> str | None:
    """Why a `deepgram` LLM config cannot run as written, or None.

    `reasoning_effort` follows the xai rule: unset sends nothing, and a value
    Deepgram refuses would be named here. None is refused today.
    """
    if llm.base_url:
        # The route calls Deepgram's own endpoint; one elsewhere would be
        # sent the project's Deepgram key.
        return "base_url is not supported for the deepgram provider"
    return None
