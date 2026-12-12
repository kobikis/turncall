"""What a `deepgram` LLM config cannot run as, and what training it opts out of (#571).

Deepgram-hosted models (`/v1/think`) on the `deepgram` account. One rule,
applied by agent acceptance (#474, #481) to every config that runs and by the
API schema in the same words; the build assumes it passed. Imports no pipecat,
so API validation and the text path load none (#389).

The training opt-out is the owner's decision (2026-12-12): every request opts
out of Deepgram's Model Improvement Program, with no setting to change it.
`think-fast` is the one model Deepgram always keeps in the program, and it
rejects the opt-out, so it is the one model sent nothing. `mip_opt_out` is the
single place that says so, for the voice route and the text route alike.
"""

from typing import Any, Protocol

from turncall.services.llm_models import resolve_llm_model

PROVIDER = "deepgram"
# Deepgram keeps this model in its Model Improvement Program whatever a
# request says, and answers 400 to `mip_opt_out: true` on it.
ALWAYS_IN_PROGRAM = "think-fast"


class LLMSettings(Protocol):
    """What the rule reads: the API's LLM schema and the domain's LLMConfig."""

    @property
    def base_url(self) -> str | None: ...

    @property
    def reasoning_effort(self) -> str | None: ...


def mip_opt_out(model: str) -> bool | None:
    """The `mip_opt_out` a request for `model` carries: True, or None (send
    nothing) for the model Deepgram always keeps in the program."""
    return None if model == ALWAYS_IN_PROGRAM else True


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


def program_warning(field: str, model: str) -> dict[str, Any] | None:
    """The read's warning for a model that is always in Deepgram's Model
    Improvement Program, or None. `model` is the resolved one."""
    if mip_opt_out(model) is not None:
        return None
    return {
        "code": "model_improvement_program",
        "message": (
            f"{field}: '{model}' requests go into Deepgram's Model Improvement "
            "Program: Deepgram always keeps this model in it and it cannot "
            "be opted out. Name another model to opt out."
        ),
        "model": model,
        "field": field,
    }


def program_warnings(llm: Any) -> list[dict[str, Any]]:
    """`program_warning` for `llm.model` and each `llm.failover[i].model` on
    `deepgram`. An unset model is the house model, which is `think-fast`."""
    members = [("llm.model", llm)] + [
        (f"llm.failover[{i}].model", entry) for i, entry in enumerate(llm.failover)
    ]
    warnings = []
    for field, member in members:
        if member.provider != PROVIDER:
            continue
        model = resolve_llm_model(PROVIDER, member.model, base_url=member.base_url)
        if (warning := program_warning(field, model)) is not None:
            warnings.append(warning)
    return warnings
