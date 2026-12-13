"""Deepgram-hosted LLMs as TurnCall builds them for a voice call (#571).

Imports pipecat at module level, so the pipeline factory imports it only when
it builds a `deepgram` agent's LLM.
"""

from typing import Any

from pipecat.services.deepgram.llm import DeepgramLLMService

from turncall.orchestrator.deepgram_llm_config import mip_opt_out


class WarmableDeepgramLLM(DeepgramLLMService):
    """Deepgram's service, which can say what its warm-up request is.

    `/v1/think` has no output limit and refuses any field it does not take,
    so the warm-up (`llm_warm_up`) cannot cap itself at one token the way an
    OpenAI-compatible one does: it streams, and ends the stream once the
    response has started. It opts out of the program as every request does.
    """

    def warm_up_request(self, prompt: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._settings.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Hi"},
            ],
            "stream": True,
        }
        if self._mip_opt_out is not None:
            request["extra_body"] = {"mip_opt_out": self._mip_opt_out}
        return request


def create_deepgram_llm(
    *,
    api_key: str | None,
    model: str,
    temperature: float,
    reasoning_effort: str | None,
    system_instruction: str,
) -> WarmableDeepgramLLM:
    """The voice call's Deepgram LLM, on the `deepgram` account's key.

    What `deepgram_llm_config.llm_refusal` names never gets here: agent
    acceptance refuses it for every config that runs (#481).

    `max_tokens` is not a setting: `/v1/think` has no output limit and pipecat
    warns on every turn about one that is set. Reasoning effort is sent only
    when the agent set one. `mip_opt_out` is True on every model but
    `think-fast`, which Deepgram keeps in the program and refuses it on; it
    belongs to the service, so a failover member and `warm_up` carry it too.
    """
    si = {"system_instruction": system_instruction} if system_instruction else {}
    effort = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    return WarmableDeepgramLLM(
        api_key=api_key or "",
        mip_opt_out=mip_opt_out(model),
        settings=WarmableDeepgramLLM.Settings(
            model=model, **si, temperature=temperature, **effort
        ),
    )
