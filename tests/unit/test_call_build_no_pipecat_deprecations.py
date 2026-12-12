"""A cascade call's build uses nothing pipecat has deprecated (pipecat 1.14).

The eval path has its own pins (`test_eval_no_pipecat_deprecations.py`); this
is the call's half: every TTS provider and the tools schema, the two places
1.14's deprecations reached (`text_filters`, `pipecat.adapters.schemas`). In a
child process, because a deprecated module warns once, on its first import, and
in this one an earlier test may already have imported it. Matched on pipecat's
own template, so the third-party warnings its imports raise are not counted —
nor `PIPECATS_OWN`, deprecations pipecat sets off inside itself.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.unit

# pipecat 1.14's `tts_service.py` subclasses its own deprecated
# `AudioContextTTSService` at import: nothing TurnCall calls.
#
# `OpenAITTSService` is deprecated since pipecat 1.18 (OpenAI shuts the Speech
# API down on 2027-01-06) and TurnCall still builds it for `tts.provider:
# "openai"`. ADR-0037: moving it to `OpenAIRealtimeTTSService` is #555's work,
# and #555 deletes it from this list.
PIPECATS_OWN = ("`AudioContextTTSService`", "`OpenAITTSService`")

_SCRIPT = textwrap.dedent(
    """
    import warnings
    from loguru import logger
    # 1.18 warns (a loguru warning, not a Python one) of a setting passed
    # straight to a service's constructor, which it then ignores.
    logger.remove()
    logger.add(
        lambda m: print("MISPLACED:", m.record["message"]),
        level="WARNING",
        filter=lambda r: "passed to the constructor" in r["message"],
    )
    warnings.simplefilter("always")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from tests.conftest import creds
        from turncall.domain.models import AgentConfig, TTSConfig
        from turncall.orchestrator import pipeline_factory

        import asyncio

        keys = creds(
            "x", anthropic="x", openrouter="x", google="x", deepgram="x",
            elevenlabs="x", cartesia="x", assemblyai="x", xai="x",
        )

        async def build_services():
            for provider in ("deepgram", "elevenlabs", "openai", "cartesia", "xai"):
                config = AgentConfig(tts=TTSConfig(provider=provider))
                pipeline_factory._create_tts_service(config, keys)
            for stt in ("deepgram", "openai", "elevenlabs", "cartesia", "assemblyai", "xai"):
                pipeline_factory._create_stt_service(
                    AgentConfig.model_validate({"stt": {"provider": stt}}), keys
                )
            for llm in ("openai", "anthropic", "google", "xai"):
                pipeline_factory._create_llm_service(
                    AgentConfig.model_validate({"llm": {"provider": llm}}), keys
                )

        asyncio.run(build_services())
        tool = {
            "name": "lookup",
            "description": "Look a customer up.",
            "parameters_schema": {"type": "object", "properties": {}},
            "webhook_url": "https://example.com/tool",
        }
        schema = pipeline_factory._build_tools_schema(
            AgentConfig.model_validate({"tools": [tool]})
        )
        assert schema is not None
    from pipecat.utils.deprecation import DEPRECATION_MESSAGE_RE
    for w in caught:
        if DEPRECATION_MESSAGE_RE.search(str(w.message)):
            print("DEPRECATED:", w.message)
    print("built")
    """
)


def test_building_a_cascade_call_warns_of_no_pipecat_deprecation() -> None:
    done = subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1", "CARTESIA_API_KEY": "x"},
    )
    assert "built" in done.stdout, done.stderr
    ours = [
        line
        for line in done.stdout.splitlines()
        if line.startswith("DEPRECATED:") and not any(n in line for n in PIPECATS_OWN)
    ]
    assert ours == [], done.stdout
    # A setting handed to a constructor is ignored, so the voice would not be
    # the one the agent names: it goes on `settings=`.
    misplaced = [
        line for line in done.stdout.splitlines() if line.startswith("MISPLACED:")
    ]
    assert misplaced == [], done.stdout
