"""Deepgram-hosted LLMs, `llm.provider: "deepgram"`, against Deepgram itself (#571).

The unit suite mocks the client, so this is what says `/v1/think` accepts what
TurnCall sends: the voice service (pipecat's) and the text route, on
`think-fast` (no opt-out sent) and on a model that takes `mip_opt_out`.

Live: needs DEEPGRAM_API_KEY. Skipped without one.
"""

from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import ErrorFrame, LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from tests.conftest import creds

from turncall.domain.models import AgentConfig, LLMConfig
from turncall.orchestrator.pipeline_factory import _create_llm_service
from turncall.services.credentials import Credentials
from turncall.services.llm_text import complete_text

pytestmark = [pytest.mark.live, pytest.mark.asyncio]


@pytest.mark.parametrize("model", ["", "think-medium"])
async def test_voice_answers(deepgram_key: str, model: str) -> None:
    config = AgentConfig(llm=LLMConfig(provider="deepgram", model=model))
    service = _create_llm_service(
        config, creds(deepgram=deepgram_key), system_instruction="Answer in one word."
    )
    service.push_frame = AsyncMock()
    context = LLMContext(messages=[{"role": "user", "content": "Say hello."}])

    await service.process_frame(
        LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
    )

    pushed = [c.args[0] for c in service.push_frame.await_args_list]
    errors = [f for f in pushed if isinstance(f, ErrorFrame)]
    assert not errors, f"{service._settings.model}: {errors[0].error}"
    assert "".join(f.text for f in pushed if isinstance(f, LLMTextFrame)).strip()


@pytest.mark.parametrize("model", ["", "think-medium"])
async def test_text_answers(deepgram_key: str, model: str) -> None:
    result = await complete_text(
        LLMConfig(provider="deepgram", model=model),
        [
            {"role": "system", "content": "Answer in one word."},
            {"role": "user", "content": "Say hello."},
        ],
        credentials=Credentials(platform={"deepgram": deepgram_key}),
    )

    assert result.text.strip()
