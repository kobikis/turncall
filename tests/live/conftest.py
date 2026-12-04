"""Credential gating for the live suite.

A missing key is a skip, never a failure: these run on a developer's machine
with a .env, and in CI with none.
"""

import os

import pytest
from dotenv import load_dotenv

load_dotenv()


def require(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        pytest.skip(f"{name} is not set")
    return value


@pytest.fixture
def openai_key() -> str:
    return require("OPENAI_API_KEY")


@pytest.fixture
def anthropic_key() -> str:
    return require("ANTHROPIC_API_KEY")


@pytest.fixture
def google_key() -> str:
    return require("GOOGLE_API_KEY")


@pytest.fixture
def typesafe_key() -> str:
    """Jev, the eval judge's classifier (#141). Also needs the `evals-jev`
    extra, which the base install deliberately does not carry."""
    key = require("TYPESAFE_API_KEY")
    pytest.importorskip(
        "pipecat.classifiers.typesafe.jev.classifier",
        reason="the 'evals-jev' extra is not installed",
    )
    return key


@pytest.fixture
def xai_key() -> str:
    return require("XAI_API_KEY")


@pytest.fixture
def deepgram_key() -> str:
    return require("DEEPGRAM_API_KEY")


@pytest.fixture
def elevenlabs_key() -> str:
    return require("ELEVENLABS_API_KEY")


@pytest.fixture
def assemblyai_key() -> str:
    return require("ASSEMBLYAI_API_KEY")


@pytest.fixture
def telnyx_key() -> str:
    return require("TELNYX_API_KEY")


@pytest.fixture
def built_live_models(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The model every S2S service a test builds was given, so a run on the
    default can say which model it actually reached."""
    from turncall.orchestrator import s2s_config

    built: list[str] = []
    create = s2s_config.create_s2s_service

    def _recording(*args: object, **kwargs: object) -> object:
        service = create(*args, **kwargs)  # type: ignore[arg-type]
        built.append(service._settings.model)
        return service

    monkeypatch.setattr(s2s_config, "create_s2s_service", _recording)
    return built
