"""Deepgram STT sends `redact_usage` for a project with redaction on (#572).

`redact_usage` keeps keyterms and the like out of Deepgram's own usage records.
It is the project's redaction setting reaching the STT at build: on for Nova,
for Flux (owning the turn and following Smart Turn) and for every Deepgram
member of an `stt.failover` group; absent when redaction is off.
"""

from uuid import uuid4

import pytest

from tests.conftest import creds
from turncall.domain.models import AgentConfig, STTConfig
from turncall.orchestrator.failover import FailoverSTT
from turncall.orchestrator.pipeline_builder import redacts_usage
from turncall.orchestrator.pipeline_factory import _create_stt_stage
from turncall.services import redaction

pytestmark = pytest.mark.unit

NOVA = STTConfig(model="nova-3-general", keyterms=["Acme"])
FLUX = STTConfig(model="flux-general-en", keyterms=["Acme"])
FLUX_FOLLOWING = STTConfig(
    model="flux-general-en", keyterms=["Acme"], flux_turns="smart_turn"
)


def _stage(stt: STTConfig, *, redact_usage: bool):
    return _create_stt_stage(
        AgentConfig(stt=stt),
        creds(deepgram="dg-test"),
        sample_rate=8000,
        redact_usage=redact_usage,
    )


def _sent(service) -> object:
    """What the service will put on Deepgram's request."""
    return service._settings.redact_usage


@pytest.mark.parametrize("stt", [NOVA, FLUX, FLUX_FOLLOWING], ids=lambda s: s.model)
class TestAService:
    def test_redaction_on_sends_redact_usage(self, stt: STTConfig) -> None:
        assert _sent(_stage(stt, redact_usage=True)) is True

    def test_redaction_off_leaves_the_request_alone(self, stt: STTConfig) -> None:
        assert _sent(_stage(stt, redact_usage=False)) is None

    def test_redaction_on_beats_a_redact_usage_in_extra(self, stt: STTConfig) -> None:
        mine = stt.model_copy(update={"extra": {"redact_usage": False}})
        assert _sent(_stage(mine, redact_usage=True)) is True


class TestFailoverMembers:
    def _members(self, *, redact_usage: bool):
        stt = NOVA.model_copy(update={"failover": [FLUX, FLUX_FOLLOWING]})
        # Flux owning the turn cannot share a group with Nova (#204): the
        # builder is what we exercise, acceptance is what refuses it.
        group = _stage(stt, redact_usage=redact_usage)
        assert isinstance(group, FailoverSTT)
        return group.services

    def test_every_deepgram_member_sends_it(self) -> None:
        members = self._members(redact_usage=True)
        assert [_sent(m) for m in members] == [True, True, True]

    def test_none_does_with_redaction_off(self) -> None:
        for member in self._members(redact_usage=False):
            assert _sent(member) is None


class TestTheBuildReadsThePolicyLikeTheRestOfTheCall:
    async def test_a_cached_policy_decides_and_no_session_is_opened(self) -> None:
        project = uuid4()
        redaction.remember_policy(project, redaction.policy_of(True, None))

        def refuse():
            raise AssertionError("the cache should have answered")

        assert await redacts_usage(refuse, project) is True

    async def test_a_cached_off_policy_is_off(self) -> None:
        project = uuid4()
        redaction.remember_policy(project, None)
        assert await redacts_usage(lambda: None, project) is False

    async def test_a_call_with_no_database_redacts_nothing(self) -> None:
        assert await redacts_usage(None, uuid4()) is False

    def test_it_never_loads_the_detector(self) -> None:
        import sys

        assert "presidio_analyzer" not in sys.modules
