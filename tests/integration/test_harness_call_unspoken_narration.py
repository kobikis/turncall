"""A transcript holds only the words the caller could hear (#594).

Over the running app: an inbound Twilio call whose agent replies with
expression tags and the narration the voice never speaks — a bracketed aside
and a starred sentence. The transcript endpoint and the `call.ended` payload
(and so the post-call analysis, which reads the same transcript) hold the
spoken words and nothing else.
"""

import pytest

from tests.harness import HARNESS_AGENT, Script, place_inbound_call, run_app

pytestmark = pytest.mark.integration

REPLY = (
    "<<warm>> Sure [[laugh]] I can help. [Ending the call...] "
    "*Hanging up now.* Goodbye!"
)
HEARD = "Sure I can help. Goodbye!"


async def test_the_transcript_holds_only_the_spoken_words(monkeypatch):
    script = Script(caller=("Can you help me?",), agent=(REPLY,))
    async with run_app(
        script, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        number = await app.bind_number(
            await app.create_agent({**HARNESS_AGENT, "first_message": "Hello."})
        )
        call = await place_inbound_call(
            app.carrier, app.api, from_number="+15550001234", to_number=number
        )
        await call.wait_for_agent_speech(1)
        await call.say(400)
        await call.wait_for_agent_speech(2)
        await call.hang_up()
        ended = await app.sink.wait_for("call.ended")
        transcript = (await app.api.get(f"/v1/calls/{call.call_id}/transcript")).json()[
            "data"
        ]

    recorded = [e["text"] for e in transcript["entries"] if e["role"] == "assistant"]
    assert recorded == ["Hello.", HEARD], recorded
    delivered = [
        t["text"] for t in ended["payload"]["transcript"] if t["role"] == "agent"
    ]
    assert delivered == ["Hello.", HEARD], delivered
