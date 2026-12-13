"""Real WebRTC calls to Nonna Procedures, cascade and S2S, on the running local stack.

Nonna Procedures is Nonna with a `table_reservation` procedure (on request:
party size → date and time → name → phone, read back → dietary → read-back →
invite → book) and two skills from her project's skill library. Procedures and
skills are cascade only: on S2S TurnCall skips both with a warning, so the S2S
case pins that she still takes the call and that nothing of either runs —
the day S2S gains them, it says so.

Cascade comes through the agent backend's call-init (:9019), as the builder's
Test tab calls her; S2S is her stored config switched to `pipeline_mode: "s2s"`,
served by the test's own call-init. Every call backs out at the read-back:
confirming would book a real calendar event (and, while builder-api#142 stands,
fail into a transfer to the host).

Needs, in `.env`: NONNA_PROCEDURES_API_KEY (her project's key),
NONNA_PROCEDURES_CALL_INIT_SECRET (her backend's call_init_secret in the builder
database), DEEPGRAM_API_KEY. Her project redacts phone numbers, so nothing here
reads digits back from a transcript.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import pytest
from tests.live.test_live_webrtc_nonna import (
    Route,
    Stack,
    assert_she_hung_up,
    nonna_call,
    s2s_call_init,
    stack_from_env,
)

pytestmark = [pytest.mark.live, pytest.mark.asyncio]

AGENT_ID = os.environ.get(
    "NONNA_PROCEDURES_AGENT_ID", "d3e7728b-4d2e-4cb7-98c4-7a03eed43cb1"
)
ANY = ("",)  # her next reply, whatever it says


@pytest.fixture
def stack() -> Stack:
    return stack_from_env("NONNA_PROCEDURES", "NONNA_PROCEDURES_API_KEY", 9019)


@pytest.fixture(params=["cascade", "s2s"])
async def route(request, stack: Stack) -> AsyncIterator[Route]:
    if request.param == "cascade":
        yield Route(stack.call_init, stack.call_init_secret)
        return
    async with s2s_call_init(stack, AGENT_ID) as s2s:
        yield s2s


# Each caller line, and the words the procedure's next step should put in her
# reply. Only cascade holds her to them: on S2S nothing tells her the order.
BOOKING = [
    ("I'd like to book a table, please.", ("how many", "guests", "people", "party")),
    ("Four people.", ("day", "date", "when", "time")),
    ("This Friday at eight in the evening.", ("name",)),
    ("Smith.", ("phone", "number")),
    # Her read-back of the number: the digits arrive redacted as <PHONE_NUMBER>.
    (
        "Zero five four, one two three, four five six seven.",
        ("phone_number", "right", "correct"),
    ),
    ("Yes, that's right.", ("allerg", "dietary")),
    ("No allergies.", ("confirm", "correct", "right")),
]
NOT_YET = "Actually, let me check with my wife first and call back. Goodbye!"
PATH = ["party_size", "date_time", "guest_name", "phone", "dietary", "read_back"]


async def test_she_books_up_to_the_read_back(stack: Stack, route: Route) -> None:
    cascade = route.mode == "cascade"
    lines = [line for line, _ in BOOKING]
    async with nonna_call(stack, route, [*lines, NOT_YET]) as talk:
        for line, next_step in BOOKING:
            read_back = await talk.ask(line, next_step if cascade else ANY)
        ended, tools = await talk.hang_up_with(NOT_YET)

    if cascade:
        for detail in (("four", "4"), ("friday",), ("eight", "8"), ("smith",)):
            assert any(word in read_back for word in detail), (detail, read_back)
        [reservation] = ended["procedures"]
        assert reservation["name"] == "table_reservation"
        assert reservation["path"] == PATH, reservation
        assert reservation["refused_moves"] == 0, reservation
        assert not reservation["completed"], reservation
        assert_she_hung_up(ended, tools, allowed={"move_to_step", "query_knowledge"})
    else:
        assert ended["procedures"] == [], ended["procedures"]
        assert_she_hung_up(ended, tools, allowed={"query_knowledge"})


SUSHI = "Do you have sushi?"
GOODBYE = "That's all, thank you. Goodbye!"


async def test_she_answers_the_menu(stack: Stack, route: Route) -> None:
    async with nonna_call(stack, route, [SUSHI, GOODBYE]) as talk:
        sushi = await talk.ask(SUSHI, ("sushi", "roll", "nigiri", "sashimi"))
        ended, tools = await talk.hang_up_with(GOODBYE)

    assert not any(no in sushi for no in ("don't", "do not", "no sushi")), sushi
    assert "query_knowledge" in tools, tools
    loaded = {s["skill"] for s in ended["skills"] or [] if s["loaded"]}
    if route.mode == "cascade":
        # Her prompt: load the menu guide before answering about the food.
        assert "nonna_menu_guide" in loaded, ended["skills"]
        allowed = {"load_skill", "query_knowledge", "move_to_step"}
    else:
        assert loaded == set(), ended["skills"]
        allowed = {"query_knowledge"}
    assert_she_hung_up(ended, tools, allowed=allowed)
