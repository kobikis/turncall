# Website demo

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Website demo

`turncall-demo` (`turncall/demo/`) runs agents from a JSON file over WebRTC with
**no database, Redis, project or carrier** — the website's talk-to-an-agent
button, a container per visitor. Same image, its own entrypoint; it speaks
pipecat's SmallWebRTC signaling on `POST`/`PATCH /connect` (`requestData.demo`
names the agent), plus `/agents`, `/ready` (503 busy or draining) and `/live`.
It authenticates nothing: what fronts it decides who calls.

- **`CallContext.records`** is what every call-scoped side effect asks — status,
  call events, transcript taps, tool invocations, the recording, turn metrics,
  the control channel, `call.ended`. False for an eval and for a call whose
  `session_factory` is None (`has_database`). `is_eval` is kept for what an eval
  does differently on purpose: the RTVI bridge, no hangup gate, no ambience, no
  missing-key check. A fake `CallContext` in a test needs both.
- With no database the keys are the platform's (`Credentials.from_settings`),
  knowledge bases are skipped, and `end_call` only asks for the goodbye
  (`tool_bridge._builtin_without_a_platform`) — the hangup gate ends the call as
  on any other. The other built-ins are refused.
- `demo/agents.py` refuses at boot, naming the agent and field, an agent with a
  tool other than `end_call`, a webhook tool, MCP, KBs, ambience or an avatar;
  `max_call_duration_seconds` is capped at `DEMO_MAX_CALL_SECONDS`. The file
  goes through agent acceptance's `demo` row first (#479,
  `agent_acceptance.accept_raw_config`: the whole schema, no event loop), which
  keeps inline `knowledge_bases` — the schema's dump used to drop them, so the
  KB refusal never fired.
- Calls run through `run_call` (#493) with no session factory: no row, no
  slot, nothing recorded, but counted for the drain, and SIGTERM drains as in
  the API.
- `tests/integration/test_demo_call.py`: an aiortc caller on the harness stubs,
  with DATABASE_URL and REDIS_URL pointing at nothing; fails on any error a
  `turncall` logger records.

A WebRTC call's first message waits for the peer (`CallSession`, on
`on_client_connected`): pipecat drops audio written before the connection is
up, so a greeting that beat ICE + DTLS played to nobody.
