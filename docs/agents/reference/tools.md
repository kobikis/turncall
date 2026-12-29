# Tools

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Tools

### Built-in Tools
| Name | Description | Parameters |
|------|-------------|------------|
| `end_call` | Terminate the call — after the agent's goodbye: records `call.ended` `source: control` and arms `orchestrator/hangup.py`, the model replies to the result (the goodbye), and the gate ends the pipeline gracefully after that reply; the transport closing is the hangup. Keyed on the reply, not the tool call, because models rarely say goodbye and call a tool in one response. The goodbye is final: input stops when it is written, so the caller is not heard (or transcribed, or recorded) while it plays. `POST /v1/calls/{id}/end` still hangs up at once | `reason` (optional) |
| `transfer_call` | Transfer to phone number (cold/warm) | `target_number` (required), `transfer_mode`, `transfer_message`, `briefing`, `fallback_message`, `reason` |
| `handoff_to_agent` | Switch to another agent. Refused (422) on an `openai_live` S2S agent | `agent_id` (required), `reason`, `context` |
| `send_dtmf` | Send keypad tones | `digits` (required) |
| `load_skill` | Load one of the agent's skills (#424, see "Skills"): its instructions join the prompt and its tools the tool list, the context kept. Offered automatically to an agent with resolved skills, never listed in `tools` | `name` (required) |
| `move_to_step` | Report a move in one of the agent's procedures (#442, see "Procedures"): accepted when the current step allows it or it goes back to the previous step, else refused naming the allowed moves. Offered automatically to a cascade agent with procedures, never listed in `tools` | `procedure`, `to` (both required) |
| `do_not_call` | Suppress the caller's number (project-wide), record `call.opted_out`, end the call after the goodbye, like `end_call` (#228). Opt-in like every built-in: listed in `tools` or absent. A call with no E.164 caller (WebRTC) is refused and keeps running | none |

### Custom Webhook Tools
Require `webhook_url`. TurnCall POSTs:
`{tool_name, arguments, project_id, call_id, session_id}` — exactly one of
`call_id` (voice) / `session_id` (SMS, chat, WhatsApp text) is set, the other null.
Optional `webhook_secret`: when set, each POST is HMAC-signed (`X-TurnCall-Signature: v1=<hex>`,
`X-TurnCall-Timestamp`, HMAC-SHA256 over `"{timestamp}.{body}"` — same scheme as event webhooks).

### Tool Schema
```json
{
  "name": "snake_case_name",
  "description": "When/why the LLM should invoke this",
  "parameters_schema": {"type": "object", "properties": {...}, "required": [...]},
  "execution_mode": "sync",          // "async" survives an interruption (voice only)
  "cancellable": false,              // async only: the model gets cancel_<name> (#504)
  "webhook_url": "https://...",
  "webhook_secret": "optional — HMAC-sign tool POSTs",
  "timeout_seconds": 10,
  "max_retries": 1
}
```

`execution_mode` (voice only): `sync` (default) cancels an in-flight call when the caller talks over the agent; `async` lets it finish and delivers the result when it arrives — for a lookup slower than the conversation. Maps to Pipecat's `cancel_on_interruption`. Text turns are request/response, so the field is ignored there.

`cancellable` (#504, voice only, ignored on text): an async tool marked so is registered with pipecat's `cancellable_by_llm`, whose `AsyncToolLLMExtension` offers the model `cancel_<name>` (and its instructions) while a call of it runs. On a sync tool it is a 422, and the same rule (`domain/cancellable_tools.cancellable_refusal`), applied by agent acceptance, refuses a call-init inline agent at call-init (field `tools[i]`). An agent tool already named `cancel_<name>` keeps the name and no cancel tool is offered (pipecat's rule; `cancel_tool_names` mirrors it). The cancel tools are pipecat's: `orchestrator/tool_cancels.record_cancels` wraps the extension instance's `_cancel` with `tool_bridge.recorded_cancel_tool` before the first cancellable tool is registered (a private method, pinned by `tests/unit/test_cancellable_tools.py`), so each cancel is an invocation of its own and an eval runs it whatever its mocks say (`applied`; its mock is ignored with `mock_ignored`, `run_warnings.warn_never_mocked(cancel_tools=)`).

**Wait reassurance** (#505, `orchestrator/wait_reassurance.py`): agent config
`wait_reassurance: {enabled, interval_secs}` (off; 10 s, pipecat's default;
1–300, the domain's `WAIT_REASSURANCE_INTERVAL_RANGE` at the API and for an
inline agent alike). On, `with_wait_reassurance` attaches pipecat's
`WaitReassuranceLLMExtension` (its own instruction and prompt) to the call's
LLM at the cascade build, one per failover member, since an extension belongs
to one service. **User waiting** — quiet after the agent's turn while an
async tool runs, which pipecat announces as background work — for
`interval_secs` makes the user aggregator broadcast a `UserWaitingFrame`; the
extension appends a developer message and runs the LLM, which says one short
line or answers the silent mark `∅`, dropped unspoken and out of the context
and broadcast as an `LLMMarkerResponseFrame` of kind `silent` (an eval's
`llm_marker` with `marker: silent`; a mock answers at once, so the eval's tool
runs `live`). Never a strike: the idle guard counts `on_user_turn_idle`, which
pipecat does not fire with background work in flight; `CallSession` only logs
`user_waiting`. One rule, `wait_reassurance.refusal`, applied by agent
acceptance (field `wait_reassurance`, so call-init refuses an inline agent) and
the API schema: a 422 on every S2S agent but an `openai_live` client delegate.

On that delegate (#506, `orchestrator/delegate_reassurance.py`) the delegate's
LLM, every failover member, gets `DelegateWaitReassurance`, the extension's
subclass (pipecat's instruction and prompt), and the delegate decides. It runs
in pipecat's backend worker, outside the call's pipeline, so the parts are
joined by hand (`wire_delegate_reassurance`): the live service
(`DelegationTrackingLiveService`, told by `reassure_while_delegating`, through
its `ReassuranceRelay`) broadcasts `BackgroundWorkStartedFrame` when a run of client delegations
starts and `BackgroundWorkFinishedFrame` when none is left, and the call's S2S
user aggregator gets `user_waiting_timeout=interval_secs`, so the caller's
silence is user waiting, timed in front of gpt-live-1 — never idle, so the
#257 hold in `_arm_idle_guard` is not reached (it still answers a delegation of
an agent without wait reassurance; `test_delegation_idle_hold.py` builds none).
The live service hands the call's `UserWaitingFrame` to the delegate's worker
(`queue_frame`) while a delegation is current. The subclass asks the model only
between runs (in a response or with a context queued, it answers silence at
once: a reassurance asked mid-run would follow the answer being written),
times nothing inside the worker (it drops pipecat's `StartFrame` timeout
update), tells the answering run by its context holding a prompt more than
when it asked (a tool result lands in place, before an unanswered prompt), and
keeps that run's text out of the worker's outputs: `spoken_line` reads it
(`>>` dropped, a marked part after a note, `∅` after the mark or not is
silence) and `on_decided` hands the live service the line, relayed as
commentary for gpt-live-1 to voice (`relay_reassurance`; never `answered`, so
the delegation's outcome and pipecat's no-answer stand-in are the result's),
or None, on which it pushes a silent `LLMMarkerResponseFrame` upstream so the
waiting interval starts over. A spoken line is appended to the delegate's
context as its assistant message. Dropped when the delegation asked about is
over or answered, or the call is ending. Reads the parent's `_prompt` and
`_silent_mark` and pipecat's `_current_delegation` and delegate backend,
pinned with the `StartFrame` drop by `test_delegate_wait_reassurance.py`'s
canaries. `tests/unit/test_delegate_wait_reassurance.py` runs the
factory's aggregator and live service under pipecat's worker runner with the
real `BackendLLMWorker` and a scripted delegate model;
`tests/live/test_live_openai_live_wait_reassurance.py` (both GPT-Live models,
`tests/gpt_live_models.py`; OpenAI key).

### MCP Tools (Model Context Protocol)
Connect agents to MCP servers for auto-discovered tools. Tools are fetched at call start via `tools/list` and registered alongside webhook/builtin tools.

```json
{
  "mcp_servers": [
    {"name": "crm", "transport": "http", "url": "https://mcp.example.com/mcp"},
    {"name": "local-db", "transport": "stdio", "command": "python", "args": ["server.py"]}
  ]
}
```

| Transport | Config | Notes |
|-----------|--------|-------|
| `http` | `url` + optional `headers` | Streamable HTTP (recommended) |
| `sse` | `url` + optional `headers` | Server-Sent Events |
| `stdio` | `command` + `args` + `env` | Local subprocess (requires `MCP_STDIO_ENABLED=true`) |

### Key Files
- `services/mcp_client.py` — `MCPSessionManager`: connect, discover, call, cleanup. **mcp 2.x only** (`mcp>=2.1.1,<3`), which pipecat 1.12's `mcp` extra forces: the dual-spelling reads for 1.x's `Tool.inputSchema` / `CallToolResult.isError` are gone, since under that pin they could never match — on 2.x the old names survive only as pydantic aliases. Uses `streamable_http_client`, building its own HTTP client for headers/timeout
- `orchestrator/tool_bridge.py` — Routes MCP tool calls through MCP client
- `orchestrator/pipeline_factory.py` — Merges MCP tools into pipeline at creation
- `orchestrator/call_runner.py` — `run_call()`: runs every voice call (each carrier's media stream, WebRTC, WhatsApp voice, the demo; #491–#493) — drain count, live-call slot, MCP connect and close (in the task that also runs the call: MCP transports open anyio cancel scopes that must be exited where they were entered), ambience mixer, call context, build, start. See "Opening and running a call"
- `services/chat_tools.py` — webhook + MCP tools for text turns (per-message connect/close)
- `services/tool_webhook.py` — the shared webhook POST + HMAC signing, used by both paths
- `services/url_allowlist.py` — `check_url_allowed()`: MCP urls + BYOM/S2S base_urls share one SSRF gate (`BYOM_ALLOWED_URL_PATTERNS`; empty = allow all). Matches the whole URL **and** the host separately, so the trusted name can't be smuggled into a path, query or `user@` prefix
- `services/outbound_url.py` — the https-only rule for outbound URLs (#340), separate from the SSRF gate: `check_outbound_url()` in the API schemas' validators (`422`, through `schemas.outbound_url()`) and WebRTC (`400`), `warn_if_plain_http()` at the delivery sites (`plain_http_delivery`; never raises), `warn_stored_plain_http()` at startup (`plain_http_stored`). Plain http only when `plain_http_allowed()` (`ALLOW_PLAIN_HTTP_URLS`, else development), except `*.svc` hosts

Tool names are flat and unique: precedence is built-in > agent `tools` > MCP (server order — claimed serially after a concurrent discovery round, so the agent's config decides, not which server answered first); a collision is skipped + logged. That order is enforced twice — in what gets advertised (`_build_tools_schema`) *and* in what actually runs (`tool_bridge`, `chat_tools`), which have to agree. `handoff_to_agent` swaps the prompt and the target's `tools` (via `LLMSetToolsFrame`) but does **not** re-connect MCP servers mid-call. Both of those frames are queued with `interruptible = False`, so a caller talking over the handoff lands before it or after it, never through the middle — the half-applied state (previous agent's prompt and tools, cleared context, new handlers underneath) raised nothing and logged nothing. The flag only covers the **drain**; an interruption also cancels a sync tool's task, and a frame that was never built cannot survive a drain. So the handoff is prepare-then-apply: `_prepare_handoff` does all of the I/O **and** builds both frames **before** `call_control.handoff_to_agent` commits `status=HANDED_OFF` + `active_agent_id`, and `_apply_handoff_context` then applies the switch with nothing left to wait on and nothing left that can raise (a raise after the commit is the same divergence with a deterministic trigger). `_complete_handoff` gates that on the switch actually committing — applying one the database refused is the same bug upside down — a DB round-trip *after* that commit left the call record handed off while the live pipeline kept the previous agent, logged nowhere, since `CancelledError` slips past `except Exception` (#144). Narrow by design: spoken frames are *supposed* to be dropped on barge-in. `test_handoff_survives_interruption.py` pins the drain half (both frames surviving, a spoken one still dropped, the flag not spreading); `test_handoff_switch_is_atomic.py` pins the cancellation half, and fails if an `await` reappears in the switch.

Tools run on voice **and** text, on every LLM provider — OpenAI-compatible (`tools`/`tool_calls`), Anthropic (`input_schema` + tool_use/tool_result blocks) and Bedrock Converse (`toolSpec`/`toolUse`/`toolResult`) each have their own dialect in `llm_text.py`. Built-ins are voice-only — they resolve through `call_control` against a live `call_id` — except `load_skill`, which a text turn offers to an agent with skills (#430, see "Skills"). `query_knowledge` is not a built-in and runs on both: a text turn offers it for the agent's `tool`-mode knowledge bases and loaded skills' (`chat_tools._search`, over `services/retrieval.query_knowledge`, the same search the voice handler runs), last, so an agent tool of that name keeps it. Calls within one round run concurrently. Text turns cap at `_MAX_TOOL_ROUNDS` (5), then re-ask with the tools withheld so a reply always goes out.

### Tool Invocation Recording
All tool calls (webhook + MCP + builtin, and `query_knowledge` and the `cancel_<name>` tools via `tool_bridge.recorded_tool` on voice) are recorded in `tool_invocations` with input, output, status, latency_ms, and dispatched as `tool.result` events.

A webhook or MCP call stopped while it ran — pipecat cancels its handler: the model's `cancel_<name>`, the caller talking over a sync tool, the call ending — is recorded `cancelled` (`ToolExecutionStatus.CANCELLED`, #504; `tool_cancels.stopped_is_recorded`), output `{"cancelled": true}`. It used to leave no row. The `tool_status` PG enum gained the value in migration `c3e7a9d1f5b8`.

A row belongs to a **voice call** (`call_id`) or a **text session** (`session_id`) — a CHECK enforces exactly one. Read them back with `GET /v1/tools/invocations/{call_id}` or `GET /v1/chat/sessions/{session_id}/tool-invocations`.

Recording runs off the reply's critical path and is best-effort: a failure is logged, never raised, so losing the audit row can't cost the caller their answer.
