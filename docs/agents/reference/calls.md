# Calls

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Opening and running a call

Every voice edge — each carrier's, WebRTC, WhatsApp voice, the website demo —
does only what belongs to its protocol: it verifies the request, reads the
call's parties and handles, answers in its own format and supplies a factory
for its transport. The rest is two modules below the edges (#487, ADR-0034):

- **Opening a call**, `services/call_opening.open_call(source, *,
  project_id, session)`, where `source` is a `CallSource` the edge resolved:
  a number's `NumberSource(number=, parties=, handles=, call_type=,
  weighted=)` (every carrier's inbound call, `weighted=True`; WhatsApp's
  connect, `weighted=False` — A/B weights are a phone call's), or WebRTC's
  request. A source says whether its refusal is answered at a carrier
  (`refused_unanswered`, and so announced as `call.rejected`; not WebRTC's)
  and chooses its agent (`choose_agent(session, *, call_id)`) through the
  shared choosers in `services/call_agents` (`call_init_agent`,
  `stored_agent`). `open_call` runs agent acceptance (#474), the live-call
  slot (#224), the call row (an inline agent's raw config as
  `dynamic_config`, no agent id — ADR-0017) and `call.initializing` +
  `call.started`. It answers an **`OpenedCall`** (`start`, the `CallStart`
  its row and events were written from — id, project, `CallMetadata`,
  parties, `EdgeHandles` — and `agent`, the accepted agent) or a
  **`CallRefusal`** (`reason`: `live_call_limit` — `busy`, refuse
  unanswered, `live_call_limit` its size — `no_agent`, `agent_refused` with
  acceptance's `refusal`), which the edge turns into its reply. Nothing is
  left of a refused call, and any failure before the row commits gives the
  slot back. An outbound dial keeps its own opener (`place_outbound_call`)
  but writes its row and events through the same `services/call_start`
  (`write_call_row` / `write_call_start`).
- **Running a call**, `orchestrator/call_runner.run_call(call, make_transport,
  *, own_task)`: the drain count (#199), holding and renewing the slot and
  freeing it however the run ends, MCP connect and close (a failed build, a
  cancellation, the end of the call — in the task that connected them), the
  ambience mixer at the factory's `sample_rate`, the `CallContext`
  (`call_context`, with `DYNAMIC_AGENT_ID` for an inline agent), the build
  and the start. It takes a `CallToRun`: `CallToRun.of(opened, ...)` for an
  opened call; a carrier's media stream reads its call back from the row as
  an `OpenedCall` and replaces `stream_sid` with the stream's own; the demo,
  which opens nothing, builds one directly. `TransportFactory(make,
  sample_rate, carries_video)` is the edge's transport. `own_task=True`
  (WebRTC, WhatsApp voice, the demo, which return from a connection
  callback) runs the call in a task the module keeps and returns once the
  build succeeded, or raises what it raised; without it the run blocks until
  the call ends (a carrier's media stream). A run cancelled before its
  pipeline exists ends the call as a hangup during setup does: completed,
  `call.ended` sent.

A new edge calls both and remembers none of the steps:
`tests/unit/test_voice_edges_use_the_call_module.py` fails, naming the module,
on one that builds a voice transport without `run_call`, builds a call's
pipeline itself, or writes a call row outside the opening module's row
writer (`services/call_start`). What each
step does is tested through the modules (`tests/integration/test_call_opening.py`,
`test_run_call.py`, `test_outbound_opening.py`, `test_whatsapp_voice_opening.py`).

### Expressive conversation

`call_session.pipeline_params(pipeline_mode, expressive_conversation)` builds
every call's `PipelineParams`: metrics on, and
`enable_expressive_conversation` only when the agent's
`expressive_conversation` is on **and** the call is cascade. `build_call_session`
passes the agent's setting; an S2S call gets the `expressive_ignored_on_s2s`
warning at save and nothing on the call. The field is part of the agent config,
so it travels with it: a stored agent's `config_blob` (one without the key reads
as off, no migration), published versions, call-init and inline agents, and the
demo's file agents. Its voice warnings are in `providers.md`, and so is what
each voice hears: the tags reach only a voice that can perform them, primary or
failover, and never the transcript, the `transcript.final` call event and
webhook, or post-call analysis, which reads those events (#583).

## Pre-Call Initialization (call-init)

Dynamic agent resolution before the pipeline starts. Works on all transports.

### Supported Transports
| Transport | Trigger | `call.type` value |
|-----------|---------|-------------------|
| Twilio voice | `routing_target_type: "webhook"` on phone number | `inboundPhoneCall` |
| Outbound phone call (API or campaign) | caller-ID number has `routing_target_type: "webhook"` | `outboundPhoneCall` |
| WhatsApp voice | `routing_target_type: "webhook"` on phone number | `inboundWhatsAppCall` |
| WebRTC | `server_url` in POST /v1/webrtc/connect body (`variables` beside it reach call-init as `call.variables` and win a clash, as a dial's do) | `webrtc` |
| SMS / WhatsApp text | `routing_target_type: "webhook"` on phone number, once per session | `inboundSms` / `inboundWhatsAppMessage` |

### Flow
```
Inbound call → resolve phone number → routing_target_type == "webhook"?
  → POST call-init to server_url
  → Parse response: agent_id | inline agent | variables | metadata | knowledge_context
  → Agent acceptance (origin call_init): refused → no call row, slot freed
  → Fire call.initializing event (informational)
  → Store metadata + knowledge_context + dynamic_config on call record
  → Apply template variables → prepend knowledge_context to system_prompt
  → Fire call.started event
  → Start pipeline
```

**Agent acceptance on every transport** (#476, #477): the agent an answer
names goes through `call_init_resolver.accept_call_init_agent` (→
`services/agent_acceptance.accept_agent`, origin `call_init`) before the call
row is written: an `agent_id` outside the project, an inline config the domain
model cannot read, or one breaking a provider rule or the procedures graph rule
is refused, logged `agent_refused` with origin, project and reason, and the
transport answers as for an answer naming no agent. Inbound phone calls (every
carrier, `services/call_opening`) are refused at the carrier, before the caller
is answered; WebRTC answers `502 invalid_agent_config` whose `details` carry
`{reason, field}` (an answer naming no agent stays `502 internal_error`);
WhatsApp voice rejects the call unanswered (`reject_call_to_whatsapp`, #483),
slot freed; an outbound dial
runs the dial's agent; a text goes unanswered. An unknown top-level field is
logged (`agent_unknown_field`) and dropped, and the call runs with its raw
config stored as `dynamic_config` (ADR-0017).

Template variables (`{{name}}`, `\w+` only — no spaces, no dots; an unsent one
stays literal) live on the call row as `metadata_json["template_variables"]`
and render `system_prompt`, `first_message`, tool descriptions,
`s2s.delegation.instructions` and each procedure step's `text` (#447). A `handoff_to_agent` (tool or API) gives the
target agent the same call's variables and call-init `knowledge_context`
(`tool_bridge._as_this_call`), rendered then prepended as at the call's start.

### Outbound calls (#277)

An outbound call placed from a webhook-routed number (`POST /v1/calls/outbound`
or a campaign) runs call-init too, at the dial, before the phone rings. The
roles are the same as inbound: `phoneNumber` is your number, `customer` the
person called. `call` also carries `agent_id`, the agent the dial named, and
`variables`, the dial's (a campaign target's) template variables, when it has
any. `provider_call_id` is empty: nothing has been dialled yet.

- Your answer's `agent_id` (an agent in the same project) or inline `agent`
  runs the call; with neither, the dial's agent does.
- Your `variables` are merged under the dial's: on a clash the dial's value
  wins. Your `metadata` is stored as on an inbound call (the call's
  `metadata.metadata`), and `knowledge_context` likewise.
- A call-init that fails, times out, or names an agent that cannot run (an
  invalid inline config, an `agent_id` that is not one of the project's) does
  not stop the dial: the dial's agent runs with the dial's own variables and
  metadata, none of your answer, and a warning is logged.
- Call-init runs after the project's limits admit the dial, so a refused dial
  never reaches your server.

A number with any other routing never runs call-init.

### Response Schema
```json
{
  "agent_id": "uuid",                     // OR "agent": {...inline config}
  "variables": {"name": "Jane", "tier": "premium"},
  "metadata": {"crm_id": "C-123"},
  "dynamic_data": {"knowledge_context": "Customer has open ticket #456..."}
}
```

`agent_id` (and the deprecated `assistant_id`) resolves only within the
project of the number or WebRTC request that ran call-init (#475,
`resolve_call_init(..., project_id=)`): another project's id is no agent, and
the transport refuses as for an answer naming none.

### An inline agent has no agent row

`agent` (inline config) instead of `agent_id` means there is nothing in `agents`
to point at, so `calls.active_agent_id` stays **null** for the whole call and
every event carries `agent_id: null`. Two rules hold it together (`adr/0017`),
and the call module holds both for every voice edge (see "Opening and running
a call"):

- `CallContext(agent_id=... or DYNAMIC_AGENT_ID)` — the zero-UUID sentinel from
  `orchestrator/pipeline_factory.py`, never written to `active_agent_id`.
  `call_runner.call_context` builds every call's context, the one the media
  stream fails a call it refuses in included.
- the config is stored raw as `metadata_json["dynamic_config"]` on the call
  row, which the opening module writes (`open_call`, and
  `call_start.write_call_row` for an outbound dial). `services/call_analysis_trigger.config_for_call()` is
  the only reader — post-call code must go through it rather than
  `agent.config_blob`, **log lines included**.

Dropping either is silent: the first ends the call before the pipeline starts,
the second skips post-call processing, and since that trigger dispatches
`call.ended`, it skips the webhook too. The stored config carries the call's
credentials (MCP headers, an inline `llm.api_key`), so it is never shown: the
call read and `call.ended`'s `metadata` drop it (`call_view.public_metadata`,
#276), and `POST /v1/calls/outbound` refuses a `metadata.dynamic_config` with
a 422 — only call-init puts one there. Tested through the module
(`tests/integration/test_call_opening.py`, `test_run_call.py`,
`test_outbound_opening.py`) and end to end on every transport
(`test_voice_call_init_acceptance.py`).

Knowledge bases are links on an agent row, so an inline config names its own in
`knowledge_bases` (#260, the link's fields). `pipeline_builder._assemble` reads
them only when `agent_id` is the sentinel, resolving each against the call's
project (`load_inline_kb_attachments`; a miss is a warning and a skipped KB,
never a failed call), then carries on exactly as for links. A stored agent's
come from its links alone: the agent endpoints 422 the field, and
`AgentConfigSchema` never dumps it into a `config_blob`.

### Key Files
- `services/call_init_resolver.py` — Shared response parser (frozen dataclass result)
- `services/template_renderer.py` — `render_agent_config()` + `prepend_knowledge_context()`
- `events/server_events.py` — `send_call_init()` with `transport_type` param

## Live Call Control

`POST /v1/calls/{id}/end|transfer|dtmf` act through the carrier's REST API.
`messages` and `handoff` change the call's pipeline, which only the
task running the call can do — so they go through the call (#215, tracker
#198), over a per-call Redis pub/sub channel, `call:{id}:control`
(`services/live_call_channel.py`):

- `CallSession.start()` subscribes before the call reads as live and drops it
  when the call stops running, so every voice call has it: `run_call` starts
  every call's session (`test_run_call.py` sends a message to one). None in
  an eval. Its connection is its own,
  outside the shared pool — a subscription holds it for the whole call. A
  Redis that cannot be reached costs the call its channel, never the call.
- The API publishes `{kind, body, id}`. `PUBLISH`'s receiver count of **0 is a
  409 `call_not_live`**, never a success; the call answers on a list keyed by
  the request id, and **none within `ACK_TIMEOUT_SECONDS` (2s) is a 504
  `call_did_not_acknowledge`**. A handler that raises `ControlRefused` is a 409
  with its reason. Handlers run one at a time per call, in arrival order.
- `message`: appended to the context (`run_llm=False`), read on the agent's
  next turn. Cascade only: S2S refuses it (409) pending #519. gpt-live-1 reads
  no context after its first; the other realtime services take an append into
  their session since pipecat 1.17, but accepting it there is not enabled yet.
- `handoff` (#216): the call runs `tool_bridge.run_handoff` — the model's
  `handoff_to_agent` path, prepare / commit / apply (#144) — on its own LLM,
  context and worker (`live_control.stages_of`), so the record and the pipeline
  agree. The 200's `details` is what it applied: `target_agent_id`,
  `target_assistant_name`, and the `tools` it now advertises. 404 for an agent
  outside the project; 409 on `openai_live` (refused like the tool), when the
  call is not `in_progress`, or when the target cannot be loaded — or its
  config is refused by agent acceptance (origin `handoff`, #480, in
  `_prepare_handoff`, before the commit; the 409's message, like the tool's
  result, carries the rule's reason, `HandoffNotPrepared`). The API never
  calls `call_control.handoff_to_agent` itself (`test_live_control_wiring.py`).
  Nothing is said on the switch: the new agent answers the caller's next turn,
  over the cleared context the tool path leaves too.
- Also the cross-replica path: whichever replica holds the call answers.
