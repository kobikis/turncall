# Webhook events

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Webhook Events

Subscribers (`POST /v1/webhooks`; `PATCH /v1/webhooks/{id}` replaces the event list and keeps the signing secret) receive a signed envelope per event. Only `call-init` goes to a server URL — `docs/guides/server-events.mdx` lists what subscribers get:

```json
{
  "event": "call.ended",
  "project_id": "uuid",
  "call_id": "uuid | null",
  "session_id": "uuid | null",   // set on sms/chat events
  "eval_run_id": "uuid | null",  // set on eval.run.* events (#76)
  "campaign_id": "uuid | null",  // set on campaign.* events (#234)
  "agent_id": "uuid | null",     // the call's active agent (handoff-aware); null for an inline agent
  "event_id": "uuid",            // unique; stable across retries → dedupe key
  "timestamp": "ISO-8601",
  "payload": { /* event-specific */ }
}
```

Headers: `X-TurnCall-Signature` (HMAC-SHA256), `X-TurnCall-Timestamp`, `X-TurnCall-Event`.

`call.ended` payload: `status`, `ended_reason`, `from_number`, `to_number`, `direction`,
`duration_ms`, `provider_call_sid`, `metadata`, `started_at`, `ended_at`,
`recording_status`, `recording_url`, `summary`, `analysis`, `agent_name`,
`agent_version`, `latency_summary`, `failovers` (`[{role, from, to, error}]`, `role` `stt`\|`llm`\|`tts`, #222/#223), `skills` (`[{skill, version, pinned, loaded}]`, every skill the call resolved, `[]` with none, #425), `procedures` (`[{name, path, completed, ended_at, escalated_at, refused_moves}]`, `[]` with none, null once its events expired, #443; see "Procedures"), `retention` (`{recordings_days, transcripts_days, events_days}`, null = kept for good, #316), and `transcript` (`[{role, text, timestamp}]`).

`latency_summary` is derived from the call's `metrics.turn` events (#179):
`{turns, user_to_bot, stages: {stt|llm|tts}, slowest_turn}`, each spread being
nearest-rank `p50_ms`/`p95_ms` plus `count`. Null with no measured turns (zeros
would read as "instant"); a stage no turn reported is absent. Never stored, and
the per-turn records never ride in the webhook.

`call.rejected` (#224) is an inbound call refused at the carrier over the
project's live-call limit: never answered, no call row, so `call_id` is null
and the payload carries `{reason, limit, transport, from_number, to_number,
provider_call_id}`. Dispatched only — there is no event log to store it on.

Stored-only call events — on the call's event log (`GET /v1/calls/{id}/events`),
never sent to webhook subscribers, none in an eval: `metrics.turn` (#176),
`delegation.completed` (#247), `avatar.unavailable` (#402, see "Video
Avatar"), `noise_suppression.unavailable` (#573, see "Noise suppression"), `procedure.step` / `procedure.refused` / `procedure.left` (#443, #448, see "Procedures"),
`voicemail.detected`, and the log's own
`call.ended` rows (the carrier's: Twilio's `completed`/`busy`/`no-answer`
status callback, Telnyx's hangup; and the agent's hangup marker, source
`control`). Subscribers get the comprehensive `call.ended` instead, which is
sent and never stored.

The call read (`GET /v1/calls[/{id}]`) carries the same derived fields —
`ended_reason`, `agent_name`, `agent_version`, `latency_summary`, `failovers`, `skills`, `procedures` — from the same function,
`services/call_view.py`, so the read and the webhook cannot disagree (#175).
`ended_reason` is null on the read while the call is still live; agent fields
are null for an inline agent and for a deleted agent row.

`ended_reason` (derived, not stored): `customer_ended_call`, `assistant_ended_call`,
`customer_did_not_answer`, `customer_busy`, `customer_silent`, `voicemail`, `transferred`,
`max_duration_reached`, `pipeline_error`, `telephony_failed`, `unknown`.

`pipeline_error` is a call that **failed**, and the call's event log says why
in an `error.raised` event (`{stage, error}`). There are two ways in. A build
that raises: no `CallSession` exists, so `build_call_pipeline` fails the call
itself for every transport, and WebRTC answers `500 pipeline_start_failed`
instead of an SDP answer. (pipecat's handler logs a callback error and answers
anyway, which used to connect the browser to a peer with no pipeline behind
it.) Or a provider pipecat stops using mid-call, like a 401 or an unknown model:
pipecat then ends the pipeline *gracefully*, so without the event the call read
as `customer_ended_call`. Either way `call.ended` still goes out. A provider's
error carries `provider` (`call_session.provider_of`, the vendor whatever the
stage's subclass is called), and `error` is pipecat's message plus the
`ErrorFrame`'s exception when the message does not already say it
(`call_session.frame_error`, #520): Gemini Live gives up with "Max consecutive
failures (3) reached", the model it could not find only on the exception.

A provider with **no key at any level** is caught before the build
(`Credentials.missing_keys`, never in an eval since text mode opens no speech
provider). The event and the WebRTC 500 both carry `missing_keys: [account]`.
A key that is present but refused mid-call (pipecat's `AUTHENTICATION` /
`AUTHORIZATION`) carries `provider` and `key_rejected: true`, so a console can
name the key without parsing the vendor's sentence. A request the provider's
content filter refused (pipecat's `CONTENT_FILTERED`, #456) is an `error.raised`
with `provider` and `content_filtered: true` that fails nothing: the category is
not permanent, so the call goes on and `llm.failover` does not switch.

Since pipecat 1.12 a user turn that VAD opened and closed with **no
transcript** — a cough, a door, an unrecognized word — is handled rather than
dropped, and it is on by default. One that *interrupted* the agent gets a
single LLM run so the agent asks the caller to repeat instead of stopping dead
mid-sentence; one that arrives while the agent was already waiting is left
unanswered, because replying to a passing truck is intrusive and the idle guard
below already covers a caller who has genuinely gone quiet. See CONTEXT.md,
"empty user turn" — it is a turn *outcome*, not a fourth timeout.

`customer_silent` comes from `user_idle_timeout_ms` (default `10000`, `0`
disables): after the agent stops speaking, a caller who stays quiet that long
hears `idle_message` ("Are you still there?"), and a second consecutive silence
ends the call. Speaking again resets the count. Cascade speaks the line through
TTS; S2S has no TTS stage, so the model is asked to check in and words it
itself — gpt-live-1 as spoken commentary, since it reads no context after its
first (#257). Every other S2S service gets the check-in as an appended
message, which pipecat's user aggregator passes on and the service takes in
itself (pipecat 1.17); an eval's typed caller turn takes the same path.
`tests/unit/test_s2s_appends.py` drives it to the session with only the socket
faked: OpenAI Realtime, Grok Voice and Eleven Realtime send it and ask for a
reply, Gemini Live completes the turn, Nova Sonic takes it as interactive text.
On Nova Sonic that is new with 1.17 — its check-in never reached the model on
1.16, where the context it read carried only function results. The timer
restarts only when the agent stops speaking, so a
check-in the model never voices leaves the line silent with no second strike,
until `max_call_duration_seconds`. A silence while gpt-live-1's delegate is
still working is not a strike: the caller is waiting on an answer, and pipecat
holds the timer only for a function call in the call's own pipeline or the
background work it announces (1.17), which a gpt-live-1 delegation never does
(`test_delegation_idle_hold.py` fails once it does, and the hold can go) —
unless the agent has `wait_reassurance` on, whose delegations TurnCall
announces itself, making that silence user waiting (#506). A
silence while an async tool runs is **user waiting**, never a strike either,
on every agent (pipecat's waiting timer, not `on_user_turn_idle`); with
`wait_reassurance` on the agent may reassure the caller through it (see
"Tools", #505). Like
`max_duration_reached` it records a marker event (`call.customer_silent`) and is inferred **above** `assistant_ended` — ending
the call is how the guard gives up, so without its own branch it would read as
`assistant_ended_call`. Not to be confused with `silence_timeout_ms`, the VAD
stop window inside a turn; see CONTEXT.md, "the four timeouts".

`max_duration_reached` comes from `max_call_duration_seconds`: a watchdog on the
`CallSession` records `call.max_duration_reached` and cancels the worker, so the
call finalizes the same way a hangup does. Without its own reason it read back
as `customer_ended_call`. `interruption_enabled: false` turns off barge-in via
the user turn-start strategies — **cascade only**; on S2S the realtime service
owns turn-taking and the setting is warned about rather than half-applied. `greeting_interruptible: false` (default true, cascade only, warned on S2S) mutes the caller until the agent's first reply has played (pipecat's `MuteUntilFirstBotCompleteUserMuteStrategy`), so a noise as the call connects cannot cut the greeting off (after which pipecat's empty-turn rule has the agent apologise for words nobody said); what the caller says over it is lost. The mute lifts if that reply fails before any audio.

`eval.run.started` / `eval.run.completed` are the eval pair (#76). The completed
one is **comprehensive** — status, `passed_count`/`failed_count` out of
`iterations`, `error`, every iteration's entry (transcript, failures,
`tool_calls`, and a simulation's goal + metrics), and all three snapshots
(`resolved_config`, `resolved_scenario`, `harness_config`) — so a subscriber
never has to call back. Same precedent as `call.ended`, and the reason
`analysis.completed` is the counter-example nobody should copy. An **errored**
run dispatches it too: accepted-then-silent would leave a subscriber waiting on
a terminal event forever. The run id is in the **envelope**, never the payload;
`agent_id` resolves as always and is null for an inline target.

`campaign.started` / `campaign.completed` are the campaign pair (#234), the
same shape one level over: the payload is the campaign's read (`GET
/v1/campaigns/{id}` less its `id`) — status, agent or weights, target counts
per status, timestamps — and `campaign_id` rides in the envelope. `agent_id` is
the campaign's agent, null for a weighted one. Each is sent once, by whichever
worker's guarded UPDATE made the move, after its commit
(`campaigns/lifecycle.py`). Per-target outcomes stay on `GET .../targets`, not
in the payload: a list of 10,000 is not a webhook.
`campaign.cancelled` (#232) is the other terminal event, with the same
payload, sent instead of `campaign.completed` by the cancel request whose
UPDATE moved the campaign.

Call events and webhooks leave through one exit point, `events/emit.py`
(#312), so redaction (ADR-0024, #313; see "Redaction") has one place to stand. It covers two
things: rows on a call's event log (`call_events`) and events sent to webhook
subscribers. Store and send with `emit_call_event`, store only with
`record_call_event`, send only with `dispatch_call_event` or, with no call
behind it, `dispatch_project_event`. `tests/unit/test_event_exit_point.py`
fails on any other module that calls `call_repo.create_call_event` or
`dispatcher.dispatch_event`, builds a `CallEventRow`, or writes `call_events`
in raw SQL.

It does not cover, by design: call-init and the other server events
(`events/server_events.py`) or tool webhooks (`services/tool_webhook.py`),
which are part of the live call and send the operator's own server raw values;
and tool-invocation rows (`tool_invocation_repo.create_invocation`, from
`orchestrator/tool_bridge.py` and `services/chat_tools.py`), which are stored
data and redacted under #314. Nor the call row's `analysis_json`, SMS/chat
message rows, logs or spans.

Key files: `events/emit.py` (the exit point), `events/webhook_delivery.py` (envelope + signing + retry),
`events/dispatcher.py` (agent_id/event_id resolution), `domain/call_state.py`
(`infer_ended_reason`). See `adr/0007`, `adr/0008`.
