# Data protection

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Suppression List

A project's numbers that must never be dialled (#227). Checked in
`services/outbound_dial.place_outbound_call`, the one path every outbound call
takes, **before** the call row is written — a suppressed `to_number` is `409
number_suppressed` and the carrier is never asked. Numbers are E.164, the same
pattern `to_number` is validated against, so they compare as strings. No
consent records: consent is the operator's.

```
POST   /v1/suppression-list        # {"number": "+1..."}; re-adding returns the existing entry
GET    /v1/suppression-list        # ?page= ?limit= ?number= (finds one entry's id)
DELETE /v1/suppression-list/{id}
```

## Redaction

Per project, opt-in (#313, ADR-0024): `PUT /v1/projects/{id}/redaction`
(admin key) `{"enabled", "entities"}` — `enabled` required, so a PUT naming
only entities can't turn it off. Columns `projects.redaction_enabled` /
`redaction_entities` (null = `DEFAULT_ENTITIES`: phone, email, card, SSN,
IBAN; `PERSON` opt-in, the small model is noisy on names). A stored type a
later build drops is ignored on read (`ProjectRedaction.from_row`,
`policy_of`), never a 500. Applied once per event at the exit point
(`events/emit`), so the stored log, the transcript read and every webhook
agree. The policy is cached per process for `POLICY_TTL_SECONDS` (30 s); the
PUT refreshes this process's entry, other replicas see it within the TTL.

- **No detector wait inside a transaction.** The entries run in the caller's
  transaction, after `_store` took the per-call advisory lock; a wait there
  held the lock and a pooled connection behind the redaction queue. So text
  reaches an entry only as an `emit.Redacted`, from `await emit.redact(...)`
  called *before* the transaction (or with `release=session` to end a
  read-only one first). A plain dict payload must be ids, numbers and
  structure only: the entry redacts it synchronously (phone fields). Text in
  a plain dict raises `TextNotRedacted` under `emit.STRICT` (the test suite
  sets it in `tests/conftest.py`, whatever the policy), and in production is
  withheld and logged. Only `emit.py` may build a `Redacted`
  (`test_event_exit_point.py`). Adding a field to an event? If it's an
  identifier, add it to `redaction._STRUCTURAL_FIELDS` (or
  `_IDENTIFIERS_BY_EVENT` if the name is text on other events, like
  `reason`); otherwise redact the payload before the session.
- **Never the agent.** The pipeline's frames and context never pass the exit
  point. The warm-transfer briefing (`services/transfer`) and post-call
  analysis + takeaways (`call_analysis_trigger._analysis_transcript`) read
  `services/live_transcript` — the raw lines the transcript taps add, held in
  the call's process for 5 min after its pipeline stops. Another replica (the
  Twilio whisper or `/status`, the end API) asks the holder over Redis pub/sub
  (`call:{id}:conversation`, one subscription per process, `serve_holder` in
  the lifespan): `BRIEFING` answers the briefing text, `POST_CALL` runs
  post-call in the holder. The request carries only the call id; the raw
  conversation never goes to Redis or Postgres. Only a redacting project
  asks. With no holder (restart, after 5 min, a re-run) it falls back to the
  stored, redacted transcript and logs `*_from_stored_transcript`. Don't point
  a new on-the-call's-behalf reader at stored `transcript.final`.
- **Analysis is stored redacted** (`calls.analysis_json`, pulled forward from
  #314): `_run_post_call` redacts it before `update_call_analysis`, so the
  call read and `GET /v1/calls/{id}/analysis` serve the redacted copy;
  `call.ended` passes it, the stored transcript and `failovers` through
  (`emit.redact(stored=...)`) rather than analysing them again.
- **What is analysed:** every string at any depth, except top-level ids,
  timestamps, URLs, enum fields and identifiers such as `tool_name`
  (`redaction._structural`, plus `_IDENTIFIERS_BY_EVENT`: `provider.failover`'s
  `from`/`to`, `reason` on `call.failed`/`call.rejected`) and anything UUID-
  or ISO-timestamp-shaped. A top-level phone field holding a number is
  replaced whole when `PHONE_NUMBER` is chosen (the detector misses 555
  numbers) and is never sent to the detector. The call row keeps raw numbers.
  A payload with no text never reaches the detector.
- **The detector** (Presidio + `en_core_web_sm`, a direct-URL dependency)
  runs in one worker *process* (`redaction._Engine`, `ProcessPoolExecutor`,
  spawn): Presidio holds the GIL, and on a thread it took the loop's p99 lag
  from ~7-12 ms to ~16-46 ms under load (ADR-0004; numbers in ADR-0024). The
  app's process never imports it; `test_redaction.py` fails if the import
  graph pulls Presidio or spaCy. It loads in the background at startup if any
  project redacts and on a PUT that turns it on (`redaction.warm()`); tests
  that need it `await redaction.ready()` before the call, never inside a
  timed request. A failed load opens a breaker: `<REDACTED>` for
  `RETRY_AFTER_SECONDS` (5 min), logged once per window, then it retries.
  More than `MAX_PENDING` texts in flight are withheld, not queued; a
  redaction over `SLOW_SECONDS` logs `redaction_slow` with the backlog. Both
  runtime downloads are off: a missing model raises instead of
  pip-installing, and `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS=""` keeps the email
  recognizer offline. Fails closed: never raw because redaction broke.
- **Deepgram's usage records** (#572, ADR-0024). A call whose project has
  redaction on builds its Deepgram STT with `redact_usage` — Nova, Flux
  (owning the turn or `flux_turns: "smart_turn"`) and every Deepgram
  `stt.failover` member — so Deepgram stores keyterms and the like as
  `[REDACTED]` in its own usage records. Off, the request is unchanged; it
  beats a `redact_usage` in `stt.extra`. `pipeline_builder.redacts_usage`
  reads the policy through `policy_for_project`, the same per-process cache
  (`POLICY_TTL_SECONDS`) as the rest of the call, so turning redaction on
  reaches the next call and the build never loads the detector (no database,
  as in the demo: off). Since pipecat 1.19 both Nova and Flux put
  `redact_usage=true` on the `/v1/listen` WebSocket URL they open themselves,
  no SDK in between (ADR-0038). Tests:
  `tests/unit/test_deepgram_redact_usage.py`,
  `tests/live/test_live_deepgram_redact_usage.py`.
- **#314** extends it past call events. `redaction.redact_json` (user JSON:
  every string whatever its key, and integers of `NUMBER_DIGITS`+ digits as
  their digits) stores `tool_invocations.input_json` / `output_json`
  redacted (`tool_webhook.invocation_record`, awaited before the row's
  session). Text conversations (`services/text_redaction`): `sms_messages`
  stay raw while the session is live (`sms_chat._build_llm_messages` replays
  them); every Chat API read is redacted, in jobs of `DETECT_BATCH`; an
  ended session is marked `pending` by its expiry and rewritten by the
  15-min sweep, which claims sessions with `FOR UPDATE SKIP LOCKED` and a
  lease (`claim_pending_redaction`, partial index
  `ix_sms_sessions_redaction_pending`) and holds the session row while it
  writes; `create_message` always updates the session row, so a late reply
  waits for that and re-marks it `pending`. Logs and spans
  (`services/telemetry_redaction`): regex only, never the detector; the
  project comes from a contextvar set by `for_project` (pass `session=` when
  one is open) where a call, request or text message starts.

## Retention

Per project (#316, ADR-0024): `PUT /v1/projects/{id}/retention` (admin key)
`{recordings_days, transcripts_days, events_days}`, days from the call's end,
null = kept for good (the default; a PUT replaces all three). Columns
`projects.retention_*_days`. An agent overrides field by field with
`config.retention`, read by the janitor from the agent's **live version**
(published, else newest) for the calls of every version; an inline agent
takes the project's. Changing what applies to an agent needs an admin key
(`api/v1/agents`: a developer key may not write a `retention` other than the
applied one, nor make another apply by publish/rollback/delete; checked
after the change via `retention.applied_by_name`, the 403 rolls it back).
One model of the triple: `domain.models.RetentionConfig` (one Field factory,
`days`/`over`/`as_payload`); `ProjectRetention` and `RetentionSchema`
subclass it with `extra="forbid"`. `services/retention.py` holds the rules
and the janitor:

- **Kinds.** Recording: the objects (`recording_storage.recording_keys`,
  shared with the project purge), the Twilio copy each `recording.ready`'s
  `recording_sid` names (`TwilioAdapter.delete_recording`, on
  `account_for_call`'s account), `recording_url`; `recording_status` →
  `expired` (enum value) where there was one, and `recording.ready`'s `*_url`
  fields nulled. Transcript: `TRANSCRIPT_EVENTS` (`transcript.*`,
  `tool.called`/`tool.result`, `context.injected`, `procedure.step`/
  `procedure.refused`, `procedure.left`), the call's
  `tool_invocations`, `analysis_json`, and every other event's free-text
  fields (`redaction.text_fields`) nulled. Events: every other call event,
  but `recording.ready` stays while the recording does (deleted with it).
- **The row stays.** `calls.recording_expired_at` / `transcript_expired_at` /
  `events_expired_at` mark what went (on the call read); `calls.ended_reason`
  is frozen from the events before they go (`call_view.ended_reasons`, the
  same `_ended_reason_facts` loader as the read; the read prefers it). The
  analysis read says `expired`, a rerun is a 409, the transcript read gains
  `expired_at`. `call_repo.update_call_analysis` writes only while
  `transcript_expired_at IS NULL`; post-call stops (no `call.ended`) when it
  did not, or when the call's transcript has expired.
- **The janitor** (`run_janitor`, hourly in the API lifespan; `sweep(now=,
  carrier=)` takes the clock and the carrier deleter) plans only projects
  with a retention set (on the project or an agent), then per kind and
  distinct days walks batches of `BATCH` calls in a keyset over the partial
  indexes `ix_calls_<kind>_retention` (built CONCURRENTLY). Transcripts and
  events: one `FOR UPDATE SKIP LOCKED` transaction per batch. Recordings:
  collect (short read), delete outside any transaction
  (`storage.delete_many`: one S3 DeleteObjects per 1000 keys; then the
  carrier), then mark only rows whose `recording_url` is unchanged; a failed
  delete leaves the call for the next sweep. It writes only `calls`,
  `call_events`, `tool_invocations` (`test_retention_janitor.py` holds that:
  the audit log, #317, keeps its own retention), event rows through
  `call_repo` (the exit-point guard).
- `call.ended` carries `retention` (`retention.for_call`, the policy as it
  stands at the call's end). Text conversations are not covered yet.

## Audit log

Every change through the API to agents, skills, project credentials, phone
numbers, API keys and project settings is an entry in `audit_log` (#317, ADR-0024):
api key (or `actor: platform` for the bootstrap), resource, action, `changes`
(RFC 6901 JSON Pointer → before/after), `request_id`. `GET /v1/audit-log`,
admin key, newest first, filters `resource_type`/`resource_id`/`action`/
`request_id`/`since`/`until`, `cursor`/`next_cursor` paging.

- **Adding a mutating route** under `/v1/agents`, `/v1/skills`,
  `/v1/credentials`, `/v1/phone-numbers`, `/v1/api-keys` or `/v1/projects`? It takes `audit:
  Audit` (`api/audit.py`; `PlatformAudit` on a platform-key route) and
  records once per resource it changed, the primary one first: `with
  audit.change(resource, id, action, state, row) as change:` around the write
  of a resource that existed (it takes the "before" on entry, so the repos
  updating that ORM object in place can't rewrite it; end with
  `change.to(row)` or `change.gone()`), `audit.record(..., after=)` for one
  created. Never snapshot a "before" by hand. `test_audit_wiring.py` fails on
  a route without the trail. The trail is bound to the session: its entries
  are one INSERT in `before_commit`, and a commit with no entry is refused
  (500, rolled back), **whoever commits** — DbSession, or a route that
  commits itself before a side effect (credentials, redaction). The first
  entry's id is `X-TurnCall-Audit-Id` and every entry's `request_id`.
- **States** (`services/audit_log`): `agent_state`, `skill_state`,
  `phone_number_state`, `api_key_state`, `credential_state`, `project_state`,
  `knowledge_base_link`, or `fields(...)` for a part. `public` (the masked
  read) is what is written; `raw` is only compared. A new secret on one of
  these resources must be masked in its state, as a new agent-config secret
  must be in `config_secrets`.
- **Append-only**: only `audit_repo` names `AuditEntryRow` (the wiring test).
  A trigger refuses UPDATE/TRUNCATE and any DELETE not in a transaction that
  ran `set_config('turncall.audit_log_retention', 'on', true)`, which only
  `audit_repo.delete_older_than` does. No FKs: a purged project keeps its
  entries. Call retention never writes it (`test_retention_janitor.py`).
