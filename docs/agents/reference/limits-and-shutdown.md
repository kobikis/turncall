# Limits, shutdown and Helm

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Limits

A **concurrency limit** caps how many are in progress at once, a **rate limit**
how many start per unit of time (CONTEXT.md); both refuse as `rate_limited`
(#206). Counted in Redis by `services/limits.py`, so they hold across servers;
per project (`PUT /v1/projects/{id}/limits`, admin key, null = the `LIMIT_*`
env default, `0` there = unlimited). Redis unreachable → admitted and logged:
a guardrail must not take the phone line down.

- **Live calls per project** (#224). Every voice call takes a slot under its
  call id *before* its row is written, in the opening module
  (`services/call_opening.open_call`: every carrier's inbound call, WebRTC,
  WhatsApp voice; an outbound dial in `place_outbound_call`, which writes its
  row through the same `write_call_row`), and any failure before the row
  commits gives it back. Over the limit, an inbound call is refused
  unanswered at the carrier (Twilio `<Reject reason="busy"/>`, Telnyx's
  `reject` command with cause `USER_BUSY`, Asterisk `continue` back to the
  dialplan, WhatsApp `reject`) and dispatched as
  `call.rejected` with **no** `call_id` (there is no row) —
  outbound and WebRTC in `/connect` answer `429`.
  A slot is a **lease** (`LIVE_CALL_LEASE_MS`, 2 min) that `run_call` renews
  (`hold_live_call`) for every call it runs and
  frees on any exit; the Twilio status callback frees it on any terminal status
  (an unanswered outbound call's only ending), as Telnyx's `call.hangup` does
  and the Asterisk edge for a caller who leaves before the media is up, and a
  failed dial frees it at
  once. A server that dies frees nothing — its leases lapse, so a crash costs a
  project slots for two minutes, never for good. Every call is counted even
  unlimited, so a limit set mid-day counts what is already live.
  `test_call_opening.py` and `test_run_call.py` hold the slot's taking,
  return and hold; `test_voice_edges_use_the_call_module.py` holds every edge
  to the module. Evals take none (not calls).
- **Outbound calls per second, per number** (#225). A sliding one-second
  window keyed on the from-number's E.164 (a carrier's cap is on the number),
  checked in `place_outbound_call` after the live-call slot
  (`admit_outbound_call`); refused → the slot is given back and `429` with
  `retry_after_ms`. A refused dial consumes nothing in either count.
- **Messages per minute, per text session** (#226). `admit_message` in
  `sms_chat._process_chat_message`, after the session is resolved and before
  the message is stored or reaches the LLM: the Chat API answers `429`, SMS
  answers an empty `<Response/>` and WhatsApp sends nothing. Per session, so
  one runaway conversation holds back no other.
- **`reserve_dial(session, project_id=, call_id=, from_number=, default_calls_per_second=)`**
  takes both of a dial's slots under `call_id`, or neither, and answers a
  `DialCheck` (`allowed`, `limit`, `max`, `retry_after_ms`) instead of raising.
  Both counts are sets, so `place_outbound_call(call_id=)` re-admits a reserved
  call without counting it twice: a campaign worker asks *and* takes in one
  step and is never refused (#233). A question that took nothing could not
  promise that — two workers both heard "yes". `admit_outbound_call` is the
  same reservation answering 429; `release_dial` gives back an unused one.

Tests: `tests/integration/test_live_call_limit.py` on the #214 harness, with
a second server **process** (`tests/harness/second_instance.py`) on the same
Postgres and Redis — two apps in one interpreter share every global, so they
cannot show "across servers".

## Graceful Shutdown

A deploy must not drop live calls (#199). Uvicorn's own SIGTERM closes the
listening socket and every connection at once — a Twilio media stream gets
close code 1012 — so `services/drain.py` takes SIGTERM over in the lifespan
(uvicorn installs its handler *before* the lifespan runs, so ours replaces it)
and only hands the signal back once the process is empty:

- `/ready` is `503 {"status": "draining", "active_calls": n}` from the first
  SIGTERM; `/live` stays `200` throughout (a liveness failure would kill the pod
  mid-drain). The process keeps serving, late arrivals included.
- It waits for live calls, each bounded by its own `max_call_duration_seconds`
  + 30s from when it was counted, then up to 60s for post-call work
  (`pending_post_call_tasks`, `pending_deliveries`) so `call.ended` goes out.
  Then `signal.raise_signal(SIGTERM)` with uvicorn's handler restored; the
  process exits by the signal (-15 / 143). A second SIGTERM hands back at once.
- A call is counted by `drain.live_call(...)` in `call_runner.run_call`, for
  every voice edge (each carrier's media stream, WebRTC, WhatsApp voice, the
  demo), from before its MCP servers connect through finalize. An edge that
  runs its calls through `run_call` (see "Opening and running a call") has
  nothing to remember.
- `GET /metrics`: `turncall_active_calls`, per process, Prometheus text, no
  client library.

Orchestrator contract (preStop sleep, `terminationGracePeriodSeconds` ≥ preStop
+ longest `max_call_duration_seconds` + 90): `docs/guides/graceful-shutdown.mdx`.
Proof against a real process: `tests/integration/test_graceful_shutdown.py`
(`tests/harness/server.py` boots the app as a child process).

### Helm chart (#210)

The chart lives in its own repo, **`kobikis/turncall-charts`** (`charts/turncall`;
guide: `docs/guides/kubernetes.mdx`), beside the builder's parts
(`builder.enabled`). A change here that needs a chart change — a new env var, a
new process, a new probe — needs a PR there too. What it does: API, eval worker
and campaign worker Deployments against external Postgres/Redis — or, with
`values-local.yaml`, the compose stack's own (pgvector + Redis StatefulSets, files
on a PVC, migrations in the API's init container since no hook can migrate a
database the same install creates, and the workers wait for it in a
`wait-for-migrations` init container; `publicBaseUrl` is PUBLIC_BASE_URL; outside development every outbound
URL must be https except an in-cluster `*.svc[.cluster.local]` Service, so the
builder's Agent Backends answer call-init, tools and events in-cluster over
plain http), `alembic upgrade
head` as a pre-install/pre-upgrade hook Job, optional HPA on
`turncall_active_calls` (target 2 per pod, `requests.cpu: 1`, **no CPU limit**
— #200's measurement, `docs/guides/capacity.mdx`), Ingress, PodMonitor. The Ingress routes `ingress.paths` (`/v1`, `/webhooks`, `/ws`), never `/`: `/metrics` and the probes carry no credential and `/ready`'s 503 counts live calls, so they stay in-cluster (CI fails a render that routes them). Grace periods are computed, not
typed: API = `api.preStopSeconds` + `maxCallDurationSeconds` + 90; eval worker
= max(`evals.maxRunDurationSeconds`, 180 × `evals.maxIterations`) + 60, which is
why those two env vars come from `evals.*` and are refused in `config`. Every
API pod gets `ASTERISK_EDGE_ENABLED=false` (set in `env`, which beats
`envFrom`); `asteriskEdge.enabled` adds the one process that holds ARI — a
single-replica `Recreate` Deployment outside the Service. The charts repo's CI
lints and renders every values file.
