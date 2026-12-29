# Campaigns

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Campaigns

A set of outbound calls one agent places to a list of targets (#229,
CONTEXT.md). The API records one; `turncall-campaign-worker` — its own process,
same image, never the API's event loop (ADR-0018's reason) — dials it.

```
POST /v1/campaigns                    # {name, agent_id | agents: [{agent_id, weight}], from_number_id, timezone?, calling_window?, retry_policy?, targets: [{number, variables?, timezone?}]}
GET  /v1/campaigns                    # ?page= ?limit=; each with target counts per status
GET  /v1/campaigns/{id}
GET  /v1/campaigns/{id}/targets       # ?status= ?page= ?limit=; per-target status, call_id, ended_reason, error
POST /v1/campaigns/{id}/pause         # stop new dials; live calls stay up (#232)
POST /v1/campaigns/{id}/resume        # back to running (queued if it never started)
POST /v1/campaigns/{id}/cancel        # final; pending + dialling targets -> cancelled
```

- **Timezone required**, IANA names only (`zoneinfo.available_timezones()`),
  on each target or as the campaign default — a target with neither is a 422.
  Never inferred from the number (a ported mobile keeps its area code). Each
  target stores its resolved zone, for #230's calling window. A number twice in
  one campaign is a 422; at most 10,000 targets a request.
- **Weighted agents** (#234): `agents` (2-10, weights summing to 100) instead of
  `agent_id` — exactly one of the two, else 422; an agent not in the project is
  404. Each target is assigned at create by `services/weighted_routing`'s
  `pick_agent_by_weight(weights, number)` — the phone-number A/B rule, a pure
  function of the number and the weights — stored as the target's `agent_id`
  and dialled as that agent. The campaign keeps the weights as
  `agent_weights` (read back as `agents`) and has `agent_id` null. A target
  from before #234 has no `agent_id` and dials as its campaign's.
- **Start and finish** (#234) are `campaigns/lifecycle.start` and
  `lifecycle.finish_if_done` — the **one** place a campaign moves to `running`
  or `completed`, each a guarded UPDATE that dispatches `campaign.started` /
  `campaign.completed` (see Webhook Events) only when it made the move.
  Finished means no target open (`campaign_repo.complete_if_done`); anything
  that leaves the last target terminal calls `finish_if_done`.
- **Variables** go into the call's `metadata.template_variables`, which the
  media stream renders exactly as it renders call-init's; the metadata also
  carries `campaign_id` + `campaign_target_id`.
  Bounded per target at the API (50 names, 4,096 characters names included):
  `targets` is capped at 10,000, and each value lands in JSONB and a prompt.
- **Every dial is `place_outbound_call`**, so suppression and the limits hold
  as for a single API dial.
- **Pacing** (#233): before claiming, the worker `reserve_dial`s under the call
  id it will dial with, so a campaign is never refused by either limit, however
  many workers race. A "no" ends that campaign's pass; a rate limit's
  `retry_after_ms` comes back out of `run_pass`, and `serve` sleeps that long
  instead of the poll, so a campaign dials *at* the number's CPS. A project
  with no CPS set paces at `CAMPAIGN_DEFAULT_CALLS_PER_SECOND` (default `1`,
  Twilio's default account rate — past it Twilio queues the dials and they
  ring late; a set limit always wins, `0` turns the floor off). A suppressed or
  failed dial gives its reservation back, so it costs no slot — and so does a
  target the calling window defers (#230): the reservation is taken before the
  claim, and a deferral dials nothing under it. A `429` from the
  dial itself is left only for a reservation that lapsed (a >1 s stall between
  reserve and dial): it unclaims and logs `campaign_reservation_lapsed`.
- **Target states** (`domain/enums.CampaignTargetStatus`): `pending` →
  `dialling` (claimed) → `placing` (the carrier being asked) → `calling`
  (dialled; `attempts` +1, `call_id`) → `completed` with the call's
  `ended_reason` (read through `call_view`, settled at the next pass after the
  call ends), or `suppressed` / `failed` (`error` says why), or `cancelled`.
  Every move is a guarded UPDATE from the state it expects. Statuses are
  strings, not a PG enum, so new states need no `ALTER TYPE`.
- **Three commits per dial, and a crash between any two is recoverable**
  (#232). The claim (`SKIP LOCKED`, so several workers share one campaign)
  commits `dialling`; `begin_placing` commits `placing` from
  `place_outbound_call`'s `before_carrier` hook — after every refusal
  (suppression, limits, missing number) and immediately before the carrier
  request; the call row and the move to `calling` commit together after the
  carrier answers. `begin_placing` is **the only way to the carrier**: it lands
  only from `dialling` in a `running` campaign, so of two claimants exactly one
  dials, and a pause/cancel or a janitor reclaim since the claim makes it fail
  and the worker dials nothing.
- **A placed call keeps its live-call slot** (#224). `place_outbound_call`
  frees the slot only when nothing was dialled; once the carrier returns a
  SID, a failure writing it down raises `DialNotRecorded` and the slot stays
  the call's — freed when it ends, or when its lease lapses if nothing ever
  holds it. Freeing it would admit another dial into a slot the ringing call's
  media stream re-takes: one call over the limit. A campaign counts such a
  dial as placed (its reservation is kept) and ends the target `failed`
  `dial_not_recorded`, never dialled again.
- **The janitor** (`campaign_repo.reclaim_abandoned`, top of every pass, the
  eval worker's no-heartbeat age cutoff — `CAMPAIGN_CLAIM_TIMEOUT_SECONDS`,
  default 120). A stale `dialling` never reached the carrier → `pending`,
  dialled again. A stale `placing` may have rung a phone with no call row to
  show for it (the row commits only after the carrier answers, and the carrier
  has no idempotency key or lookup we use) → `failed` with
  `DIAL_OUTCOME_UNKNOWN`, **never redialled**: a possibly-missed call reported
  out loud beats a possibly-second one. The timeout bounds only recovery
  latency, not safety — a live worker slower than it loses `begin_placing` or
  `record_dial` — but it must outlast a carrier request, or a dial that went
  through is recorded as unknown (logged `campaign_dial_outlived_its_claim`).
  Proven with a real worker process SIGKILLed at each moment
  (`tests/integration/test_campaign_worker_crash.py`, child in
  `tests/harness/campaign_worker.py`; its carrier writes each dial to a file as
  the request arrives).
- **Pause / resume / cancel** (#232) move only the campaign row (cancel also
  moves `pending` + `dialling` targets to `cancelled`); the worker reads them at
  the next claim. No call is hung up. A paused campaign, and a cancelled one
  while it still has a `calling` target, stay in `active_campaigns` so their
  live calls' endings are settled; neither is claimed from or completed.
  Asking for the current state answers 200; any other refused move is `409
  invalid_state_transition`.
  Cancel goes through `campaigns/lifecycle.cancel`, which announces
  `campaign.cancelled` once, from the request whose UPDATE moved it; pause and
  resume announce nothing.
- **The clock is injected** (`campaigns.dialer.Clock`); due means
  `next_attempt_at` null or `<=` now. #230 (windows) and #231 (retry spacing)
  set `next_attempt_at`; nothing reads wall time directly. A target whose
  `next_attempt_at` has come is claimed before a never-dialled one, earliest
  first; the never-dialled go in list order. Each half is the first row of its
  own partial index (`campaign_repo.claim_statement`) — one ordered scan with a
  filter walked every deferred target ahead of the first due one, per dial.
- **Calling window** (#230): `calling_window: {start, end, days}` on the
  campaign — wall-clock `[start, end)` on ISO `days` (default all seven), read
  in **each target's own zone on the day in question**
  (`campaigns/schedule.next_open`), never an offset computed once: New York's
  Monday 09:00 is 14:00 UTC after the November fall-back, not Saturday's 13:00.
  Checked on the **claimed** target right before its dial, so no route to
  `pending` can reach the carrier outside it; outside, the claim becomes a
  `defer` to `pending` with `next_attempt_at` = the next opening, in the
  claim's own transaction. A start in a spring-forward gap opens just after
  the gap. Overnight windows (`start >= end`) and times with an offset are a
  422. Null = any hour.
- **Retries** (#231): `retry_policy: {ended_reason: {max_attempts,
  spacing_seconds}}`, keys `customer_did_not_answer` / `customer_busy` /
  `voicemail` only (any other is a 422); every other ending is final. Settling
  an ended call asks `schedule.retry_at`: while `attempts` (dials placed, this
  one included) is below the **latest** ending's `max_attempts`, the target goes
  `calling` → `pending` (`retry_target`) keeping that `ended_reason`, due at
  clock + spacing passed through `next_open` — so a retry landing after hours
  waits for the window, and the gate at the dial checks it again. Spacing runs
  from the pass that saw the ending, never the call's wall-clock `ended_at`,
  so the injected clock is the only time. `record_dial` clears `ended_reason`.
- **The worker** (`campaigns/worker.serve`) runs a pass, then waits on a Redis
  list that `POST /v1/campaigns` pushes to, at most `CAMPAIGN_POLL_SECONDS`
  (default 2). The database is the work; the list only wakes it, so a lost push
  costs one poll. A stop is honoured between passes.

Concurrency with no `live_calls` limit is the pace times the calls' length.

Key files: `campaigns/dialer.py`, `campaigns/worker.py`, `campaigns/queue.py`,
`campaigns/schedule.py`, `campaigns/lifecycle.py`, `api/v1/campaigns.py`,
`storage/repositories/campaign_repo.py`. Tests:
`tests/integration/test_campaigns.py` and `test_campaign_agents_and_events.py`
(the worker's pass against the fake carrier; `answer_outbound_call` picks up a
dialled call), `tests/integration/test_campaign_schedule.py` (a clock stepped
across a DST change, four zones; each retryable ending's spacing and attempts,
`voicemail` by recording the detector's event),
`tests/unit/test_campaign_schedule.py`, `test_campaign_control.py` (pause,
resume, cancel), `test_campaign_worker_crash.py` (SIGKILL at each moment).
