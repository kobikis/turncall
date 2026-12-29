# Carriers

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Carriers

A **carrier** is the telephony company a number belongs to (ADR-0022): Twilio,
Telnyx, or a PBX's Asterisk over ARI (#209, below). The boundary is cut for
them:

- **`TelephonyAdapter` is REST actions only** — dial, hang up, transfer, DTMF,
  configure a number, SMS. How a carrier answers a call (TwiML) and signs its
  webhooks (Twilio's HMAC) belong to its edge: `generate_media_stream_twiml`
  lives in `webhooks/twilio_handlers.py`.
- **Each carrier owns its inbound edge** — routes, signature check, answer
  format, and its media stream's handshake (`webhooks/twilio_media_stream.py`
  for Twilio's `/ws/media-stream`). Every edge hands the open stream to **one
  shared media entry point**, `webhooks/media_stream.run_media_stream`, which
  picks the serializer from the **call's** carrier (`calls.provider`) through
  `transport_factory.CARRIER_MEDIA`. A call whose carrier has no entry there is
  refused before anything is built. Past the serializer nothing learns the
  carrier. Once the stream is proven the call's (below), the entry point
  accepts the row's agent again (#481: an inline one as `call_init`, a stored
  one by id — the only check an outbound dial's own agent gets), which makes
  it a `CallToRun`, and runs it through `run_call` (see "Opening and running
  a call"); a refused one is failed with the reason and its slot freed.
- **A media stream must prove it is the call's** (the takeover fix). A call
  id is not a secret — it rides in webhooks, call-init, the API, logs — and
  every route used to build the real pipeline on any socket that named one,
  on any carrier's route, as many times as asked. `run_media_stream(...,
  carrier=, token=)` now refuses, before anything is built and without
  touching the call's live-call slot (`MediaStreamRefused`): a stream without
  the call's **media token** (`services/media_token.py`, HMAC-SHA256 of the
  call id keyed by `API_KEY_HASH_SECRET`, `hmac.compare_digest`), one on a
  route whose carrier is not `calls.provider`, and a second stream for a call
  (`calls.media_attached_at`, claimed by a guarded UPDATE that also refuses a
  call already over — `call_repo.attach_media`). The token reaches only the
  carrier, in the call's own stream setup: Twilio's TwiML `<Parameter
  name="mediaToken">`, Telnyx's `stream_url` path
  (`/ws/telnyx/media-stream/{call_id}/{token}`), Asterisk's external-media
  channel id (`turncall-media-<call_id>-<token>`, 116 characters — not `v()`
  URI params, which leak across calls). Proven per carrier, forged and real
  side by side, in `tests/integration/test_media_stream_takeover.py`.
- **The API says `carrier`.** Phone-number reads carry `carrier` (and the same
  value as `provider`, deprecated); writes take `carrier`, or `provider` as a
  deprecated alias — both at once must agree. The columns keep the name
  `provider`. A number's carrier is fixed at bind: a `PUT` naming another is a
  422. `domain/carriers.CARRIERS` is the closed set.
- **Carrier contract test**: `tests/integration/test_carrier_contract.py` runs
  one agent and one caller script per carrier (Seam A) and holds each to the
  same outcome and events. A transfer is compared by what each end heard
  (`TransferHeard`): each harness call's `complete_transfer` plays its
  carrier's side — Twilio executing the transfer TwiML, Telnyx answering each
  Call Control command with its webhook. A new carrier adds its edge to
  `CARRIERS` there; `tests/unit/test_carrier_boundary.py` fails until it has a
  `CARRIER_MEDIA` entry. Telnyx runs every case; Asterisk every case but the
  warm transfers (`WARM_TRANSFER_CARRIERS`), since its transfer is a `continue`
  into the PBX's dialplan, which has no briefing or message of ours to play.
- **An inbound call is opened** by `services/call_opening.open_call` (#490),
  for every carrier's edge (see "Opening and running a call"): the edge hands
  it a `NumberSource` (the number, the `CallParties`, the edge's
  `EdgeHandles` — carrier, its call id, keys of its own on the row's
  metadata), which resolves the agent (call-init, A/B weights, the bound
  agent), and answers the carrier from the `OpenedCall` or `CallRefusal` it
  gets back. An edge only answers numbers bound on its own carrier. A number's stored agent (A/B pick included) is
  looked up in the number's project and goes through agent acceptance (origin
  `stored_call`, #480): one saved before a newer rule existed is refused there
  (logged `agent_refused`), so the call is refused at the carrier and its slot
  freed, never answered into a build that fails. It is accepted by id, as a
  handoff's target is, so its linked knowledge bases count: a gpt-live-1
  agent whose only tool is a linked tool-mode KB gets a client delegate, and
  its `llm` the xAI rule (#484). `mcp_servers` count as tools before
  discovery, as at the API's save, so one whose servers would return none is
  refused all the same; so does an inline agent's tool-mode KB before it
  resolves, so one whose only KB is not the project's is refused too
  (documented in `services/agent_rules`).
- **Call control acts on the call's carrier**: `services/call_control
  ._carrier_adapter` picks the adapter (and account) by `calls.provider`.
  `services/twilio_accounts.TwilioAccount.adapter` and
  `services/telnyx_accounts.TelnyxAccount.adapter` are the only places each
  carrier's adapter is built — the harness's `FakeCarrier` replaces both
  (Asterisk's is `AriAccount.adapter`, behind the harness's `FakeAsterisk`).
  An action a carrier cannot do the way TurnCall defines it raises
  `UnsupportedCarrierAction`, whose message reaches the model.

### Telnyx (Call Control, #217)

```
Telnyx POSTs call.initiated → /webhooks/telnyx/voice (Ed25519-signed)
  → verify with the key of the project the call/number belongs to
  → open_call (carrier "telnyx") → REST `answer` with stream_url
  → Telnyx opens /ws/telnyx/media-stream/{call_id}/{token} → run_media_stream
     (pipecat TelnyxFrameSerializer, PCMU both ways)
  → stream ends → REST `hangup`; call.hangup is recorded on the event log
```

- **Signature**: `telnyx-signature-ed25519` over `{telnyx-timestamp}|{raw
  body}`, five-minute window (Telnyx's SDK scheme), in
  `webhooks/telnyx_signature.py`. The key is the project's `telnyx`
  credential's `public_key` when the call or number belongs to a project that
  holds one, else `TELNYX_PUBLIC_KEY`. No key, bad signature, stale timestamp:
  403, nothing created.
- **The edge hangs up.** On Twilio the stream closing ends the call; on Telnyx
  it does not — the line would stay up, silent and billed. So the media stream
  edge sends `hangup` when the stream ends (pipecat's serializer hang-up is off:
  REST commands are the adapter's). A call the caller already ended answers
  `90018`, which counts as hung up. Not when the call is being transferred:
  the transfer stopped the stream on purpose, and a parked transfer intent
  (Redis, `transfer:{call_id}`) tells the edge so.
- **A retried `call.initiated` opens the call once.** Telnyx retries a webhook
  it has no 200 for, and a retry can land while the first is still resolving
  the agent (a slow call-init), before its row commits. The handler takes a
  per-leg advisory lock (`pg_advisory_xact_lock` on the `call_control_id`)
  and re-reads, so the retry waits and then finds the row — one slot, one
  row, one `answer`.
- **The stream must be the call's**: its URL has to carry the call's media
  token and its `start.call_control_id` has to be the call's
  `provider_call_sid`, or it is closed — no pipeline, no hang-up. A second
  stream with both is refused by the entry point the same way, and does not
  hang the call up either: the call is the first stream's.
- **`call.hangup`** is stored as a `call.ended` event (as Twilio's `completed`
  status callback is) and finalizes only a call no media stream ever opened
  for; one that has a pipeline is finalized by it, recording complete.
- **A missing key** (no `telnyx` credential, no `TELNYX_API_KEY`) fails the call
  before answering: `error.raised {stage: "carrier_answer", missing_keys:
  ["telnyx"]}`, `call.ended` failed. A key Telnyx refuses (401/403) carries
  `provider: "telnyx", key_rejected: true`. An `answer` that raises is
  followed by a best-effort `hangup`: it may have reached Telnyx with only its
  reply lost, which would leave the caller on a live, silent leg.
- **Binding** (#219): `carrier: "telnyx"` on `POST /v1/phone-numbers` looks the
  number up on the project's Telnyx account (`external_number_sid` optional; a
  number it cannot see is a 422, no key at any level a 503
  `no_telnyx_account`) and routes it: Telnyx routes by Call Control
  application, so `TelnyxAdapter.configure_number_webhook` puts the number on
  this deployment's application `TurnCall <PUBLIC_BASE_URL host>` — created
  with webhook format **2** (Telnyx's default 1 is a shape the handler cannot
  read) and the account's outbound voice profile if it has exactly one,
  corrected on every bind/update — and `voice_url=""` takes it off. A TurnCall
  application left empty (the last unbind, or the old host after
  PUBLIC_BASE_URL moved) is deleted; a connection not named `TurnCall ` is
  never touched. Unbind is best-effort, project deletion is not (as on
  Twilio). The bind/update response carries `webhooks_configured` for every
  carrier; `twilio_webhooks_configured` is null off Twilio. `sms_enabled` and
  a Twilio account on a Telnyx number are a 422 (SMS on Telnyx is out of
  scope). Live-verified: create/correct/delete of the application; the
  number PATCH (`connection_id`, null to unassign) is not — no number on the
  test account.
- **Outbound** (#218) takes the same path as Twilio's,
  `services/outbound_dial.place_outbound_call` — suppression, limits, then the
  dial — so `POST /v1/calls/outbound` and campaigns dial Telnyx numbers
  unchanged. The carrier is chosen at the adapter call. Telnyx's dial names a
  Call Control application, so the caller-id number's `connection_id` is looked
  up before the call is admitted (a number on none is a 409 naming the fix) and
  stored as `metadata_json["telnyx_connection_id"]`, where a transfer reads it
  as on an inbound call; the dial passes the call's `stream_url` up front:
  Telnyx opens the stream when the callee answers, with no answer step. Its
  events go to `/webhooks/telnyx/voice` (`webhook_url` on the dial); an
  outgoing call's number is its `from`. A dial nobody answered ends by
  `call.hangup`'s `hangup_cause` — `timeout`/`no_answer` → `no_answer`,
  `user_busy`/`call_rejected` → `busy`, `not_found` → `failed` +
  `call.failed` — which is what a campaign's retry policy reads.
- **The live-call limit** (#224) admits an inbound call in
  `call_opening.open_call`, ahead of call-init, for every carrier; an outbound one
  in `place_outbound_call`, as on Twilio.
- **DTMF** is the `send_dtmf` command; the stream keeps running.

### Telnyx transfers (#220, #221)

ADR-0009's semantics on Call Control, which has no TwiML: each part of a
transfer is a command on one leg, and the next starts on the webhook that
reports the last one done (`services/telnyx_transfer.py`).

```
call_control.transfer_call → park the intent (always, on Telnyx) → start:
  streaming_stop (caller leg; the agent leaves, the call stays up)
  [speak transfer_message on the caller leg → call.speak.ended]
  ringback playback on the caller leg + dial the operator (link_to the caller,
    bridge_intent → the caller's caller ID, AMD where Twilio runs it)
  operator call.answered → warm: speak the briefing on the operator leg (the
    whisper; from_summary resolved now) → its call.speak.ended → stop
    ringback, bridge.  cold (or no briefing): bridge at once
  operator call.machine.detection.ended → transfer.answered (notify only)
  operator call.hangup before answering → fallback_message spoken on the
    caller leg, then hang up (none → hang up); after answering, before the
    bridge → hang up
  caller call.hangup while the operator rings → hang the operator up
```

- **`client_state`** on every command names the call and the step; Telnyx
  echoes it on each later webhook of that leg. It is how the operator's leg —
  no call row — is traced to its call (and to whose key verifies its
  webhooks), and how a step's `call.speak.ended` is told from another.
- **Dialling needs the call's Call Control application**: the inbound edge
  stores `call.initiated`'s `connection_id` in `metadata_json`
  (`telnyx_connection_id`). Without one the transfer is refused before the
  stream is touched.
- **Ringback is ours**: Call Control rings nobody on a leg it dialled itself,
  where Twilio's `<Dial>` passes ringback through, so the caller's leg plays a
  generated North American cadence, looped, until the bridge.
- **Machine detection** on the operator's leg wherever Twilio would run it
  (`PUBLIC_BASE_URL` set), and it never holds the bridge: the result
  (`human`/`machine`/`not_sure` → `unknown`) becomes `transfer.answered`
  whenever it arrives. So a warm briefing plays into a voicemail before the
  caller is bridged, the same wart ADR-0009 accepts on Twilio.
- **The fallback** is for an operator who never answered, as Twilio's
  `<Dial action>` plays it only on a dial status other than `completed`. An
  operator who answered and hung up before the bridge ends the call.
- **Failure**: one that stops the transfer before it started leaves the call
  with the agent; once the stream is stopped, a step that fails hangs the
  caller up rather than leave a silent line. Call control drops the parked
  intent when the transfer did not start, so the edge hangs up as usual.
- **The tool is shielded** (`tool_bridge`, every carrier): the stream closing
  cancels the pipeline, and with it the `transfer_call` still recording
  `call.transferred`.

### Asterisk (ARI)

A PBX — a call centre, a VICIdial box — with no cloud carrier in between
(#209; decisions in ADR-0022's addendum). **Asterisk 20.18 / 22.8 / 23.2 or
later**: the media is a chan_websocket external-media channel asked for with
JSON control messages (`transport_data=f(json)`), whose `MEDIA_START` names
the channel id. Verified against a real 23.4.1 by `tests/live/test_live_asterisk.py`
(Docker, stub providers, `pytest -m live`).

- **The edge is an ARI client** (`webhooks/asterisk_edge.py`): TurnCall keeps
  `/ari/events?app=<app>` open to every Asterisk it serves — the platform's
  (`ASTERISK_*`) and each project's own `asterisk` credential — reconciled at
  start, every minute, and at once after a credential write. **One connection
  per account** (ARI URL + username + app), however many projects hold it
  (#274): ARI gives an app to its newest socket only, so a socket per project
  answered only the last project's numbers. A project joining or leaving an
  account changes whom its socket answers for, without reconnecting. A dialplan
  `Stasis(turncall[,<number>])` reaches it as `StasisStart`; the number is the
  first Stasis argument, else the channel's extension, and bare digits get a
  `+`. The edge admits the call, sets `TURNCALL_CALL_ID` on the caller's
  channel, answers it, asks for external media with channel id
  `turncall-media-<call_id>`, and bridges the two on the media channel's
  `Dial ANSWER` (~5 ms after `MEDIA_START`; the pipeline's build is the margin
  before the greeting). A call it cannot take — unknown number, another
  project's, or a project that has its own Asterisk arriving on the platform's
  — or one over the project's live-call limit (#224; `call.rejected` with
  `transport: "asterisk"`) — is `continue`d **unanswered** to the dialplan's
  next priority, so the PBX's own fallback takes it. Admission is
  `call_opening.open_call`, as for every carrier.
- **The media route** is `/ws/asterisk-media` (`webhooks/asterisk_media_stream.py`):
  the PBX's `websocket_client.conf` entry (`ASTERISK_MEDIA_CONNECTION`,
  default `turncall`, `connection_type=per_call_config`) points its `uri` here.
  It reads `MEDIA_START`, takes the call id **and its media token** from
  `channel_id` (`turncall-media-<call_id>-<token>`; not `v()` URI params,
  which leaked across calls — asterisk#2194), refuses anything but `ulaw`,
  and hands over to the shared entry point, which checks the token. Media is raw ulaw at
  8 kHz, 160 bytes a frame; `orchestrator/asterisk_serializer.py` pads output
  to whole frames, sends `FLUSH_MEDIA` on a barge-in (chan_websocket queues up
  to ~20 s), and turns `DTMF_END` into DTMF input. pipecat 1.12 ships nothing
  for ARI, RTP or AudioSocket.
- **The serializers' contract (pipecat 1.19, ADR-0038).** TurnCall's Twilio and
  Asterisk serializers, like pipecat's Telnyx one, return a list from
  `serialize()` and `deserialize()`: `[]` when there is nothing to send or
  nothing received. The WebSocket transport now hands `serialize()` every frame
  it writes (end, cancel, text, DTMF, transport messages), so a serializer must
  answer `[]` to each frame it doesn't put on the wire. Transfers and hang-ups
  are REST (Twilio, Telnyx) and ARI (Asterisk) commands, never wire messages.
  `tests/unit/test_serializer_wire.py` pins every wire form.
- **Two channels, one call.** The caller's and the media channel are tied by
  the edge: the media ending (agent hung up, pipeline died) hangs up the
  caller; the caller leaving Stasis (hung up, or continued by a transfer)
  hangs up the media — never the other way after a transfer. A caller who
  leaves before the media is up gets the call row failed with `call.failed`,
  and the live-call slot freed (the media stream never came to hold it). A
  bridge ARI refuses hangs both channels up, and their `StasisEnd`s end the
  call — left unbridged, each side would hear silence until
  `max_call_duration_seconds`, slot held.
- **Actions** (`adapters/telephony/asterisk_adapter.py`): hang-up is
  `DELETE /channels/{caller}`; DTMF `POST .../dtmf`; a transfer is **cold
  only** — `continue` in `ASTERISK_TRANSFER_CONTEXT` (default
  `turncall-transfer`) with the target as extension, so the dialplan dials it
  (`exten => _+X.,1,Dial(PJSIP/${EXTEN}@trunk)`). A warm transfer, a
  `transfer_message` or a `fallback_message` raise `UnsupportedCarrierAction`
  and the model is told why — one behaviour per transfer config (ADR-0022), so
  never a different one. Transfer AMD only notifies and is skipped. No
  outbound dialling (a 422 from `POST /v1/calls`), no SMS, nothing to
  configure on a number (`twilio_webhooks_configured` is null).
- **Numbers**: `carrier: "asterisk"`, no `external_number_sid` (the E.164 is
  stored as it), no Twilio account, no SMS (422).
- **Credentials** (ADR-0020): `PUT /v1/credentials/asterisk` takes
  `{ari_url, username, password, app?, media_connection?, transfer_context?}`;
  `ari_url` passes the `BYOM_ALLOWED_URL_PATTERNS` SSRF gate, since TurnCall
  connects out to it. One Asterisk per project: its numbers ride its own, else
  the platform's, and REST actions for its calls go to the same one.
- **One process per Asterisk app.** ARI gives an app's events to the newest
  WebSocket only, and the replaced one does not get them back when that one
  leaves (measured; it logs `asterisk_ari_app_replaced`). With several
  replicas, set `ASTERISK_EDGE_ENABLED=false` on all but one; the others still
  serve media streams and call control. HA for the edge is deferred.
- **The caller's leg must carry continuous audio**, as a SIP trunk's RTP
  does. Through the bridge Asterisk relays only the frames that leg delivers
  — measured with a Local channel in `Wait()`, which sends none — and with no
  frames between words, turn detection waits on audio that never comes. An
  endpoint with silence suppression (VAD/CN) needs it turned off.
