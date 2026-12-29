# Text conversations and WhatsApp

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## SMS / Chat

Text-based conversations with agents via SMS or the Chat API.

### SMS Flow
```
Customer texts → Twilio POST /webhooks/twilio/sms/inbound → resolve phone → agent
  → create/resume session (24h TTL) → build LLM history → chat completion → TwiML reply
```

### Chat API
```
POST /v1/chat              # Send message, get LLM reply (creates/resumes session)
GET  /v1/chat/sessions     # List sessions (?limit= at most 500, cut to it)
GET  /v1/chat/sessions/:id # Get session detail
GET  /v1/chat/sessions/:id/messages  # List messages (?limit= at most 500)
GET  /v1/chat/sessions/:id/tool-invocations  # Tool calls made in the session
DELETE /v1/chat/sessions/:id         # Expire session
```

Context threading: use `session_id` (group messages) or `previous_chat_id` (linear chain). Cannot use both.

### Text variables and call-init

A text session renders `{{variables}}` like a call: `services/sms_chat
.for_session` renders the agent with the session's `template_variables` (the
agent's own `metadata` fills names the session does not set), then prepends
`knowledge_context`. They live in `sms_sessions.metadata_json`, under a call
row's keys.

- **Chat API**: `variables` on `POST /v1/chat`, merged into the session's on
  every message that carries them. Bounded by `template_renderer
  .check_variables` (50 names, 4,096 characters): per request `422`, the merged
  session `400`.
- **SMS / WhatsApp text on a webhook-routed number** (`services/text_agent.py`):
  call-init runs **once per session**, on the message that opens it, with the
  new session's id as `call.id`. A later message in the session runs on what
  it stored, never asking again. Agent acceptance decides what can run
  (`call_init_resolver.accept_call_init_agent` → `services/agent_acceptance
  .accept_agent`, origin `call_init`, #476), as for an outbound dial: an
  `agent_id` outside the number's project, an inline config the domain model
  cannot read, or one breaking a provider rule or the procedures graph rule is
  refused (logged `agent_refused` with origin, project and reason) and the text
  goes unanswered, no session created; an unknown top-level field is logged
  (`agent_unknown_field`) and dropped. An inline agent leaves `sms_sessions
  .agent_id` **null** (nullable since `c4e8a2f6b1d3`) with its config in
  `metadata_json["dynamic_config"]` — ADR-0017's rule; no API read shows it.
  Its KBs come from `config.knowledge_bases`, resolved against the project.

### Session Management
- Auto-created on first inbound SMS or Chat API call (a call-init number asks its server first; see above)
- Resumed if same (customer_number, turncall_number) pair and < 24h since last activity
- Expired after 24h inactivity (lazy on lookup + background cleanup every 15 min)
- Over the project's `messages_per_minute` (#226): not stored, no LLM; Chat API `429`, SMS/WhatsApp unanswered (see "Limits")
- Webhook events: `session.created`, `session.updated`, `session.deleted`, `chat.created`
- The agent's skills (#430): resolved once per session, loaded ones kept in its metadata across messages (`services/text_skills.py`; see "Skills")
- Metadata writes merge one key (`sms_session_repo.merge_session_metadata`, `||`), so `variables` and loaded skills from concurrent messages don't overwrite each other

### Phone Number Config
- `sms_enabled: true` on bind → auto-configures Twilio SMS webhook
- Same number handles both voice calls and SMS
- **Own Twilio account per number**: `twilio_account_sid` + `twilio_auth_token` on
  `POST/PUT /v1/phone-numbers` (both or neither). TurnCall looks the number up on
  that account (which proves it owns it, and makes `external_number_sid`
  optional), stores the token encrypted under `CREDENTIAL_ENCRYPTION_KEY`, and
  returns only `twilio_account_sid` + `twilio_credentials: number|platform`.
  Every Twilio REST call for that number — webhook config, outbound, hangup,
  transfer, DTMF, recording download, project deletion — and every inbound
  signature check (matched by the webhook's `AccountSid`) uses that account.
  `services/twilio_accounts.py` is the one place that decides; nothing else
  constructs a `TwilioAdapter`.
- **Search and buy** (#319, ADR-0025): `GET /v1/phone-numbers/available`
  (`carrier`, `country`, `number_type` local|toll_free|mobile, `area_code`,
  `contains` digits, `limit` ≤ 50) and `POST /v1/phone-numbers/purchase`
  (201), in `api/v1/phone_number_purchase.py`. **Admin-only**, both. That
  router is mounted **before** `phone_numbers.router`, whose
  `GET /{phone_number_id}` would take `/available`. Carriers are
  `PURCHASE_CARRIERS` (`domain/carriers.py`; Twilio and Telnyx, never
  Asterisk). Twilio has no project credential, so the account is the request's
  own pair (`X-Twilio-Account-Sid`/`X-Twilio-Auth-Token` headers on the search,
  keeping the token out of URLs; `twilio_account_sid`/`twilio_auth_token` in
  the buy's body) or the platform's; no account = 503 `no_twilio_account`. The
  buy returns what bind needs (`carrier`, `e164_number`, `external_number_sid`,
  `status`, `twilio_account_sid`, `twilio_credentials`) and writes no row; it
  records `phone_number`/`purchased` keyed by the **E.164**, after the carrier
  sold it (a refused buy raises, so nothing commits). `search_numbers` /
  `buy_number` are concrete `TwilioAdapter` methods, not `TelephonyAdapter`
  actions (`test_carrier_boundary.py` pins the ABC). Harness:
  `carrier.offer(e164)` puts a number up for sale; the fake's `buy_number` moves
  it onto the account and records a `buy_number` action.
- **Search and buy on Telnyx** (#320): the same routes with `carrier=telnyx`,
  on `phone_numbers.project_telnyx_account` (project `telnyx` credential, else
  `TELNYX_API_KEY`, else 503). `TelnyxAdapter.search_numbers` /
  `buy_number` are concrete methods too. A Telnyx purchase is an **async
  number order** whose ids are not the number's: `buy_number` re-reads the
  order for up to `ORDER_POLL_DELAYS` (~5 s; not when `requirements_met` is
  false), then `find_number(e164)` for the phone-number id → `"active"`;
  otherwise `"pending"` with `external_number_sid` null (bind finds it by
  E.164 once it lands, 422 until then). Once the order is placed only a
  status in `ORDER_ENDED_UNBOUGHT` (failure, cancelled, deleted) raises
  (`TelnyxOrderFailed` → 422, nothing recorded); any other status, unknown
  ones included, is "pending": the money is spent, so a pending purchase is
  still audited. One httpx client serves the order, its polls and the lookup
  (`_request(client=)`). The order POST getting no answer (`httpx.HTTPError`)
  → 502 `telnyx_error` "may have been placed", logged at error level. The response's `telnyx_order_id`
  is the order. Harness: `FakeTelnyxAdapter` has its own search/buy (records
  `buy_number` with `order_id`); `carrier.hold_orders = True` keeps bought
  numbers on order until `carrier.finish_orders()`.
- **Release** (#321): `POST /v1/phone-numbers/release` (200, same module),
  **admin-only**, Twilio and Telnyx. A number is bound exactly when it has a
  `phone_numbers` row, so release targets a number on the carrier account by
  **E.164**: a row for it (any project) → **409** (`details.phone_number_id`
  only for the caller's own project); `confirm` must **equal `e164_number`**
  (absent, `true`, another number → 422, from the schema's validator). Account
  as for a buy (Twilio body pair or platform; Telnyx
  `project_telnyx_account(purpose="release the number on")`). Lookup by E.164
  (`find_number_sid` / `find_number`; not found → 422), then the concrete
  `release_number(sid)` on `TwilioAdapter` (`IncomingPhoneNumbers(sid).delete()`)
  / `TelnyxAdapter` (`DELETE /phone_numbers/{id}`, the phone-number id, never
  an order's). Audited as `phone_number`/`released` keyed by the E.164 with
  the released number as "before", only after the carrier released it.
  **Unbind never releases** (it deletes the row and clears the carrier
  routing; the number stays on the account) — pinned by
  `test_phone_number_release.py::TestUnbindIsNotRelease` and the harness's
  `test_unbinding_never_releases`. Harness: both fakes' `release_number`
  records a `release_number` action `{number_sid, e164}` and takes the number
  off the account (`carrier.owns(e164)` is then false; not back on sale).
  Note that bind on Twilio's **platform** account trusts a given PN SID without
  asking Twilio, so a released number's "gone" shows through a lookup (bind
  with an own pair), not a platform bind.
  **Shared platform account:** a release that would run on the platform's
  account (`account.shared`: required, keyword-only, no default, on both
  `TwilioAccount` and `TelnyxAccount`; true for the platform's) is allowed
  only for a number the
  project bought there: `purchased_number_repo.bought_on_platform` (table
  `purchased_numbers`, migration `c9e3a5f7b1d4`: project, carrier, E.164,
  `account` platform|own). Otherwise **403** `forbidden`
  `details={"account": "platform"}`, checked after the 409 and the account
  resolution and **before any carrier call** (`_bought_here_if_shared`). The
  buy calls `purchased_number_repo.record` (pending Telnyx orders too; a
  platform purchase drops other projects' stale `platform` rows for the
  number); the release calls `forget`. Own-account releases are unrestricted.
  Not the audit log (retention may drop it). Harness: a number put on the
  account with `carrier.add_number` is not "bought", so releasing it on the
  platform account is a 403; `_buy` through the API first. Concurrent
  platform purchases of one number serialize on a
  `pg_advisory_xact_lock` in `record`, so the later takes ownership instead
  of tripping `uq_purchased_numbers_platform_number`. A purge releases
  nothing: it logs `purged_project_left_numbers` with the project's
  platform-account numbers (`bought_on_platform_by`) before the cascade
  drops their rows.
  **Around the carrier call** (buy and release): the route ends its
  read-only transaction first (`_end_reads`, a rollback: a commit before the
  audit entry would be refused), so no pooled connection idles in a
  transaction while the carrier answers; the writes after it run in
  `_tracked`, which commits in the route and, on any failure, logs
  `phone_number_{bought,released}_untracked` at error level (carrier, E.164,
  number id / order, project) and answers 500 with the number in `details`.
  Carrier errors map through `api/v1/carrier_errors.py`, shared with bind:
  a Telnyx 400/404/422 is 422 on search/buy/release
  (`request_is_callers=True`) but 502 on bind's lookup; `httpx.HTTPError` is
  502 `telnyx_error` everywhere. Number lookups are exact: Twilio's
  `find_number_sid` streams every partial match for the exact E.164.

## WhatsApp

Voice calls and text messages via WhatsApp Business Cloud API.

### WhatsApp Text Flow
```
Customer messages WhatsApp Business number → Meta POSTs /webhooks/whatsapp (field: "messages")
  → validate X-Hub-Signature-256 → resolve phone → agent
  → create/resume session (24h TTL) → build LLM history → chat completion
  → send reply via WhatsApp Cloud API (POST /{phone_number_id}/messages)
```

### WhatsApp Voice Flow
```
Customer calls WhatsApp Business number → Meta POSTs /webhooks/whatsapp (field: "calls")
  → validate X-Hub-Signature-256 → resolve phone → live-call slot → agent (call-init + acceptance, or the bound agent)
  → none of those? reject_call_to_whatsapp, slot freed, never answered
  → Pipecat WhatsAppClient handles WebRTC (SDP offer/answer)
  → pre-accept + accept call via Cloud API → Pipecat pipeline (16kHz SmallWebRTCTransport)
  → on "terminate" event: cleanup
```

A connect is opened **before** pipecat's client answers it (#483, #494,
`webhooks/whatsapp_handlers._open_connect`), through `services/call_opening
.open_call` like every inbound call (call-init's agent, else the bound one;
no A/B weights, which are a phone call's): a number nobody
bound, a project at its live-call limit (#224), and a call with no usable
agent — call-init failing or naming none, another project's `agent_id`
(#475), an agent acceptance refuses (#477), a bound agent whose row is gone —
are rejected with `reject_call_to_whatsapp`, the slot freed and no row. The
connection callback only runs the opened call (`CallToRun.of` → `run_call`);
a connect pipecat's client then fails to answer has its slot freed and its
call failed. The row keeps the default carrier and no `provider_call_sid`
(WhatsApp's call id is `metadata.whatsapp_call_id`), so no carrier hang-up
acts on it.

### WhatsApp Webhook Setup
1. Set Callback URL: `https://<host>/webhooks/whatsapp`
2. Set Verify Token: must match `WHATSAPP_WEBHOOK_VERIFY_TOKEN`
3. Subscribe to webhook fields: `messages` + `calls`

### WhatsApp Credentials (Meta Developer Console)
- `WHATSAPP_TOKEN`: WhatsApp > API Setup > Access Token
- `WHATSAPP_PHONE_NUMBER_ID`: WhatsApp > API Setup > Phone Number ID
- `WHATSAPP_APP_SECRET`: App Settings > Basic > App Secret (click Show, 32 hex chars)
- `WHATSAPP_WEBHOOK_VERIFY_TOKEN`: Any string you choose (shared with Meta webhook config)

### Phone Number Config
- `whatsapp_enabled: true` on phone number bind
- Same number can handle WhatsApp voice + text
- App must be in **live mode** for public access; development mode requires test numbers
