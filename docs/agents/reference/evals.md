# Evals

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Evals

Automated behavioural testing for agents (#68, ADR-0018). A **scenario** is one
saved test — **scripted** (`turns:`, fixed conversation with per-turn
expectations) or a **simulation** (`persona:`, an LLM plays the caller). A
**run** is one scenario x target x modality over N iterations.

The engine is `pipecat.evals`, already pinned via pipecat 1.11. **Only the
transport is swapped** — pipecat's harness is an RTVI WebSocket client; each
iteration serves it from a one-connection loopback server
(`evals/bot_server.py`, uvicorn on 127.0.0.1, port 0) and builds the pipeline on
the connection it opens, over `EvalFastAPIWebsocketTransport` with the flags
from its `eval-connect` message (#375: pipecat 1.13 deprecated `EvalTransport`,
`pipecat.classifiers.jev` and `EvalSessionParams(stop_bot, trigger_disconnect)`;
`test_eval_no_pipecat_deprecations.py` fails if the eval path uses one again).
So an eval exercises the real STT/LLM/TTS construction, the real VAD and smart-turn wiring, the real tool bridge and KB
retrieval. That construction path is where #63, #64, #65 and #67 all lived.

### API
```
POST/GET/PUT/DELETE /v1/eval-scenarios[/{id}]   # ?kind= ?tag= ?page= ?limit=
POST   /v1/eval-runs          # 202 Accepted -- the worker executes it
GET    /v1/eval-runs          # ?batch_id= ?scenario_id= ?status= ?page= ?limit=
GET    /v1/eval-runs/batches/{batch_id}   # one verdict, no transcripts (#75)
GET    /v1/eval-runs/{id}     # ?view=summary for the verdict without the payload
DELETE /v1/eval-runs/{id}     # cancel while queued/running
```

Both lists page (`page`/`limit`, newest first, `id` breaking ties so a page
cannot repeat or skip a row) and answer in the `paginated` envelope with
`total`. The **tag fan-out** is the deliberate exception: `POST /v1/eval-runs`
reads every scenario carrying the tag, because a suite that silently ran one
page of itself reports a verdict for scenarios that never ran (#97 caps that
instead). `?view=summary` is the same trade the batch endpoint makes — a full
run read carries every iteration's transcript and all three snapshots, which is
a lot to poll on a timer.

`POST /v1/eval-runs` takes **exactly one** of `scenario_id` and `tag`. A `tag`
fans out to one run per scenario carrying it, sharing a `batch_id`, all returned
in the 202 — and a tag matching nothing is a 400, because an empty batch reports
"0 failures" forever, which reads as a pass. Grouping is deliberately a tag
array plus a batch id: no suite table, no join table. The batch verdict is the
run verdict one level out — anything in flight is `running`, any failed run
fails it, nothing reaching a verdict is `errored`, and an errored run counts
toward neither rate. Its counts are **runs**, not iterations.

### Simulations (#73)

A `persona:` definition runs too now, through its own result mapper — handing a
simulation result to the scripted one would report nonsense confidently. The
judge rules on `success` once over the whole conversation; `metrics` are scored
per bot turn (a share of turns, so 0.8 is four replies in five) and one below
its `min_score` fails the iteration, while one without a `min_score` reports and
fails nothing. The entry carries `goal`, `metrics`, `ended_by`, `persona_turns`
and `persona_claim` — the persona's own end-of-call verdict, stored with
`advisory: true` on it, because pipecat is explicit that the **judge** decides
and showing the two as equals teaches people to distrust the judge.

A persona doesn't say the same thing twice, so one run is an anecdote: use
`iterations`. There is still no score column — a scripted `1/1` and a simulation
`7/10` are one representation read twice. **The persona and the judge are both
Ollama by default**, so a simulation needs a reachable Ollama even when the
agent's own LLM is a hosted provider.

### Targets (#74)

```jsonc
{"type": "agent",      "agent_id": "uuid"}   // an agent row IS a version — pins it
{"type": "agent_name", "name": "support"}    // whatever is published at run time
{"type": "inline",     "agent": {...}}       // no row at all; the tool sandbox
```

Pinning by id stops testing production the moment the next version is
published — that is what `agent_name` is for. A name with nothing published
**fails the run**; it never falls back to a draft. The run records
`agent_version` next to `agent_id` because that column has no foreign key and
the row can be deleted. An inline config is validated at the boundary by the
same `AgentConfigSchema` an agent create uses (`extra="forbid"` included), runs
with **`agent_id` null** (ADR-0017 — null is the honest answer, not missing
data), and is snapshotted verbatim in `resolved_config`. The worker resolves
every target through agent acceptance (#479): `agent`/`agent_name` as
`eval_target` (the provider and procedures rules every origin applies, not
the schema a stored agent already passed), `inline` as `eval_inline` (the whole schema again, plain http allowed).
A config that cannot run errors the run, naming the field
(`agent 'support' (v3) cannot run: llm: ...`), before any iteration.

### Scenario from a real conversation (#78, #87)

```
POST /v1/eval-scenarios/from-call      {"call_id": "...",    "save": false, "name": "..."}
POST /v1/eval-scenarios/from-session   {"session_id": "...", "save": false, "name": "..."}
```

Evals only find what someone thought to test; the unknown unknowns come from
production. A call already holds a scripted scenario's shape — caller turns,
agent replies, tool calls with their arguments — so this converts one: caller
utterances become turns, replies become `text_contains` expectations **to
sharpen**, and every recorded tool invocation becomes both a `function_call`
expectation carrying the arguments actually used *and* a **mock seeded with
what that tool really returned**, so the draft is safe under `mock_only`
without repeating the call's side effects.

`save: false` (the default) returns the draft for review; `true` stores it. The
response says out loud that it is a draft — a generated scenario nobody edits
asserts whatever the agent did that day, mistakes included.

Both routes share one converter: `build_scenario` takes a normalised
`Utterance`, and each source brings its own reader
(`utterances_from_call_events` for `{role, text}` event payloads,
`utterances_from_session_messages` for the `role`/`content` columns) — so it is
source-agnostic by construction rather than by claim. A `system` message is
dropped: neither party said it, and a scripted scenario has nowhere to put it.
Consecutive caller utterances are merged, because one sentence the STT split in
two is one turn, not two. A session names its agent directly so its
`default_target` needs none of the inline-config reading a call record requires.
`POST /v1/webrtc/connect` returns `call_id` beside `sdp`/`type` (additive) so a
browser that just held a WebRTC conversation can convert it.

Two shapes that are easy to get wrong. A `function_call` expectation takes a
**`calls:` list** (`[{name, args}]`), not top-level `name`/`args`: the parser
ignores keys it does not know, so the wrong shape parses cleanly and asserts
nothing. And the reply expectation must carry **content**, never a bare
`{"event": "llm_response"}`: after a provider 404 pipecat still emits an
empty response, so a bare event assertion passes with the LLM broken. A call
that ran an inline agent takes its `default_target` from the call record, not
an agent row (ADR-0017); one still in progress, or with no caller speech, is
rejected.

### CLI (#77)

```bash
export TURNCALL_API_URL=https://api.example.com TURNCALL_API_KEY=tc_...
turncall eval run --tag pre-publish --agent-name support   # a whole set
turncall eval run scenarios/*.json --agent-id <uuid>       # local files
turncall eval list --batch <batch_id>
turncall eval show <run_id>                                # transcript + verdicts
```

**Exit 0 only when every run passed.** A failure is `1`, an error `2`, a
cancellation `3`, a batch still running when the command stopped waiting `4`, a
usage mistake `64` — distinct because "your agent regressed" and "we could not
check" want different alerts, and a judge outage must never read as a
regression. `4` is separate from `2` for the same reason one step on (#112): an
errored run is terminal and means nobody could tell, while a timed-out one is
still being executed and will reach a real verdict minutes later — and the
remedy is `--timeout` or more worker slots, not the judge. Precedence is by how
loudly it should be read: a failure outranks an error, which outranks a run
that simply has not finished. An empty batch exits non-zero: reporting success
for a batch that ran nothing is how a green pipeline stops meaning anything.

A scenario file is **the API request body, unchanged** — no CLI-only fields and
no YAML dialect, so there is one schema and one validator. `POST /v1/eval-runs`
therefore takes a third selector beside `scenario_id` and `tag`: an inline
`scenario`, run without being stored (`scenario_id` null on the run, the
snapshot is the record). Target comes from `--agent-id` / `--agent-name` /
`--inline-agent`, falling back to the scenario's `default_target`; for a tag,
every matching scenario has to agree on that default, since one request carries
one target.

```yaml
# .github/workflows/agent-evals.yml
- run: pip install turncall
- run: turncall eval run --tag pre-publish --agent-name support
  env:
    TURNCALL_API_URL: ${{ vars.TURNCALL_API_URL }}
    TURNCALL_API_KEY: ${{ secrets.TURNCALL_API_KEY }}
```

### Rules that are easy to break
- **The worker is never the API process.** `turncall-eval-worker`, same image,
  own entrypoint, fed by a Redis list. ADR-0004: eval load in the API's event
  loop becomes dead air on a live call.
- **`definition` is pipecat's mapping, stored verbatim**, validated by
  round-tripping through pipecat's parser; `schema_version` records which
  pipecat schema it targets. `tool_mocks`/`tool_policy` are TurnCall columns
  *outside* it. That round-trip uses two of pipecat's **private** functions
  (`_parse_script`/`_parse_simulation`) because 1.11's public loaders take a
  *path* and a stored scenario has no file — so a pipecat bump that moves them
  takes out every create, update and queued run at once.
  `tests/unit/test_pipecat_parser_contract.py` is what makes that a red build
  naming the version instead (#100).
- **`errored` is not `failed`.** The harness not completing is neither a pass
  nor a fail and never counts toward a rate. No `score` column —
  `passed_count`/`failed_count` out of `iterations`. A judge that could not
  decide is the same (#501): pipecat 1.17 reports a judge call failing twice
  as a `judge_no_verdict` failure, and an iteration whose only failures are
  those — or a simulation whose goal, or a metric short of its `min_score`,
  went unjudged — is `errored`, its `error` `the judge gave no verdict: ...`
  with credentials masked (`result_mapping._masked`, pipecat's
  `redact_secrets` through `orchestrator/eval_services`), the transcript kept; the CLI exits 2. A real failure
  beside it keeps the iteration `failed`. Like any errored iteration (a
  harness timeout) it counts toward neither rate: passes beside it make the
  run `passed`.
- **Three snapshots per run**: `resolved_config`, `resolved_scenario`,
  `harness_config`. ADR-0017's rule one level out. `resolved_config` carries
  `resolved_skills` for an agent listing skills (#431), resolved once for the
  run and run pinned by every iteration.
- **An eval has no `calls` row.** `CallContext.eval_run_id` / `.is_eval` gates
  every call-scoped side effect — status writes, call_events, transcript taps,
  `tool_invocations` (there is no row to hang them off), and `call.ended`
  (which is also what triggers post-call analysis).
- **Tools are mocked, and fail closed by default (#71).** The scenario's
  `tool_mocks` reach `CallContext.tool_mocks` and `services/tool_mocks.intercept`
  short-circuits the dispatch *before* the branch that would run it — webhook,
  MCP, built-in and `query_knowledge` alike. Under `mock_only` (the default) a tool with no mock is
  refused and the iteration is `errored` naming it; `live` is the typed opt-in
  for read-only tools. What each iteration called lands in its results entry as
  `tool_calls`, each with its `outcome` (`mocked`, `refused`, `executed`, or
  `applied` for `load_skill`, `move_to_step` and a cancellable tool's
  `cancel_<name>`, which are never mocked: they change the agent under test,
  #431, #449, #504 — see "Skills", "Procedures", "Tools"). Mocks are the **scenario's**, never the
  run's: "the booking succeeds" and "the booking fails" are two tests.

### Writing a scenario that actually catches a provider regression
The vocabulary is wider than this file's examples: `definition` is stored
verbatim, so every pipecat 1.11 field is already reachable — `send_after`
barge-in, `absent`, `within_ms`, `stop_on_failure`, `function_call_stopped`,
simulation `measure:` metrics, `context:` (which **replaces** the agent's
prompt), and 1.17's `allow_continue`, `metrics` (`metric:`/`processor:`) and
`server_message` (#501). `tests/unit/test_scenario_vocabulary.py` parses each one and reads the
value back, so a pipecat rename fails there. None of it reported a verdict
until the RTVI bridge was wired (2.0.0) — the eval pipeline built no `RTVIProcessor`/`RTVIObserver`,
so every run died at pipecat's `bot-ready` handshake and scored `errored`. Both
halves are wired now, eval path only; `tests/unit/test_eval_rtvi_bridge.py`
fails if either is dropped again.

Assert **content**, not just the event. After a provider 404 pipecat still
emits an empty `llm_response`, so `{"event": "llm_response"}` alone can pass
with the LLM completely broken — seen both ways on one config. Use
`text_contains`/`text_excludes`/`eval:` — **not** `matches:`, which pipecat 1.11
has no field for and its parser silently drops, so an expectation resting on it
asserts nothing at all. Validation is a round-trip through pipecat's
parser and checks *shape*, not strength, so this one is checked separately and
**warned about, never rejected** (#95): the create/update response and the run
both carry `scenario_cannot_fail` when no expectation asserts content, and
`content_free_expectations` naming the weak ones when only some do — and a
`matches:`-only expectation is one of the things it catches. A
`function_call` with its `calls:` is a real assertion, and so is a `metrics`
expectation (#501: a provider that never answered measured nothing); a simulation is exempt,
since its judge rules on `success` over the whole conversation. Such a run scores **`failed`**, never
`errored`; errored means the harness could not complete and is kept out of
every rate, which would hide exactly the #63/#64/#65 class evals exist for.

### Audio modality (#72)

`modality: audio` on the run: the caller's turns are synthesized and reach the
agent's **real STT**, the agent answers through its **real TTS**, and the judge
reads a transcription of the audio that was actually produced — the `response`
event, which is what a scenario should assert on in audio mode (`llm_response`
is the model's text and skips both ends). Text stays the default: it is what
people run per PR, and it is a fraction of the time.

Two services the text path never builds, both **local and downloaded on first
use** (`~/.cache/pipecat`): Kokoro speaks the caller, Moonshine transcribes the
agent for the judge. Pipecat *requires* both to be named as soon as the
modality is audio — it raises otherwise — so `with_modality` fills the pair a
scenario did not name (`DEFAULT_USER_SPEECH` / `DEFAULT_BOT_TRANSCRIPTION`),
and a scenario's own `user.speech:` / `judge.transcription:` always wins.

The transcriber can be hosted instead (#502, `evals/transcription.py`):
`judge.transcription: {provider: deepgram, model?, language?}` — a typed
provider, like the judge's, compiled at run time to a factory TurnCall ships
(pipecat's `DeepgramSegmentedSTTService`, built in `orchestrator/eval_services`
since only `orchestrator/` imports pipecat anew, the shared aiohttp session, key by
`credentials.current()`: project `deepgram` credential, then
`DEEPGRAM_API_KEY`; none is a `JudgeUnavailable` erroring the run). `provider:
moonshine` and pipecat's own `service: moonshine|whisper` blocks still work.
Checked at the API (`transcription.check`, 422): an unknown provider, a
provider beside a `service`, another key, a bad language. A `service` pipecat
cannot build (`service: deepgram`) only where every run builds the block, a
definition whose `judge.modality` is audio: a text run never reads it, so one
stored before #502 may have run. Elsewhere it is kept, the scenario read warns
`transcription_unbuildable` (`transcription.warnings`), and only an audio run
errors on it — `with_modality` compiles the block for an audio judge alone, so
a text run of an old definition is untouched.
`EVAL_BOT_TRANSCRIPTION_PROVIDER` is the platform's block, used in place of
Moonshine when the scenario names none (`runner._platform_transcription` →
`with_modality(bot_transcription=)`). `harness_config` records
`bot_transcription` and `bot_transcription_provider`; `judge_changed` compares
them only between two runs that both had one, so a text run against an audio
run is no change. Not a call STT.

A run's results entry carries **both** views of each reply: `content` is what
the judge read, `text` the agent's own words when the two differ. That
difference is the whole explanation when an audio run fails where a text run
passed. `harness_config` records which voice and which STT produced them,
for the same reason it records the judge model.

**S2S agents work in both modalities** — measured against Gemini Live, not
assumed: the S2S service emits its own LLM text, so a text-mode judge has
`llm_response` to read. Nothing enforces audio-only, because nothing needs to.
Nova Sonic is untested.

### Known coverage limits
Everything *inside* the transport is invisible: the Twilio serializer and the
whole ADR-0004 audio class, output underrun and dead air (loopback does not
pace in realtime, so evals measure latency, not silence), and telephony.
**An eval connects no MCP servers.** It builds through `build_call_pipeline`,
which takes no MCP manager, so an agent's MCP tools are neither contacted (the
point of #71) nor advertised — the model never sees them, and a `tool_mocks`
entry naming one never fires. The run warns rather than failing — in the run's
own **`warnings`** list (`{code, message, tools, mcp_servers}`), which rides to
`eval.run.completed`, the batch summary and `turncall eval show`, because the
author reads the run and never the worker's log. `mcp_servers` is the valuable
half: it says "this is the MCP limitation, not your typo". `live_tools_allowed`
is the other one — a `live` policy really executes the agent's tools, once per
iteration. **Text mode also cannot see the agent's `first_message`** — it goes out as a
`TTSSpeakFrame`, so it never becomes LLM text, and `skip_tts` silences the TTS.
**An `openai_live` agent never sees a scenario's `context:`** — its session opens
on the agent's own context before the harness connects (#256) and reads no later
one; the run carries a `context_ignored` warning.
The judge is pipecat's `EvalJudge`, **Ollama by default** — but a scenario can
name another (#118): `judge: {provider, model, temperature, endpoint}` and
`simulator: {...}` are TurnCall columns beside `tool_mocks`, compiled into
pipecat's blocks at parse time. `provider` is a closed set (`ollama`, `openai`,
`anthropic`, `jev`) mapping to factories **TurnCall ships**, because pipecat's own
escape hatch is `factory` — a dotted path it hands to `importlib.import_module`,
which from a request body is remote code execution. A definition naming one
anywhere pipecat reads it (`judge.eval`, `judge.eval.explainer`,
`judge.transcription`, `simulator`, `user.speech`) is refused at the API boundary.

`jev` (#141) is the one that is **judge-only**, and structurally rather than by
a rule: the allowlist is split by role — `PROVIDERS` is what a persona may be,
since it is linked into a pipeline to speak, and `JUDGE_PROVIDERS` is the
superset pipecat accepts a classifier in — so `simulator: {provider: "jev"}`
fails the existing unknown-provider check with the role in the message. It takes
no temperature (a classifier is not a sampler), and it writes no prose, so the
explainer question below is what makes it usable. Temperature has no pipecat field
and rides in `extra`; it defaults to unset, and is dropped for models that
reject it — Anthropic and the OpenAI reasoning families — by the same rule the
call path follows. The **key is the platform's**, read from `ANTHROPIC_API_KEY`
/ `OPENAI_API_KEY` exactly as the agent's own LLM reads it: a credential a
scenario could set would be stored in JSONB, returned by a read and masked
forever after (#91), so `api_key` in a judge block is a 422. `endpoint` is the
one field that travels — an OpenAI-compatible gateway, or Ollama's URL. A raw `judge:` block inside `definition` still wins, so a
stored scenario's verdicts keep being decided by the model it named. Without any
of that, an `eval:` assertion needs a reachable Ollama and
errors without one, while `text_contains`/`function_call` build no judge at
all.

A judge can also be set **once**, for the platform: `EVAL_JUDGE_PROVIDER` /
`_MODEL` / `_TEMPERATURE` and the `EVAL_SIMULATOR_*` trio (#119). Precedence is
narrowest-wins — the scenario's block, then those, then pipecat's Ollama — and
a block is taken **whole**, never merged field by field, since a platform
`model` landing on a scenario's provider names a model that provider has never
heard of. There is **no run-level override**: a `judge` on `POST /v1/eval-runs`
is a 422, because a run is what it was queued as and two runs of one scenario
decided by different judges are incomparable with nothing on either row saying
why — the same reason mocks belong to the scenario. An inline scenario (#77)
carries its own, like the stored one it mirrors. On `PUT
/v1/eval-scenarios/{id}` those two fields are the only ones where a sent
**null** means something — "back to the platform default" — so they are applied
whenever they were sent, while every other field still only applies when it is
not null. Without that a scenario's judge was permanent the moment it had one.

**Who explained is TurnCall's choice too** (#139). Since 1.12 the verdict comes
from a classifier, and a second model — the explainer — writes the reason behind
every `no` and every verdict the judge was unsure of. For an LLM-backed judge
pipecat explains with the judging model itself, which is left exactly alone. For
a classifier-only judge (`jev`) there is no such model and pipecat falls back to
**its own default LLM service, a local Ollama** — so a judge pointed at a hosted
vendor would silently acquire a dependency on a service nobody provisioned, and
say so as an unreachable connection mid-run. TurnCall compiles the explainer from
the platform's configured judge instead, and where the platform has configured
none it turns reasons **off** explicitly: a verdict with probabilities and no
prose is worse than one with prose, and a verdict that *fails* on an
unconfigured service is worse than both. A raw `explainer:` inside a stored
`definition` still wins, like the rest of that block.

Which judge answered is then recorded and **acted on**. `harness_config` carries
`judge_provider` and `judge_temperature` beside `judge_service`/`judge_model`/
`judge_factory` (the first two are what the dotted path and `extra` swallowed),
plus `explainer_used`/`explainer_provider`/`explainer_model` — the absent-block
case records the judging model, because that is the model that explained,
and on `start_run` the resolved judge is compared with the last run of the same
scenario that reached a verdict — one query on `ix_eval_runs_scenario`. A
difference adds a `judge_changed` warning naming both, because a red run that
nobody can attribute to a judge swap is the expensive version of this. Only keys
the older snapshot actually recorded are compared: rows written before #119 have
no `judge_provider` and rows before #139 no `explainer_provider`, and reading
that absence as a change would announce one on every scenario's next run.

`harness_config` records **which code ran it** for the same reason:
`worker_version`, `worker_started_at`, and `worker_stale` — true when the
package's newest source file is younger than the process that imported it. A
packaged image bakes its source at build, so this stays false there; a
bind-mounted dev worker left running while the code moved under it reports
true, and the run carries a `worker_stale` warning saying when each happened.
That case is silent by construction — the run succeeds and the verdict looks
ordinary, while the feature the scenario depends on was simply not in the
process — and it cost a day and a database query to diagnose once already.

### Config
`EVAL_MAX_CONCURRENT_RUNS` (4), `EVAL_MAX_RUN_DURATION_SECONDS` (900). That
number is a **run** budget, split across the run's iterations to bound each one:
one iteration is abandoned as `errored` after `max(900/iterations, 180s)`,
floored so a 50-iteration run is not handed 18s per conversation. Unbudgeted, a
provider that accepts a connection and never answers held a worker slot for the
life of the process (#93). The janitor's cutoff for a claimed run is then that
arithmetic back out — `max(900, 180 × iterations) + 60s`, **per row** — because
there is no heartbeat, and a flat 900s swept healthy multi-iteration runs
mid-flight, which the CLI reported as a regression (#94). `EVAL_MAX_QUEUED_SECONDS`
(3600, the cutoff for a run never claimed), `EVAL_JANITOR_INTERVAL_SECONDS` (60),
`EVAL_MAX_ITERATIONS` (50), `EVAL_TTS_CACHE_DIR`. `EVAL_JUDGE_PROVIDER` /
`EVAL_JUDGE_MODEL` / `EVAL_JUDGE_TEMPERATURE` and `EVAL_SIMULATOR_*` are the
platform's judge and persona, all unset by default (#119).

### Key Files
- `evals/harness.py` — the bridge: real pipeline one end, pipecat's session the other
- `evals/runner.py` — the iteration loop, the snapshots, the budgets
- `evals/targets.py` — the three target forms; an id pins a version, a name resolves at run time
- `evals/run_warnings.py` — what a run tells its author that is not a verdict (mock that cannot fire, judge changed, stale worker)
- `evals/result_mapping.py` — one pipecat result -> one `results` entry, plus `derive_status`; the two mappers stay separate on purpose
- `evals/worker.py` — `turncall-eval-worker`: queue consumer, concurrency cap, janitor
- `evals/scenario.py` — parse/validate a stored definition; modality merge
- `evals/bot_server.py` — `LoopbackBot`: the iteration's loopback server; a build that raises is the iteration's error, not the closed socket
- `orchestrator/transport_factory.py` — `create_eval_transport(websocket, flags)`
- `api/v1/evals.py`, `storage/repositories/eval_repo.py`
- See `adr/0018-eval-transport-bridge-and-worker.md`

## Lesson: Verifier on turncall: a stub TTS must keep the factory's text transforms

On kobikis/turncall, `tests/harness/stubs.install_stub_providers` replaces `pipeline_factory._create_tts_service`, and the stage-direction and markdown transforms are passed into the real TTS constructor (`_tts_text_transforms`). A Verifier stub that subclasses `StubTTS` without passing `text_transforms=pipeline_factory._tts_text_transforms(<ServiceClass>, config)` sees narration reach the voice and would report a false failure. To test what a voice receives, subclass `StubTTS`, set `expression_adapter_class` from the real service, and pass the factory's transforms. Also set a dummy provider key env var (e.g. CARTESIA_API_KEY), or the call refuses with MissingProviderKeyError.
