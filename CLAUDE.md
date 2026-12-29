# TurnCall

Production voice agent platform. API-only backend for real-time AI voice agents over Twilio and Telnyx PSTN, WebRTC browser calls, WhatsApp Business (voice + text), and SMS/chat text conversations.

## Stack

- **Runtime**: Python 3.12, FastAPI, Pipecat 1.18
- **Database**: PostgreSQL (asyncpg + SQLAlchemy async + Alembic)
- **Cache**: Redis
- **Telephony**: Twilio Voice + Media Streams (WebSocket) · Telnyx Call Control + media streaming (WebSocket)
- **WhatsApp**: WhatsApp Cloud API + Pipecat WhatsAppClient (voice calls + text messages)
- **SMS/Chat**: Twilio SMS + Chat API (text conversations with session management)
- **WebRTC**: Pipecat SmallWebRTCTransport (browser calls)
- **Video Avatar**: HeyGen LiveAvatar via Pipecat HeyGenVideoService (WebRTC only; cascade and S2S)
- **STT**: Deepgram Nova-3 (streaming, the `nova-3-general` default) · OpenAI Whisper · ElevenLabs Scribe · Cartesia Ink · AssemblyAI Universal-Streaming · xAI (`grok-voice-transcribe-2.0`)
- **LLM**: OpenAI GPT-4o-mini · Anthropic Claude (Sonnet, Haiku, Opus) · Ollama (local models) · Google Gemini · OpenRouter (multi-model + fallback routing) · xAI Grok · Any OpenAI-compatible endpoint
- **S2S**: OpenAI Realtime · Gemini Live · Amazon Nova Sonic · Grok Voice · Eleven Realtime (native audio-in/audio-out)
- **TTS**: Deepgram Aura-2 · OpenAI Realtime TTS · ElevenLabs Flash v2.5 · Cartesia Sonic-3.6 · xAI voices
- **VAD**: Silero (barge-in / interruption handling)
- **Turn Detection**: Smart Turn V3 (ML-based, local ONNX)
- **Voicemail**: Pipecat VoicemailDetector (1.12: one processor over an `LLMClassifier`) with retry backoff
- **Knowledge Base**: pgvector (RAG), OpenAI embeddings, pypdf
- **Logging**: Loguru

## Quick Start

```bash
cp env.example .env        # Add TWILIO, OPENAI, DEEPGRAM, ELEVENLABS keys
make docker-up             # Start Postgres + Redis + TurnCall API (:8090) + LocalStack
make migrate               # Create database tables
make run                   # Host-mode dev server w/ reload (stop the turncall container first — both bind :8090)
./examples/<name>/run.sh   # Run any example (reads TURNCALL_NUMBER, TWILIO_PN_SID, PUBLIC_BASE_URL from .env)
```

## Project Structure

```
src/turncall/
  api/v1/          # REST API endpoints + Pydantic schemas (incl. /chat)
  auth/            # API key auth, RBAC, dependencies
  config/          # Settings (env vars via pydantic-settings + dotenv)
  domain/          # Enums, immutable models, call + session state machines
  events/          # Webhook delivery, server events, signing
  orchestrator/    # Pipecat pipeline: serializer, factory, call runner, session, tools, VAD, smart turn
  campaigns/       # Campaign worker: dialler pass, process entrypoint, wake-up list
  services/        # Call opening, call control, SMS/chat orchestration, WhatsApp chat, LLM text completion, template rendering, document ingestion, retrieval, weighted routing, post-call analysis
  storage/         # SQLAlchemy models, repositories, database/redis
  adapters/        # Object storage (local filesystem, S3)
  webhooks/        # Twilio handlers (voice + SMS), WhatsApp handlers (voice + text), media stream WS
```

## Key Commands

```bash
make run              # Dev server with reload
make test             # pytest with coverage (hermetic — excludes `live`)
make test-live        # real providers, needs credentials; skips what it lacks
make lint             # ruff check
make format           # ruff format
make migrate          # alembic upgrade head (runs in docker; make docker-up first)
make docker-up        # Postgres + Redis + TurnCall API + LocalStack
make load-test        # concurrent calls per pod on stub providers (#200; docs/guides/capacity.mdx)
turncall-demo         # the website demo: agents from a file over WebRTC, no DB/Redis (docs/guides/website-demo.mdx)
```

**In the software factory's sandbox** (you're in it if `/home/agent/venv` exists), every
dependency is already installed in `/home/agent/venv`, the Run Recipe's Warm step. Use that venv:
don't `uv sync` into `.venv`, because that tries to fetch the spaCy model from GitHub, which the
sandbox can't reach. Set it up once per sandbox (seconds: it installs only turncall itself):

```bash
export UV_PROJECT_ENVIRONMENT=/home/agent/venv PATH="/home/agent/venv/bin:$PATH"
uv sync --frozen --extra dev --no-build --no-install-package en-core-web-sm --no-install-package coremltools --no-install-package docopt
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-deps /opt/wheels/en_core_web_sm-3.8.0-py3-none-any.whl
pytest tests/unit -q             # integration tests also need Postgres + Redis: docs/agents/run-recipe.md, ## Test
```

## Read before you change an area

The details live in `docs/agents/reference/`, one page per area: contracts, defaults,
the reasons behind them and the rules that are easy to break. **Before you change or
review code in an area, read its page**, and update it in the same pull request when
what it says changes. Read only the pages you need.

| Page | Read it for |
|---|---|
| [`environment.md`](docs/agents/reference/environment.md) | an environment variable or `config/settings.py`; what each one does, its default and when it is required. A new one gets a row there |
| [`providers.md`](docs/agents/reference/providers.md) | STT, LLM, TTS or S2S providers, models, voices and failover (`orchestrator/pipeline_factory.py`, `services/*_models.py`), and a project's own keys (`services/credentials.py`) |
| [`calls.md`](docs/agents/reference/calls.md) | how a call is opened and run (`services/call_opening.py`, `orchestrator/call_runner.py`), call-init and inline agents, and actions on a live call |
| [`carriers.md`](docs/agents/reference/carriers.md) | Twilio, Telnyx or Asterisk: `adapters/telephony/`, `webhooks/`, the serializers, transfers and DTMF |
| [`text.md`](docs/agents/reference/text.md) | SMS, the Chat API, text sessions, phone number config, WhatsApp text and voice |
| [`audio-and-video.md`](docs/agents/reference/audio-and-video.md) | `orchestrator/avatar*.py`, `ambience.py`, `noise_suppression.py` |
| [`website-demo.md`](docs/agents/reference/website-demo.md) | `demo/`, the `turncall-demo` process |
| [`knowledge-base.md`](docs/agents/reference/knowledge-base.md) | documents, retrieval and its three modes (`services/retrieval.py`, `services/document_ingestion.py`) |
| [`agent-versions.md`](docs/agents/reference/agent-versions.md) | publishing agent versions, weighted routing, buying numbers |
| [`skills.md`](docs/agents/reference/skills.md) | a project's skills (`services/skills.py`, `services/skill_library.py`, `orchestrator/skill_loader.py`), on calls and in text |
| [`procedures.md`](docs/agents/reference/procedures.md) | step graphs (`domain/procedure*.py`, `orchestrator/procedures.py`) |
| [`tools.md`](docs/agents/reference/tools.md) | built-in, webhook and MCP tools, and how invocations are recorded (`orchestrator/tool_bridge.py`, `services/chat_tools.py`, `services/mcp_client.py`) |
| [`webhook-events.md`](docs/agents/reference/webhook-events.md) | `events/`: event payloads, `ended_reason`, delivery and signing |
| [`after-the-call.md`](docs/agents/reference/after-the-call.md) | takeaways and post-call analysis (`services/call_analysis.py`) |
| [`data-protection.md`](docs/agents/reference/data-protection.md) | the suppression list, redaction, retention and the audit log |
| [`limits-and-shutdown.md`](docs/agents/reference/limits-and-shutdown.md) | live-call and rate limits (`services/limits.py`), draining on a deploy (`services/drain.py`), the Helm chart |
| [`campaigns.md`](docs/agents/reference/campaigns.md) | `campaigns/`: the worker, calling windows, retries |
| [`evals.md`](docs/agents/reference/evals.md) | `evals/` and `cli/`: scenarios, simulations, judges, audio runs. Read it before writing a scenario too |
| [`pipecat.md`](docs/agents/reference/pipecat.md) | anything else in `orchestrator/`: what each module there is for |

Add new detail to a page, never here: this file is loaded into every agent session, so
each line costs money and attention on every task. `tests/unit/test_agent_reference.py`
keeps it short and every page listed.

## Rules for every change

- Only `orchestrator/` imports Pipecat.
- A voice edge opens its call with `services/call_opening.open_call` and runs it with
  `orchestrator/call_runner.run_call`, and repeats none of their steps.
- A route that changes agents, skills, credentials, phone numbers, API keys or projects
  takes `audit: Audit`.

## Pipeline

Cascade (default):
```
transport.input → STT → [VoicemailDetector] → user_agg (VAD + SmartTurnV3) → [KnowledgeRetrieval] → ProcedureWindow → LLM → MoveAfterSpeech → TTS → [VM gate] → transport.output → asst_agg → observability
```

S2S (`pipeline_mode: "s2s"`):
```
transport.input → user_agg (VAD on pipecat_vad) → [caller speech timer, server_vad] → S2S_LLM → [Avatar] → transport.output → asst_agg → observability
```

SMS/Chat (text-only):
```
inbound message → session lookup/create → message history → [KB retrieval]
  → [chat_tools: webhook + MCP] → LLM chat completion (tool loop) → store reply → respond
```

## API Convention

- Response: `{"success": true, "data": ...}`
- Auth: `Authorization: Bearer tc_...`
- Errors: `{"success": false, "error": "...", "code": "..."}`
- Project-scoped: all queries filtered by API key's project
- TwiML: single `callId` param + `statusCallback`

## Agent skills

### Issue tracker

GitHub Issues in `kobikis/turncall`, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical roles under their default names: `needs-triage`, `needs-info`,
`ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Committing

`git commit -s`. CI's `dco` job fails a pull request carrying any commit
without a `Signed-off-by:` trailer, and `Co-Authored-By:` does not satisfy it.
`.claude/rules/common/git-workflow.md` has the recovery commands.

### Domain docs

Single-context: `CONTEXT.md` and `adr/` at the repo root — not `docs/adr/`, which
is where the sibling builder repo puts its ADRs. See `docs/agents/domain.md`.

### Agent map and Run Recipe

- `docs/agents/agent-map.md`: what the repo is, where things live, commands, what not to touch.
- `docs/agents/run-recipe.md`: how to boot, seed, health-check and test the app (Postgres + Redis).

## Lesson: Pipecat 1.19 dropped deepgram-sdk; TurnCall imports it nowhere

From Pipecat 1.19, `DeepgramSTTService` (Nova) opens Deepgram's `/v1/listen` WebSocket itself, and `pipecat-ai[deepgram]` no longer requires `deepgram-sdk`. On kobikis/turncall, nothing in `src/` or `tests/` imports `deepgram` either. Spec #580 said TurnCall imports it for eval transcription and agent config warnings, which was not true. `deepgram-sdk` stays a direct dependency only by that spec's decision. Before writing a spec that justifies a dependency by 'X imports it', grep for the import.
