# Agent map

TurnCall: production voice-agent platform. API-only backend (Python 3.12, FastAPI, Pipecat 1.18,
PostgreSQL + pgvector, Redis) for AI voice agents over Twilio/Telnyx/Asterisk phone lines, WebRTC,
WhatsApp, and SMS/chat. `CLAUDE.md` lists the reference pages in
`docs/agents/reference/`; read the page for the area you touch.

## Where things live

- `src/turncall/` — the code. `api/v1/` REST routes + schemas, `services/` business logic,
  `orchestrator/` the Pipecat pipeline (**the only package that imports Pipecat**), `webhooks/` carrier
  edges, `storage/` models + repositories, `campaigns/`, `evals/`, `domain/`, `events/`.
- `tests/` — `unit/`, `integration/` (needs Postgres + Redis), `harness/` (fake carriers, second server
  process), `e2e/`, `live/` (real providers, excluded by default).
- `alembic/` — migrations. `adr/` and `CONTEXT.md` — decisions and glossary (repo root, not `docs/adr/`).
- `docs/` — Mintlify docs; `docs/openapi.json` is generated. `docs/agents/` — this folder.
- `examples/`, `scripts/`, `localstack/` (docker-compose), `.github/workflows/ci.yml`.

## Commands

```sh
uv sync --locked --extra dev      # install (CI's way); or: pip install -e ".[dev]"
# in the factory's sandbox: the deps are already in /home/agent/venv; set it up as
# CLAUDE.md's "Key Commands" says (never uv sync into .venv there)
make lint                         # ruff check src/ tests/
make format                       # ruff fix + format
make typecheck                    # mypy
make test                         # pytest + coverage; excludes `live`
make migrate                      # alembic upgrade head (in docker)
make check-openapi                # fails if docs/openapi.json is stale (make gen-openapi)
make check-docs-nav
```

Integration tests need `DATABASE_URL` (Postgres with pgvector) and Redis; see `run-recipe.md`.

## Conventions

- Commit with `git commit -s` (CI's `dco` job rejects unsigned commits).
- Immutable data, small files, validate at boundaries (`.claude/rules/common/`).
- Changing an API route: regenerate `docs/openapi.json` and keep the docs nav in step.
- Mutating routes under agents/skills/credentials/phone-numbers/api-keys/projects need `audit: Audit`.
- New call edges go through `services/call_opening.open_call` and `orchestrator/call_runner.run_call`.

## Do not touch

- Never commit secrets or `.env*` files (only `env.example`). Never create `.sandcastle/.env`.
- Don't rotate `CREDENTIAL_ENCRYPTION_KEY` or `API_KEY_HASH_SECRET` in any config.
- Don't edit applied Alembic migrations; add a new one.
- Don't import Pipecat outside `orchestrator/`; don't edit `uv.lock` by hand (`uv lock`).
- `docs/openapi.json` is generated: don't hand-edit.
- Don't run `make test-live` (real providers, real money) without being asked.
