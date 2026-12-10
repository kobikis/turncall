# Run Recipe

TurnCall is an API-only service: there is no UI, so a Verifier exercises it over HTTP on port 8090.
It needs PostgreSQL (with the `vector` extension) and Redis, which the sandbox image provides
(`postgresql`, `postgresql-15-pgvector`, `redis-server`, `uv`, Python 3.12) but does not start.

## Boot

```sh
uv sync --locked --extra dev --no-build
export PATH="$PWD/.venv/bin:$PATH"
export PGDATA=/tmp/pgdata
initdb -U turncall --auth=trust -D "$PGDATA" >/dev/null
pg_ctl -D "$PGDATA" -o "-k /tmp" -l /tmp/pg.log -w start
createdb -h /tmp -U turncall turncall
psql -h /tmp -U turncall turncall -c 'CREATE EXTENSION IF NOT EXISTS vector'
redis-server --daemonize yes --save "" >/dev/null
export DATABASE_URL=postgresql+asyncpg://turncall@localhost:5432/turncall
export REDIS_URL=redis://localhost:6379/0
alembic upgrade head
python -m turncall            # listens on :8090
```

`--no-build` keeps uv to wheels only, as the sandbox's supply-chain rule asks. The local project is
still built (hatchling) because it is installed editable; if a locked dependency has no wheel the sync
fails and that package needs `--no-build-package`-style handling with a note here.

## Seed

None. Create a project and first API key with the platform key:
`curl -X POST localhost:8090/v1/projects -H "X-Platform-Key: $PLATFORM_API_KEY" ...` (see
`docs/api-reference`). Calls need provider keys; most checks can use the harness stubs in `tests/harness/`.

## Health check

`curl -fs http://localhost:8090/ready` succeeds once the app is up (503 while draining). Wait up to 60 seconds.

## Required secrets

- `PLATFORM_API_KEY` — gates project / first-API-key creation. Any dev string works.
- `API_KEY_HASH_SECRET` — pepper for API-key hashing. Any random dev string.
- `CREDENTIAL_ENCRYPTION_KEY` — Fernet key for stored secrets, only if a check saves one. Generate with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
- `OPENAI_API_KEY` — LLM/TTS; only for checks that place a real call or text turn. Use a dev/test key.
- `DEEPGRAM_API_KEY` — streaming STT/TTS; only for real-call checks. Use a dev/test key.

## Test

```sh
set -e
uv sync --locked --extra dev --no-build
export PATH="$PWD/.venv/bin:$PATH"
export PGDATA="$(mktemp -d)/pg"
initdb -U turncall --auth=trust -D "$PGDATA" >/dev/null
pg_ctl -D "$PGDATA" -o "-k /tmp" -l /tmp/pg.log -w start
createdb -h /tmp -U turncall turncall
psql -h /tmp -U turncall turncall -c 'CREATE EXTENSION IF NOT EXISTS vector'
redis-server --daemonize yes --save "" >/dev/null
export DATABASE_URL=postgresql+asyncpg://turncall@localhost:5432/turncall
export REDIS_URL=redis://localhost:6379/0
alembic upgrade head
COVERAGE_CORE=sysmon pytest -n auto --dist worksteal
```

Time limit: 15 minutes
