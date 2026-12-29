# Run Recipe

TurnCall is an API-only service: there is no UI, so a Verifier exercises it over HTTP on port 8090.
It needs PostgreSQL (with the `vector` extension) and Redis, which the sandbox image provides
(`postgresql`, `postgresql-15-pgvector`, `redis-server`, `uv`, Python 3.12) but does not start.

## Boot

```sh
export UV_PROJECT_ENVIRONMENT=/home/agent/venv
uv sync --frozen --extra dev --no-build --no-install-package en-core-web-sm --no-install-package coremltools --no-install-package docopt
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-deps /opt/wheels/en_core_web_sm-3.8.0-py3-none-any.whl
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PGDATA=/tmp/pgdata
initdb -U turncall --auth=trust -E UTF8 --locale=C.UTF-8 -D "$PGDATA" >/dev/null
pg_ctl -D "$PGDATA" -o "-k /tmp" -l /tmp/pg.log -w start
createdb -h /tmp -U turncall turncall
psql -h /tmp -U turncall turncall -c 'CREATE EXTENSION IF NOT EXISTS vector'
redis-server --daemonize yes --save "" >/dev/null
export DATABASE_URL=postgresql+asyncpg://turncall@localhost:5432/turncall
export REDIS_URL=redis://localhost:6379/0
alembic upgrade head
python -m turncall            # listens on :8090
```

How it installs, in the factory's sandbox (Linux, arm64 on an Apple Silicon Mac):

- The virtualenv is `/home/agent/venv`, outside the checkout, and the image already has every
  dependency in it (`## Warm`, below): `uv sync` here only installs the project itself, editable, and
  whatever the branch's `uv.lock` changed.
- `--no-build` keeps uv to wheels only, as the sandbox's supply-chain rule asks. The local project is
  still built (hatchling) because it is installed editable.
- `--frozen`, not `--locked`: the spaCy model `en_core_web_sm` is a direct GitHub-release URL, and the
  sandbox reaches github.com only through the factory's git route, so uv can't fetch it to check the
  lock. It is skipped here and installed from the wheel `.sandcastle/Dockerfile` downloads at build
  time (checked against uv.lock's hash). CI still runs `uv sync --locked`, which catches a stale lock.
- `coremltools` is skipped: it is only for CoreML smart-turn on macOS, and has no Linux arm64 wheel.
- `docopt` is skipped: it ships no wheel at all, and only `num2words`'s command-line script uses it.
- `initdb -E UTF8 --locale=C.UTF-8`: the sandbox has no locale, and initdb would otherwise make a
  SQL_ASCII cluster that refuses non-ASCII text.
- Tests that need pipecat's Daily transport (`needs_daily`) skip on Linux arm64, where `daily`'s
  native library can't load on Debian bookworm; CI runs them (see `tests/native_deps.py`).
- If you bump `en_core_web_sm`, change its URL and hash in `.sandcastle/Dockerfile` and here.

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

## Warm

```sh
# The dependencies, once per image build, so a Run's Test and Boot don't download and install
# them every time (torch, pipecat, spaCy: well over a gigabyte). Same options as Test's sync,
# plus --no-install-project: the source isn't here, only the inputs below.
export UV_PROJECT_ENVIRONMENT=/home/agent/venv
uv sync --frozen --extra dev --no-build --no-install-project --no-install-package en-core-web-sm --no-install-package coremltools --no-install-package docopt
```

No template database: `alembic/env.py` imports the app's models (`turncall.storage.models`), so
migrating here would make `src/` an input and rebuild the image on nearly every commit. Test still
migrates a fresh database, which takes seconds.

## Warm inputs

- `pyproject.toml`
- `uv.lock`

## Sync

```sh
# Warm's own command: brings the virtualenv in line with a branch that changed the lock.
export UV_PROJECT_ENVIRONMENT=/home/agent/venv
uv sync --frozen --extra dev --no-build --no-install-project --no-install-package en-core-web-sm --no-install-package coremltools --no-install-package docopt
```

Time limit: 10 minutes

## Test

```sh
set -e
# An agent may leave its own test run going in the background when it stops; the two runs
# would share the CPUs and push this one past its time limit. Stop it first.
pkill -f "agent/venv/bin/pytes[t]" || true
export UV_PROJECT_ENVIRONMENT=/home/agent/venv
uv sync --frozen --extra dev --no-build --no-install-package en-core-web-sm --no-install-package coremltools --no-install-package docopt
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-deps /opt/wheels/en_core_web_sm-3.8.0-py3-none-any.whl
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PGDATA="$(mktemp -d)/pg"
initdb -U turncall --auth=trust -E UTF8 --locale=C.UTF-8 -D "$PGDATA" >/dev/null
# A free port of its own: a Postgres left running from Boot or from an agent's own run of
# these steps holds 5432 or the port that run used.
PGPORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
pg_ctl -D "$PGDATA" -o "-k /tmp -p $PGPORT" -l "$PGDATA.log" -w start
createdb -h /tmp -p "$PGPORT" -U turncall turncall
psql -h /tmp -p "$PGPORT" -U turncall turncall -c 'CREATE EXTENSION IF NOT EXISTS vector'
# Redis stays on 6379 (some tests name it); if one is already running this one exits and the
# tests share it, each worker in a database of its own.
redis-server --daemonize yes --save "" >/dev/null
export DATABASE_URL="postgresql+asyncpg://turncall@localhost:$PGPORT/turncall"
export REDIS_URL=redis://localhost:6379/0
alembic upgrade head
# Four workers, not one per CPU: under full load the integration tests' real-time
# waits (calls, campaign pacing) time out in the sandbox. A few (the wait-reassurance
# tests) still miss their waits now and then in the full parallel run and pass alone,
# so the tests that failed get one serial re-run; a test that fails twice fails the step.
COVERAGE_CORE=sysmon pytest -n 4 --dist worksteal || pytest --last-failed --last-failed-no-failures none -q
```

Time limit: 15 minutes

## Test (one file)

```sh
export UV_PROJECT_ENVIRONMENT=/home/agent/venv
uv sync --frozen --extra dev --no-build --no-install-package en-core-web-sm --no-install-package coremltools --no-install-package docopt
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-deps /opt/wheels/en_core_web_sm-3.8.0-py3-none-any.whl
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PGDATA="$(mktemp -d)/pg"
initdb -U turncall --auth=trust -E UTF8 --locale=C.UTF-8 -D "$PGDATA" >/dev/null
pg_ctl -D "$PGDATA" -o "-k /tmp" -l "$PGDATA.log" -w start
createdb -h /tmp -U turncall turncall
psql -h /tmp -U turncall turncall -c 'CREATE EXTENSION IF NOT EXISTS vector'
redis-server --daemonize yes --save "" >/dev/null
export DATABASE_URL=postgresql+asyncpg://turncall@localhost:5432/turncall
export REDIS_URL=redis://localhost:6379/0
alembic upgrade head
pytest {file} --junitxml={report}
```

Time limit: 10 minutes

The factory runs a Ticket's cited tests this way on the code from before the Ticket, in a sandbox of
its own, so the usual ports are free. The lines above `pytest` run once, the last one once per file.
No `set -e`: it would end the check at the first failing test, which is the result it looks for.

## Lint

```sh
/home/agent/venv/bin/ruff check src/ tests/ examples/
```

The same folders as CI's lint job. The full path, because Lint runs before Test has put the virtualenv
on the PATH.

## Docs

What the finish check runs after the tests, as CI does before them, so a stale `docs/openapi.json`
(`make gen-openapi` rewrites it) is fixed before the pull request. The PATH is set again because Test's
own setting doesn't reach this command.

- generated: PATH=/home/agent/venv/bin:$PATH make check-openapi check-docs-nav
