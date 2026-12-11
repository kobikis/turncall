# TurnCall's toolchain, on the factory's Base image (see the factory's docs, "Sandbox images").
# Python 3.12 (bookworm ships 3.11, so uv provides it, shared under /opt), plus PostgreSQL with
# pgvector and Redis, which the integration tests use. Both servers run as the agent user from
# the test command: nothing here starts them.
ARG FACTORY_BASE_IMAGE
FROM ${FACTORY_BASE_IMAGE}

USER root
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON=3.12
# pgvector for PostgreSQL 15 isn't in bookworm's own archive, so both come from the PostgreSQL project's apt repo.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
  && install -d /usr/share/postgresql-common/pgdg \
  && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
  && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" > /etc/apt/sources.list.d/pgdg.list \
  && apt-get update && apt-get install -y --no-install-recommends postgresql-15 postgresql-15-pgvector redis-server \
  && rm -rf /var/lib/apt/lists/*
ENV PATH="/usr/lib/postgresql/15/bin:$PATH"
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL=/usr/local/bin sh \
  && uv python install 3.12 \
  && chmod -R a+rX /opt/uv-python

USER agent
