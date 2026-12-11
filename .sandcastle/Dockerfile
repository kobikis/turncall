# syntax=docker/dockerfile:1
FROM node:22-bookworm

# Install system dependencies
RUN apt-get update && apt-get install -y \
  git \
  curl \
  jq \
  && rm -rf /var/lib/apt/lists/*

# Install GitHub CLI
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
  && apt-get update && apt-get install -y gh \
  && rm -rf /var/lib/apt/lists/*

# Playwright with Chromium and its system libraries: the Verifier exercises the
# booted app with throwaway Playwright scripts, which require("playwright") from any folder.
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright NODE_PATH=/usr/local/lib/node_modules
RUN npm install -g playwright@1.65.2 \
  && playwright install --with-deps chromium \
  && chmod -R a+rX /ms-playwright \
  && rm -rf /var/lib/apt/lists/*

# The factory's finish check: a Claude Code Stop hook that won't let an Implementer finish while the
# repo's tests fail. Root-owned managed settings, which a repo's own .claude/settings.json can't disable.
COPY <<'FINISH_CHECK_HOOK' /opt/factory/finish-check.mjs
// The Software Factory's finish check: a Claude Code Stop hook. Installed by the sandbox image; don't edit.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const COMPLETE = "<promise>COMPLETE</promise>";
const MAX_CONTINUATIONS = 2;
const TAIL_CHARS = 4000;
const REPORT_PREFIX = "FACTORY_FINISH_CHECK ";
const STATE_DIR = process.env.FACTORY_FINISH_CHECK_STATE_DIR || join(tmpdir(), "factory-finish-check");

function readStdin() {
  return new Promise((resolve) => {
    let data = "";
    process.stdin.setEncoding("utf8");
    process.stdin.on("data", (chunk) => (data += chunk));
    process.stdin.on("end", () => resolve(data));
  });
}

function report(check) {
  process.stderr.write(REPORT_PREFIX + JSON.stringify(check) + "\n");
}

function plural(count, noun) {
  return count + " " + noun + (count === 1 ? "" : "s");
}

function duration(seconds) {
  return seconds % 60 === 0 ? plural(seconds / 60, "minute") : plural(seconds, "second");
}

/** The end of the output, from a line start, at most TAIL_CHARS long. */
function tail(output) {
  const trimmed = output.trimEnd();
  if (trimmed.length <= TAIL_CHARS) return trimmed;
  const end = trimmed.slice(-TAIL_CHARS);
  const newline = end.indexOf("\n");
  return newline === -1 ? end : end.slice(newline + 1);
}

/** Runs the command in its own process group, which is killed whole past the time limit. */
function runTests(command, cwd, timeoutSeconds) {
  return new Promise((resolve) => {
    let output = "";
    let timedOut = false;
    let settled = false;
    const settle = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(result);
    };
    const keep = (chunk) => {
      output = (output + chunk).slice(-TAIL_CHARS * 4);
    };
    const child = spawn("sh", ["-c", command], { cwd, detached: true, stdio: ["ignore", "pipe", "pipe"] });
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", keep);
    child.stderr.on("data", keep);
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        process.kill(-child.pid, "SIGKILL");
      } catch {}
      // Something that left the process group may hold the output open: don't wait for it.
      setTimeout(() => settle({ passed: false, timedOut, output }), 2000).unref();
    }, timeoutSeconds * 1000);
    child.on("error", (error) => settle({ passed: false, timedOut: false, output: String(error.message) }));
    child.on("close", (code) => settle({ passed: !timedOut && code === 0, timedOut, output }));
  });
}

function countFile(session) {
  return join(STATE_DIR, String(session || "session").replace(/[^A-Za-z0-9_-]/g, "_") + ".json");
}

function readCount(file) {
  try {
    const count = JSON.parse(readFileSync(file, "utf8")).continuations;
    return typeof count === "number" ? count : 0;
  } catch {
    return 0;
  }
}

function writeCount(file, count) {
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    writeFileSync(file, JSON.stringify({ continuations: count }));
    return true;
  } catch {
    return false;
  }
}

async function main() {
  let input;
  try {
    input = JSON.parse(await readStdin());
  } catch {
    return;
  }
  const command = process.env.FACTORY_FINISH_CHECK_COMMAND;
  if (!command || input.hook_event_name !== "Stop") return;
  if (!String(input.last_assistant_message || "").includes(COMPLETE)) return;
  const timeoutSeconds = Number(process.env.FACTORY_FINISH_CHECK_TIMEOUT_SECONDS) || 600;

  const file = countFile(input.session_id);
  // A stop that isn't a continuation starts the turn's count again.
  const active = input.stop_hook_active === true;
  const count = active ? readCount(file) : 0;
  if (!active) writeCount(file, 0);

  const result = await runTests(command, input.cwd || process.cwd(), timeoutSeconds);
  if (result.passed) {
    report({ outcome: "passed", command });
    return;
  }
  const output = tail(result.output);
  const failed = { outcome: "failed", command, output, ...(result.timedOut && { timedOut: true, timeLimitSeconds: timeoutSeconds }) };
  // A continuation it can't count is never blocked, so the check can't loop.
  const continuation = count + 1;
  if (count >= MAX_CONTINUATIONS || !(writeCount(file, continuation) || !active)) {
    report(failed);
    return;
  }
  report({ ...failed, continuation });
  const why = result.timedOut
    ? "ran past their time limit of " + duration(timeoutSeconds) + ", which counts as failing"
    : "fail";
  const reason = [
    "Finish check: the repo's tests (" + JSON.stringify(command) + ") " + why + ", so you can't finish yet (continuation " + continuation + " of " + MAX_CONTINUATIONS + ").",
    "Fix what fails, commit, and end with " + COMPLETE + " again. If the tests still fail after this, the attempt fails as 'tests still failing'.",
    "",
    "The end of the test output:",
    "",
    output || "(no output)",
  ].join("\n");
  process.stdout.write(JSON.stringify({ decision: "block", reason }) + "\n");
}

main().then(
  () => process.exit(0),
  (error) => {
    process.stderr.write("finish check: " + (error && error.message ? error.message : String(error)) + "\n");
    process.exit(0);
  },
);
FINISH_CHECK_HOOK
COPY <<'FINISH_CHECK_SETTINGS' /etc/claude-code/managed-settings.json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "node /opt/factory/finish-check.mjs",
            "timeout": 1200
          }
        ]
      }
    ]
  }
}
FINISH_CHECK_SETTINGS

# --- Supply-chain guards (README "Supply-chain guards") ---
# The agent's global npm config: no version published under 3 days ago, and no dependency install
# scripts. A step below that needs one package's install script runs
# `npm rebuild --ignore-scripts=false <package>` after installing it.
RUN npm install -g npm@11.21.3
COPY <<'SANDBOX_NPMRC' /usr/local/etc/npmrc
# The Software Factory's npm defaults for agents. Installed by the sandbox image; don't edit.
# No version published under 3 days ago (npm 11.10+).
min-release-age=3
# No dependency install scripts. Run one package's with: npm rebuild --ignore-scripts=false <package>
ignore-scripts=true
SANDBOX_NPMRC
# --- End of supply-chain guards ---

# This repo's own toolchain (language runtimes, system packages) goes here.
# TurnCall needs Python 3.12 (bookworm ships 3.11, so uv provides it, shared under /opt), plus
# PostgreSQL with pgvector and Redis, which the integration tests use. Both servers run as the
# agent user from the test command: nothing here starts them.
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

# --- Sandbox hardening: keep this block after every root install ---
# tini runs as PID 1 and reaps the agent's orphaned processes, as `docker run --init` would (Sandcastle can't pass
# --init). util-linux's setpriv sets no_new_privs on every command the factory runs in the sandbox.
RUN apt-get update && apt-get install -y --no-install-recommends tini util-linux \
  && rm -rf /var/lib/apt/lists/*
# No setuid or setgid binaries: no Run needs one (the agent never uses su, sudo or newgrp, and Playwright starts
# Chromium without its setuid sandbox), and the build fails if one is left.
RUN find / -xdev -perm /6000 -type f -exec chmod a-s {} + \
  && test -z "$(find / -xdev -perm /6000 -type f)"
# --- End of sandbox hardening ---

# Build-args for UID/GID alignment: sandcastle docker build-image
# defaults these to the host user's UID/GID so image-built files
# and bind-mounted files share an owner without runtime chown.
ARG AGENT_UID=1000
ARG AGENT_GID=1000

# Rename the base image's "node" user to "agent" and align UID/GID.
RUN groupmod -o -g $AGENT_GID node && usermod -o -u $AGENT_UID -g $AGENT_GID -d /home/agent -m -l agent node
USER ${AGENT_UID}:${AGENT_GID}

# Install Claude Code CLI
RUN curl -fsSL https://claude.ai/install.sh | bash

# Add Claude to PATH
ENV PATH="/home/agent/.local/bin:$PATH"

# Matt Pocock's skills: every factory Run starts with a /mattpocock-skills:<skill> prompt.
# Installed for the agent user, so Claude Code loads the plugin in every session.
RUN claude plugin marketplace add mattpocock/skills \
  && claude plugin install mattpocock-skills@mattpocock

WORKDIR /home/agent

# In worktree sandbox mode, Sandcastle bind-mounts the git worktree at the sandbox repo dir
# and overrides the working directory to it at container start. tini is PID 1 (see "Sandbox hardening").
ENTRYPOINT ["/usr/bin/tini", "--", "sleep", "infinity"]
