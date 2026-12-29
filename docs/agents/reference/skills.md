# Skills

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Skills

A project's versioned capabilities (#421; the resource is #423): `name`
(tool-name shaped, `^[a-z_][a-z0-9_]*$`, ≤64, shared by the versions and never
edited), `description` (when to use it), `instructions`, `tools` (the agent's
`ToolDefinitionSchema` and rules; a refusal names `tools[i] '<name>'`; a
built-in's name is refused) and `knowledge_bases` (the link fields, each a KB
of the project). Each row of `skills` is a version, with the agent lifecycle
above: create is a draft (the next version of an existing name), `PUT` edits a
draft only (409 otherwise), publish archives the name's other published
version, rollback restores an archived one and archives the live one. Writes
to one name serialize on an advisory lock (`skill_repo.lock_name`).

```
POST /v1/skills                       # draft vN of `name`
GET  /v1/skills                       # ?name= ?state= ?page= ?limit= (≤200), newest first
GET  /v1/skills/{id}
PUT  /v1/skills/{id}                  # draft only; fields sent replace, the rest kept
POST /v1/skills/{id}/publish
POST /v1/skills/{id}/rollback
DELETE /v1/skills/{id}                # one version; 409 naming the agents while any lists the name
GET  /v1/skills/{name}/agents         # draft + published agent versions listing it, the version each resolves to
```

`skills.tools` is `SealedTools`: webhook secrets sealed at rest and masked on
read by the agent config's own rule for `tools` (`map_tools` /
`sanitize_tools`), and sampled by the startup key check. A tool sent back
with its secret as the mask (`***`, all a read shows) keeps the secret its
name holds — the draft's own, else the name's newest version with it
(`config_secrets.keep_masked_tool_secrets`, `skills._keep_secrets`); a mask
nothing fills is a 422 on `tools[i].webhook_secret`, never a stored `***`. Audited as
`resource_type: skill` (`audit_log.skill_state`).

**Safety at save** (#428). Agent create/update (`api/v1/agents._check_skills`,
beside `_check_ambience`) refuse with a 422 `invalid_agent_config` from
`services/skills.attachment_refusal`, checked against the version each entry
resolves to now (live published): a name with no published version (draft-only
included: a call resolves published only — "has no published version", vs "is
not a skill" for a name never created), a name listed twice, and a skill tool
whose name is a built-in's, the agent's own tool's or an earlier listed skill's
(`tool_collision`, pure; the message names both sides, `skills[1]
'explain_bill' tool 'get_invoices' collides with the agent's own tool
'get_invoices'`, details `{field, skill, tool, collides_with}`).
`AgentConfigSchema` refuses `load_skill` in `tools`. The save takes
`lock_name` for each listed name, as a delete does. Not re-checked on agent
publish/rollback or skill publish: a later skill version's colliding tool is
still dropped at resolution, and an archived agent rolled back over a deleted
skill skips it. **Delete** is one version (`DELETE /v1/skills/{id}`, audited
`deleted` via `change.gone()`), a 409 `{skill, agents: [{agent_id, project_id,
name, version, state}]}` while any **draft or published** agent version
reading the project's skills (a linked project's too, #434) lists the
name — whatever the version, since publish/rollback can make any version live;
archived agent versions (a deleted agent is archived) do not count, as for
takeaways. `skill_repo.agents_listing` is that set (JSONB containment on
`config_blob->'skills'`), also behind `GET /v1/skills/{name}/agents`: `[{agent_id,
project_id, agent_name, agent_version, agent_state, skill, resolved_skill_id,
resolved_version, pinned}]` (a pinned entry resolves to its pin, null if the
pin no longer runs; `SkillAgentResponse.from_rows` + `skill_repo.get_by_ids`),
404 for a name with no version. An S2S agent with skills carries `skills_ignored_on_s2s` in the agent
read's `warnings` (`config_warnings.skills_on_s2s_warning`), and the build skips
them logging the same message at warning level (`skills_skipped`).

**On a call** (#424, cascade voice; text: below, #430): an agent's `skills: [{"skill":
"<name>"}]` resolve once at build (`pipeline_builder._with_skills` →
`skill_loader.resolve_call_skills` → `services/skills.resolve_skills`), each to
its live published version in the call's project (or its pin, below), instructions and tool
descriptions rendered with the call row's `template_variables`. A missing or
unpublished name is a warning and a skipped skill; so is everything on S2S and
on a call with no database (the demo). The result rides on
`CallContext.skills` (`CallSkills`: `base` config, `available`
`ResolvedSkill`s with id/name/version, `switch` inputs, `loaded` in load
order) — what #425 records. The call runs `skilled_config(base, available,
loaded)`: the prompt gains `## Skills you can load` (name: description) and
each loaded skill's `## Skill: <name> (v<N>)`; tools are `load_skill`, the
agent's own, then loaded skills' in load order, and MCP/`query_knowledge`
follow as `extra_tools` — every consumer keeps the first of a name, so that
order is the precedence in what is advertised and what runs. A skill tool
named like an agent tool or built-in is dropped at resolution. No skills = the
config unchanged, no I/O. `load_skill` (`BUILTIN_TOOL_NAMES`, never listed in
`tools`) runs `skill_loader.run_load_skill`: `prepare_load` builds the config
and `build_switch_frames(config, CallSkills.switch)` — the call's own
preamble, MCP + KB tools and BYOM choice, so a load takes nothing away — then
`apply_load` = `apply_switch(clear_context=False)` + `loaded`, with nothing to
wait on (`test_handoff_switch_is_atomic.py`). Its result runs no LLM; its
`on_context_updated` queues an `LLMRunFrame` behind the switch's frames, so the
next inference sees the skill. An unknown name answers so and applies nothing.

**A skill's knowledge bases** (#429): read at resolution, never at a load
(`services/skill_knowledge.resolve_skill_knowledge`, from `resolve_skills`;
each KB re-checked against the call's project, a miss a warning and a skipped
attachment) onto `ResolvedSkill.knowledge` (`SkillKnowledge(text, search)`).
`prompt` text is appended to the skill's `## Skill:` section
(`loaded_section`). `tool` attachments are searched by `query_knowledge`:
`CallSkills.searched()` = the agent's own tool-mode attachments
(`own_knowledge`, `()` after a handoff) + the loaded skills', read when the
model calls it, so an unload stops searching them. `prepare_load` builds the
handler (`knowledge_processor.searching_knowledge_tool`, recorded like the
build's, key `CallSkills.embedding_key` — why `_assemble` now loads
credentials before `_with_skills`) and `knowledge_switch` adds the tool and
the awareness + tool hints to the preamble only when the call offers no
`query_knowledge` yet (hints already there kept once); `apply_load` registers
it on the failover group (sync, replaces the build's own-KB handler). Not
offered when a config tool or an MCP tool has the name. `auto` is accepted at
save, warned on every skill read (`SkillResponse.warnings`,
`skill_knowledge.auto_mode_warning`, code `knowledge_mode_unsupported`,
`knowledge_base_ids`) and skipped with a warning at resolution. Tests:
`tests/integration/test_harness_call_skill_knowledge.py`,
`tests/unit/test_skill_knowledge.py`.

**The limit, the no-op, a handoff** (#427): `max_loaded_skills` (default 3,
API 1-10 else 422; an inline agent's bad value is clamped / defaulted, never a
failed call) caps `loaded`: `prepare_load` builds the config with the skills
loaded longest ago dropped (`PreparedLoad.unloaded`), so the unload and the
load are one switch, one `apply_load`. A skill already loaded answers "already
loaded" (`details.already_loaded`) before `prepare_load`: no frames, no event,
an ordinary result. Every `CallContext` starts with an empty `CallSkills`
(`skill_loader.no_skills`), so a handoff always has a holder: `_prepare_handoff`
resolves the target's skills (`prepare_handoff_skills` → `resolve_call_skills`,
same rules as at a call's start, `SwitchInputs()` like the handoff itself) and
builds the target's skilled config before the commit; `_apply_handoff_context`
swaps them in after `apply_switch` with `CallSkills.adopt` (plain assignments).
The target's list and `load_skill` are advertised iff it resolved skills, none
loaded; a stale `load_skill` after a handoff finds the target's skills, so it
answers "no skill named" and applies nothing of the first agent's.

**What a call records** (#425): the resolution is saved at build
(`skill_loader.record_resolution`, from `_with_skills`) as
`metadata_json["resolved_skills"]` = `[{id, skill, version, pinned}]`, and again for a
handoff's target, spawned after the switch (#427): appended by
`call_repo.append_call_metadata_list` (row locked, an `id` already there
skipped); hidden from `metadata` on the
read and `call.ended` (`call_view.RESERVED_METADATA`) and a 422 in an outbound
dial's `metadata`. Each load is a `skill.loaded` call event `{skill, version,
reason}` (reason `load_skill`), each unload for the cap a `skill.unloaded`
(reason `limit`, logged before its load), stored + dispatched through
`emit_call_event` from one task spawned right after `apply_load`
(`record_skill_events`), never inside it. `skills` on
the call read and `call.ended` is `call_view.call_skills`: every resolved
skill version `{skill, version, pinned, loaded}` (the first agent's, then a handoff
target's), `[]` with none; `loaded` means loaded at any point in the call,
matched by name and version (an unload is visible only as its event), and is
null once the call's events expired (#316). Only when `CallContext.records` — an eval
records neither. `skill`, `skills` are redaction structural fields; `reason`
is an identifier on the two `skill.*` events.

**Pins and the live version** (#426, ADR-0030 — which relaxes "a published
agent version is immutable"). `SkillRef.version_id` (domain and
`SkillRefSchema`; stored only when set, so an unpinned entry stays
`{"skill"}`) pins a skill **version id** — an id, not a number, since a
rollback makes an old number live again. Without one an entry follows the
live published version: a skill publish or rollback reaches every follower's
next call with no agent publish (resolution is per call; a running call never
changes). A pin resolves to exactly that row, **published or archived** (the
next publish archives it); never a draft. One rule, `services/skills
.pin_refusal(name, row)`, decides both sides: at save (`attachment_refusal`,
422 `skills[i] '<name>' version_id '<id>' is not a version of a skill in this
project` — nonexistent or another project's — / `is a version of '<other>',
not of '<name>'` / `is a draft (vN); pin a published or archived version`,
details `{field: "skills[i].version_id", skill, version_id}`; collisions are
checked against the pinned version's tools) and at resolution (a warning and
a skipped skill, for an inline agent or a stale pin). `ResolvedSkill.pinned`
rides into the record and `call_skills`; an entry stored before #426 has no
`pinned` and reads false. Delete still 409s any version of a listed name,
pinned or not.

**In a text conversation** (#430, Chat API, SMS, WhatsApp text — all through
`sms_chat._process_chat_message`): `services/text_skills.session_skills`
resolves the agent's skills on the session's first message with skills
(`resolve_skills`, pins honoured; the session's `{{variables}}`) and stores
`metadata_json["resolved_skills"]` (`skills.resolution_entries`, a call row's
shape); every later message re-reads **those versions by id** (as pins, the
stored `pinned` kept), for the names the agent still lists, rendered with the
variables as they stand — a mid-session publish reaches the next session. The
turn runs `SessionSkills.config()` (= `skilled_config`): the prompt section,
`load_skill` first in `chat_tools` (the one built-in text offers), then agent
tools, loaded skills' tools, MCP, `query_knowledge` (own tool-mode links +
loaded skills' search, `skill_knowledge.searched_attachments`, read at each
call; a loaded skill's search adds the tool hint). `SessionSkills.load` is
pure: the cap (`skills.after_load`), already-loaded and unknown answers
(`skills.*_result`) are voice's own functions. A load reaches the turn's next
round through `complete_text(refresh=)` (`llm_text.TurnUpdate`: every dialect
replaces the first system message and the tools after each tool round) and
the session through `text_skills.persist_loads`, before the reply is stored,
same commit: the turn's loads replayed onto `metadata_json["loaded_skills"]`
(names, load order) under `sms_session_repo.lock_session_metadata` (`FOR
UPDATE`) and written by `merge_session_metadata` (`||`, one key) — two
concurrent messages keep both loads; the resolution write takes the same lock
(in a savepoint, so a failure is a warning and a turn without skills). A
failed reply stores no load. Recorded: the `load_skill` `tool_invocations` row
and `loaded_skills`; no `skill.*` events (a session has no event log), no
session-read field. A new session starts empty.

**Inline agents and evals** (#431): a call-init inline agent's `skills`
resolve against the call's project exactly like a stored agent's (a name the
project lacks is a `skill_skipped` warning, the call starts without it). An
eval run resolves its target's skills **once**, in `_plan_run`
(`evals/skills.resolve_run_skills`, the run's project, no `{{variables}}`,
inline targets included): `resolved_config["resolved_skills"]` =
`[{id, skill, version, pinned}]` (only when the agent lists skills; `[]` when
none resolved), and every iteration runs those versions pinned
(`SkillRef.version_id`), what did not resolve dropped. Run warnings:
`skills_skipped` (names that did not resolve), `skills_ignored_on_s2s`.
`load_skill` is **never mocked** (`tool_mocks.NEVER_MOCKED`, checked first in
`intercept`): it changes the agent under test and reaches nothing outside, so
it runs under `mock_only`, is recorded in `tool_calls` with outcome
`applied`, and a scenario's mock for it is ignored with a `mock_ignored`
warning. Skill tools are mocked and fail closed like any tool, and
`warn_unmatched_mocks` counts resolved skills' tools as callable.

**A skill library** (#432, ADR-0031): `projects.skill_library_id`
(migration `b7d1f3a9c5e2`, FK `ON DELETE SET NULL`, so a purged library
unlinks its projects) names one other project whose skills this one resolves
**instead of** its own — never as a fallback. Set and cleared **only** with
the platform credential: `PUT /v1/projects/{id}/skill-library`
`{"library_project_id": <uuid> | null}` (field required; an API key, admin
included, is a 401), audited `project`/`skill_library_set` by `actor:
platform`, shown on the project read as `skill_library: {library_project_id}`
(`ProjectSkillLibrary`, `audit_log.project_state`). 422
(`services/skill_library.link_refusal`, `details {field:
"library_project_id", library_project_id}`): the project itself, a missing or
soft-deleted project, a library linked itself, linking a project others read
from — one level deep; link changes serialize on an advisory lock
(`project_repo.lock_skill_library_links`). **One rule**,
`skill_library.skill_source(session, project_id)` → `SkillSource(project_id,
library)`: the library when linked, else itself; `project_id` None for a
soft-deleted library. `resolve_skills` reads it once per resolution (no-op
with no refs), so every resolution — stored agent, call-init inline agent,
handoff target, text session, eval run — goes through it, and a pin
(`get_by_id(project_id=source)`) resolves only to a version there; a gone
library or a name it lacks is a `skill_skipped` warning. `_check_skills`
takes the source too: `attachment_refusal(session, source, ...)` with
messages saying "in this project's skill library" (`SkillSource.where`, also
`pin_refusal(where=)`), a gone library a 422 (`cannot be resolved: this
project's skill library is gone`), and `lock_name` taken in the **source**
project, which a library's skill delete also takes. Text sessions and
eval runs go through `resolve_skills` unchanged (#433: a session's
re-read by id is a pin, so a version outside the source is skipped; the
run's `skills_skipped` names the library), and a skill's KBs are checked
against `source.project_id`, the project holding the skill
(`resolve_skill_knowledge`), so a library skill's KBs are the library's.
**Who uses a library's skill** (#434): `skill_library.readers(project)` —
the projects whose agents resolve in it (itself unless linked, plus every
live project linked to it) — is what `DELETE /v1/skills/{id}`'s 409 and
`GET /v1/skills/{name}/agents` span (`skill_repo.agents_listing(session,
project_ids, name)`, by name, version, project). Listing rows gain
`project_id`; each 409 `details.agents` entry is `{agent_id, project_id,
name, version, state}`, and the message names another project's agent as
`name vN (state, project <id>)`. A linked project's own skills are listed by
no agent. Tests:
`tests/integration/test_skill_library.py`,
`tests/integration/test_harness_call_skill_library.py` (KBs too),
`test_chat_skills.py` and `test_eval_skills.py` (`in_library`).

Key files: `api/v1/skills.py`, `api/v1/schemas/skills.py`,
`storage/repositories/skill_repo.py`, `services/skills.py`,
`services/skill_library.py`,
`services/skill_knowledge.py`, `services/text_skills.py`,
`orchestrator/skill_loader.py`, `evals/skills.py`. Tests: `tests/integration/test_skills_api.py`,
`tests/integration/test_harness_call_skills.py`,
`tests/integration/test_chat_skills.py`, `tests/integration/test_eval_skills.py`,
`tests/unit/test_skills_on_a_call.py`, `tests/unit/test_eval_skills.py`,
`tests/unit/test_skill_attachment_rules.py`, `tests/unit/test_text_skills.py`,
`tests/unit/test_text_turn_refresh.py`.
