# Procedures

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Procedures

A graph of steps an agent follows on a cascade voice call (PRD #417,
ADR-0032): **the system holds the route, the model sees a window.**
`config.procedures` = `[{name, description, start: call|on_request,
window_depth, steps: [{id, kind: ask|instruct|check|escalate|end, text,
start, tool, moves: [{to, when}], escalate: {transfer_call | handoff_to_agent}}]}]`
(kind, start and transfer mode are `domain/enums` `StepKind`,
`ProcedureStart`, `TransferMode`)
— part of the agent config, so it versions, publishes, rolls back and
A/B-routes with the agent, and a call-init inline agent carries its own.

- **Layers.** `domain/procedures.py` the shapes (permissive: an inline agent
  arrives past the API schema, and a broken graph is the build's to refuse
  with a reason, #444) and `MOVE_TO_STEP`; `domain/procedure_graph.py` the
  graph rule; `api/v1/schemas/procedures.py` the
  strict schema (`AgentConfigSchema.procedures`); `domain/procedure_window.py`
  the pure window builder (`build_window(procedure, path, depth=)`, marker
  `[Procedure]`); `domain/procedure_state.py` the immutable per-call state
  (`ProcedureState`, `ProcedureRun(name, path)`) and the pure `move(state,
  procedure, to) -> MoveOutcome`; `orchestrator/procedures.py` the pipecat
  side. No pipecat in the first five.
- **At build** (`pipeline_builder._assemble`, before `_with_skills` so a
  skill load keeps the tool): `with_procedures` adds `move_to_step` first in
  `tools` and puts a `CallProcedures` holder on the context
  (`CallContext.procedures`, every context starts with an empty one) with each
  `start: "call"` procedure running at its start step, each start recorded
  (below). Skipped on S2S (warned, below).
- **The window.** `ProcedureWindowProcessor`, in every cascade pipeline right
  before the LLM (after the KB auto processor), puts one `developer` message
  right before the caller's turn via `turn_message.replace_turn_message`,
  replacing the previous turn's: the current step and its text, the allowed
  moves with their `when`, `← back to <previous>` (always allowed), a preview
  up to `window_depth` ahead (headed as what comes next, not what to do
  now: calls e624caad, 7d351817 and bd7e197d did a previewed step's work
  without the move), and — when a move from here reaches an
  `escalate` step — `If the procedure cannot resolve the caller's problem,
  escalate: move to <id>.` The rest of the graph never enters the prompt.
  The inference after a tool result gets no window (the context does not end
  on the caller's turn), which is why an accepted move's result carries the
  new step's text. Guard: `tests/unit/test_procedure_window_wiring.py`.
- **`move_to_step`** (`{procedure, to}`; a built-in, never listed in `tools`
  — a 422 there) runs `procedure_escalation.run_move` from `tool_bridge`:
  `run_move_to_step` checks and applies the move with no `await` in between,
  the holder's state replaced in one assignment (`CallProcedures.replace`,
  the only swap). A move from the current step or back to the previous one
  is accepted (back pops the path), its result giving the new step's text,
  its tool and `Then move on: <its moves>` — a step tool's result comes with
  no window, so this is how the model knows to move once the tool is done;
  and the step's own tool, when it answers, says it again: its result as the
  model reads it gains `[Procedure] '<name>' is at step '<id>', whose tool
  this was. If one of its moves now applies, report it with move_to_step
  before you reply: <moves>. If none does, stay on '<id>'.` ("if one
  applies": a failed tool may leave none), and the tool of a step one move
  ahead names that move and the one after, "if you called it for that step"
  (the same tool may answer a side question; call 7d351817 booked from
  `invite` and was recorded ending there) — never when that step is an
  `escalate` one, whose move would run its transfer or handoff again
  (`ProcedureState.step_tool_followup`; `tool_bridge._with_followup` puts it
  on the result callback itself, so every path carries it: webhook, MCP,
  built-ins including those that deliver their own result (`end_call`,
  `load_skill`), a `query_knowledge` search (`recorded_tool`) and an eval's
  mock; read when the result arrives, since a move beside the tool in one
  response may land after it starts; the recorded result stays the tool's),
  since a skill load or other calls
  can sit between the move and the tool (call c02c84fd never moved to
  `confirmed`). A
  move to the current step is the model staying put: `success: true`,
  `details.stayed`, the allowed moves named, no event either way. Anything
  else is refused, the result naming the allowed moves (`details.allowed`)
  and the window staying put. The result is the `{success, message,
  details}` JSON the other built-ins answer.
- **Reaching an `end` or `escalate` step finishes the procedure**: it leaves
  `ProcedureState.runs` for `finished` (`_placed`), its window stops, the
  move's result says `The procedure is finished here.`, and every later move
  on it — a move back included — is refused (`'<name>' is finished: it ended
  at step '<id>'`, `details.allowed: []`), so `completed` / `escalated_at`
  cannot be undone. A finished `on_request` procedure is not started again.
  A procedure started at an ending step is finished at once.
- **A move costs no extra inference** (#445, regrouped on pipecat 1.18 by
  #570). `MoveAfterSpeech`, right after the LLM (the failover group) in every
  cascade pipeline, sets `run_llm=False` on each result of a response that
  spoke (a non-blank `LLMTextFrame` the TTS reads) and held **only moves**.
  So speech plus a move is one inference (none of its own), a refusal beside
  speech is read on the next turn's inference. Everything else is pipecat's:
  since 1.18 the LLM service gives one response's calls a `group_id`
  (`group_parallel_tools`, on by default, never turned off here) and the
  assistant aggregator runs the LLM once, when the last call of the group
  settles, counting a sibling announced but not yet in progress. So a move
  alone gets one inference that answers the caller, and a move beside a
  step's lookup is answered once, with both results in, even when the move
  settles before the lookup's in-progress frame arrives — the case that ran
  the LLM twice, which `MoveAfterSpeech` used to track by hand. Pinned by
  `test_pipecat_parallel_tool_grouping.py` (pipecat's aggregator alone) and
  `test_move_after_speech.py` (the processor in front of it, counting
  inferences). Decided after the LLM, not in the handler, which runs before
  the text has passed; a SystemFrame can jump data frames, so only the call
  list (`FunctionCallsStartedFrame`) is read from one. A tool's own `run_llm`
  (`load_skill`) is kept; a response with no move is pipecat's. The result's
  properties are set on the frame itself (a rebuilt frame would be a new id to
  observers). A call cancelled by a barge-in (`FunctionCallCancelFrame`) is
  forgotten, and an `InterruptionFrame` forgets every unsettled call.

- **The graph rule** (#444): `domain/procedure_graph.procedures_refusal`,
  pure, first problem wins, `procedures[i] '<name>': step '<id>' ...`. Unique
  procedure names and step ids, one start step, every move to an existing
  step, every step reachable from the start, an `end` or `escalate` step,
  `MAX_STEPS` (50), `MAX_WINDOW_DEPTH` (5), each `escalate` step naming
  exactly one action and no other step one (#448, `_escalations`); for an
  inline agent also the kind and start-mode words the schema's Literals cover,
  and an escalation's E.164 target, transfer mode and agent-id UUID. Applied by agent acceptance: the
  `AgentConfigSchema.validate_procedures` validator
  (`schemas/procedures.procedures_refusal_at_api`, which also refuses
  `move_to_step` in `tools`; 422
  `validation_error`, also an eval `inline` target), and for a call-init
  inline agent the same rule at call-init, where the call is refused (#476,
  #477). The build checks nothing: it takes only an accepted agent (#481).
  The domain `AgentConfig` never raises on procedures (it is parsed
  before the build): an entry that cannot be read is kept as
  `Procedure(unreadable=<why>)` (`read_procedure`), which the rule names. A
  new check is one function in `_CHECKS`. On S2S the build skips them (no
  rule) logging `procedures_skipped: <message>` from
  `config_warnings.procedures_on_s2s_warning`, the agent read's
  `procedures_ignored_on_s2s`.
- **What a call records** (#443). Each procedure started is a
  `procedure.step` from null to its start step — a `start: "call"` one at
  build (`with_procedures`) and a handoff target's (`leave_procedures`),
  through the holder, `_record_starts`. Each accepted move is a `procedure.step`
  call event `{procedure, from, to, kind}` (`kind` the step reached), each
  refused one a `procedure.refused` `{procedure, from, to}` (`from` null when
  the procedure was not running): stored only, through `turn_metrics
  .store_call_event`, none when `CallContext.records` is false (an eval).
  `run_move_to_step` queues the write on the holder (`CallProcedures.record`:
  each waits for the previous), so two moves in one response are logged in
  the order made. `procedures` on the call read and `call.ended` is
  `call_view.call_procedures`, folded from `PROCEDURE_EVENTS` read in one
  ordered query (`call_repo.list_typed_payloads_by_call`; a new event type
  joins the tuple and gets a branch in `_walked`): per procedure, in the order
  each first appears, `{name, path, completed, ended_at, escalated_at,
  refused_moves}` — `path` every step reached (the first event's `from`, then
  each `to`, a move back included), `ended_at` the last, `completed` when it
  is an `end` step, `escalated_at` it when an `escalate` one. A procedure that
  started and never moved is listed (`path: [<start>]`, not completed); an
  `on_request` one never started is not. `[]` with none; null once the
  transcript or the events expired. The events (and #448's `procedure.left`)
  are transcript-class
  (`retention.TRANSCRIPT_EVENTS`); `procedure`, `procedures` are redaction
  structural fields and `from`/`to` (`from`/`reason` on `procedure.left`)
  identifiers on the events. An
  `on_request` start (#446) is a `procedure.step` with `from` null.
- **Start modes, several procedures** (#446). `start: "on_request"`: not
  running until the model moves it to its start step — `move` starts it
  (`from_step` None, a new `ProcedureRun` appended; result `Started '<name>'.`
  + the start step's text). Until then the prompt carries only
  `## Procedures you can start` (`procedure_window.startable_section`: name,
  description, start step id, never step text), appended to `system_prompt`
  by `with_procedures` — static for the call, so it still lists one already
  started. Any other move in a procedure not running is refused (`'<name>' is
  not running`, plus `Start it at its start step '<id>'` and
  `details.allowed: [<start id>]` for an `on_request` one); a `call` one not
  running is never started by a move. Several may run at once, each its own
  window in the one `[Procedure]` message; one not running shows no step.
- **Step tools and variables** (#447). A step's `tool` is shown in the window
  and its preview (`(check, tool: line_status)`); it is an ordinary agent tool,
  dispatched and recorded like any other. At save it must be one of the
  agent's `tools`, a built-in or `query_knowledge`
  (the graph rule's `callable_tools=`, passed by `AgentConfigSchema` only,
  never at build; 422
  `procedures[i] '<name>': step '<id>' names tool '<x>', ...`); an agent with
  `mcp_servers` is not checked (its tools are discovered at call start).
  `template_renderer.render_agent_config` renders each step's `text` with the
  call's `{{variables}}`, so the window, preview and move result show it.
- **Escalation** (#448, `orchestrator/procedure_escalation.py`). An accepted
  move onto an `escalate` step runs its action from the `move_to_step`
  branch (`run_escalation`, after `run_move_to_step`; the step's action is
  `StepEscalation.action()`, `(tool, arguments)`, also what the graph rule and
  `_check_escalations` read): `escalate.transfer_call` (the `transfer_call`
  tool's fields, `briefing` a text or `{"from_summary": true}` as the tool
  takes it) through
  `_execute_builtin("transfer_call")`, shielded as the tool is, so it works —
  and is refused, `UnsupportedCarrierAction` — wherever the tool does;
  `escalate.handoff_to_agent` (`{agent_id, reason?, context?}`) through
  `run_handoff`, the tool's and the live API's. The move's result carries the
  action's: `success` the action's, `details.escalation` `{action, ...its
  result}`. In an eval the action goes through `tool_mocks.intercept` under
  its tool's name (mocked, or refused under `mock_only`). The summary reads
  `completed: false, escalated_at: <step>` from the `procedure.step` alone.
  At save, `api/v1/agents._check_escalations` 422s (`invalid_agent_config`,
  `details.field` `procedures[i].steps[j].escalate.handoff_to_agent.agent_id`)
  a handoff to an agent not in the project; an inline agent's is refused at
  the call (`_prepare_handoff` is project-scoped).
- **A handoff ends the procedures** (#448): every handoff — an escalate
  step, the `handoff_to_agent` tool, `POST /v1/calls/{id}/handoff` — goes
  through `run_handoff`. `_prepare_handoff` gives the target's config
  `running_procedures` (the build's transform: `move_to_step`, the startable
  section, its `call` procedures at their start) before its skills, into
  `PreparedHandoff.procedures`; `_apply_handoff_context` calls
  `leave_procedures`, which replaces the **existing** holder's state (the
  window processor holds that holder) with the target's in one assignment,
  queues a `procedure.left` `{procedure, from, reason: "handoff"}` on the
  holder for each procedure still running (a finished one is not), then the
  target's starts. Nothing awaited
  (`test_handoff_switch_is_atomic.py`). In the summary a left procedure ends
  where it was left, not completed.
- **In an eval** (#449): `move_to_step` is never mocked
  (`tool_mocks.NEVER_MOCKED`, beside `load_skill`): it runs under
  `mock_only`, the procedure accepting or refusing it, recorded in
  `tool_calls` with outcome `applied` (a refused move too, its result saying
  so); a scenario's mock for it is ignored with a `mock_ignored` warning
  (`run_warnings.warn_never_mocked`, which names what each ignored tool
  changes). A move is a tool call, so a `function_call` expectation (`calls:`
  with `{procedure, to}`) asserts the path, and an agent that skips a step
  scores `failed`, never `errored`. No `procedure.*` events (`records` is
  false). Tests: `tests/integration/test_eval_procedures.py`,
  `tests/unit/test_eval_procedures.py`.

Tests: `tests/unit/test_procedure_window.py`, `test_procedure_state.py`,
`test_procedure_graph.py`, `test_procedures_on_s2s.py`, `test_move_after_speech.py`,
`test_procedure_events.py`, `test_call_view.py`,
`tests/integration/test_procedures_api.py`,
`tests/integration/test_harness_call_procedures.py`,
`test_harness_call_procedure_rules.py`,
`tests/integration/test_harness_call_procedure_steps.py`,
`tests/integration/test_harness_call_procedure_record.py`,
`tests/integration/test_harness_call_procedure_moves.py`,
`tests/integration/test_harness_call_procedure_escalation.py`,
`tests/unit/test_procedure_escalation.py`.
