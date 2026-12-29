# Pipecat modules

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Pipecat Integration

All Pipecat imports isolated in `orchestrator/`. No other module imports Pipecat.

- `serializer.py` — Twilio mulaw ↔ PCM16 frames, `clear` on barge-in (#463; the carrier contract holds every carrier to a flush)
- `asterisk_serializer.py` — Asterisk chan_websocket raw ulaw ↔ PCM16, `FLUSH_MEDIA` on barge-in
- `pipeline_factory.py` — Builds pipeline from AgentConfig (providers, VAD, Smart Turn, voicemail)
- `transport_factory.py` — Creates a carrier media-stream, WebRTC, or WhatsApp transport. `CARRIER_MEDIA` is the one place a call's carrier picks a serializer and rate (see "Carriers")
- `call_runner.py` — `run_call`: runs every voice call an edge opened (see "Opening and running a call")
- `call_session.py` — Per-call lifecycle, first message, cleanup
- `tool_bridge.py` — Registers tools + writes ToolInvocation records
- `observability.py` — Logs transcripts/events to DB + dispatches webhooks
- `turn_metrics.py` — one `metrics.turn` call event per turn (STT/LLM/TTS TTFB + user-to-bot latency, and `turn_end_ms` — the caller's silence to the turn's release, which Smart Turn or Flux decides; absent when unmeasured, #204), from pipecat's latency observer; stored, never dispatched, none in an eval (#176). The observer starts a turn on VAD's report that the caller stopped: an S2S agent on `server_vad` (the service decides its turns) gets that from `caller_speech_timer.py`, Silero past the user aggregator whose VAD frames go downstream only, so they time the turn and can start or interrupt nothing — before it, no S2S call recorded a turn (#405). That Silero hears what the service's own VAD may ignore (a cough, a backchannel under gpt-live-1's full duplex), and the agent's next speech then closes a turn that never was — an idle check-in, a delegate's late answer — so an S2S call's p95 can carry outliers cascade's rarely does. Read them with `GET /v1/calls/{id}/events?event_type=metrics.turn`
- `delegation_events.py` — one `delegation.completed` call event per gpt-live-1 delegation (#247), `{mode, duration_ms, outcome}`, outcome `answered`\|`timed_out`\|`failed`\|`declined`. Stored, never dispatched, none in an eval — like `metrics.turn`. A request gpt-live-1 acknowledged with no event beside it is the one it never delegated. `timed_out` is client mode only (responses mode has no delegation timeout; #243 bounds each function call and the delegate answers past it); a client delegate that said nothing for the caller (no output, or only notes — output not marked `>>`) is `failed` — unless it had just ended the call, which is what it was asked, and reads `answered` (#262). `declined` (no delegate configured, e.g. no tools) is recorded with `mode: client`, the target gpt-live-1 asked for. pipecat 1.13 runs client delegations one at a time; `duration_ms` runs from creation, so a wait behind an earlier one counts. Reads pipecat's private `_finish_delegation` (and `_start_delegation`, `_on_backend_event`), pinned by `test_delegation_completed.py` (ADR-0028). The same subclass holds what the delegate says after ending the call and relays it as one goodbye the hangup gate is armed for — at the delegation's end, or `_GOODBYE_HOLD_SECS` after the first message (#262, see the S2S row) — and voices the idle check-in and reports a delegation running or waiting to the idle guard (#257)
- `telemetry.py` — OpenTelemetry tracing setup + Pipecat observers (latency/turn/LLM/transcription/startup). See ADR-0010
- `webrtc_offer.py` (retired by #570: pipecat 1.18 reads a bundled offer's first m-line, as the browser keeps; `test_webrtc_offer.py` pins it, and the rewrite is in git history before #570 if pipecat goes back)
- `live_control.py` — the call's half of the control channel (#215): the request kinds a live call answers (`message`, `handoff`) and what each does to its pipeline; `CallSession.start()` holds the channel for the call's lifetime
