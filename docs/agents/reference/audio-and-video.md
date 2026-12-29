# Avatars, ambience and noise suppression

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Video Avatar (HeyGen / Tavus)

Optional lip-synced video avatar on WebRTC calls. A Pipecat avatar `AIService`
consumes the agent's spoken audio (`TTSAudioRawFrame`) and emits avatar video frames into the pipeline; the provider
runs its own WebRTC leg to its servers (HeyGen→LiveKit, Tavus→Daily), and
TurnCall's SmallWebRTC transport carries the video to the browser.

### Constraints
- **WebRTC only, cascade and S2S** (#401). The avatar sits right before `SpeechBeforeAmbience` and `transport.output()`: after `tts` in cascade, after the realtime service (and its output resampler) on S2S, since every realtime service speaks `TTSAudioRawFrame` itself — OpenAI Realtime, Gemini Live, Nova Sonic, Grok Voice. gpt-live-1 (`openai_live`) is the exception: it streams `SpeechOutputAudioRawFrame`, silence included, which the avatar would not read and would pass on beside its own leg's audio. So on S2S the avatar sits behind `orchestrator/avatar_speech.SpeechForTheAvatar`, which cuts its replies out of that stream as TTS audio (pauses inside a reply kept up to pipecat's `BOT_VAD_STOP_SECS`, then a `TTSStoppedFrame`, the rest dropped) and passes TTS audio untouched. Both avatars cut a reply at the call's barge-in, an `InterruptionFrame` — HeyGen too: pipecat's cut whenever the caller started speaking, so `WatchedHeyGenVideoService` moves the cut. gpt-live-1 broadcasts no interruption (it hears the caller and decides itself whether to stop), so there the avatar follows its audio: a reply it stops for the caller ends at its silence, and the avatar plays out what it already took (HeyGen sends up to a second at a time). pipecat has no truncation signal to cut on; only `turn_detection: pipecat_vad` barges in. On a phone (Twilio/WhatsApp) it is skipped, recorded as `transport`.
- **It never ends the call** (#402). A call whose Avatar did not show carries on as voice and records why: `avatar.unavailable` `{provider, reason}`, stored only (`GET /v1/calls/{id}/events?event_type=avatar.unavailable`), at most one per reason, none in an eval. `reason` is `AvatarUnavailableReason`: `transport` (not a browser call), `missing_id` (no `avatar_id` / `replica_id`), `unknown_provider` (a call-init inline Agent naming a provider with no Avatar: the API refuses one, the inline config skips it; no key is asked for it either) — all decided at build by `orchestrator/avatar.avatar_gate` — and `session_refused` / `session_ended`, from the running service (`orchestrator/avatar_watch.py`). pipecat only logs a refused or dropped session and keeps swallowing the TTS audio, which made the call silent; the watched subclasses pass the spoken frames through instead from then on, and drop what the Avatar's leg still sends. Refused: setup raised or left no session, an Avatar that could not be built, or no video within `JOIN_TIMEOUT_SECS` (20). Ended: the Avatar left its room, or its video stalled for `STALL_TIMEOUT_SECS` (5) — an Avatar streams video while idle too. A reply it had already taken is lost; nothing switches back. A missing key is still the build's `missing_keys` failure (ADR-0020).
- **HeyGen** needs a **LiveAvatar key** (not a HeyGen key) — `HEYGEN_LIVE_AVATAR_API_KEY` from app.liveavatar.com. Pipecat targets `api.liveavatar.com`; HeyGen's old `/v1/streaming.*` API is sunset. Latency floor ~600ms+.
- **Tavus** needs `TAVUS_API_KEY` (platform.tavus.io) + a `replica_id`; `persona_id` defaults to `pipecat-stream` (lip-syncs Pipecat TTS). Sub-600ms, 1080p — higher quality/lower latency. Pulls `daily-python` (via the `tavus` extra) for its internal leg only — user transport stays SmallWebRTC.

### Config (per-agent)
```json
"transport": "webrtc", "pipeline_mode": "cascade",   // or "s2s"
// HeyGen:
"avatar": {"enabled": true, "provider": "heygen", "avatar_id": "<id>", "is_sandbox": true}
// Tavus:
"avatar": {"enabled": true, "provider": "tavus", "replica_id": "<id>"}
```

### Key Files
- `domain/models.py` — `AvatarConfig`; `api/v1/schemas/agents.py` — `AvatarConfigSchema` (required, or the field is dropped on API ingest)
- `orchestrator/avatar_stage.py` — `create_avatar_service()` builds HeyGen/Tavus; `avatar_stage` places it before `transport.output()` (after `tts`), `s2s_avatar_stage` after the realtime service behind `SpeechForTheAvatar` (`orchestrator/avatar_speech.py`)
- `orchestrator/avatar.py` — `avatar_gate` (build or record why not), `AvatarUnavailability` (the event); `orchestrator/avatar_watch.py` — the watched services' fall back to voice
- `orchestrator/transport_factory.py` — `video_out` enables live video on SmallWebRTC
- `api/v1/webrtc.py` — the one transport that `carries_video`
- See `adr/0002-heygen-avatar.md`

## Ambience

A room the agent sounds like it is in (ADR-0021): a project's uploaded sound,
mixed quietly under and between everything the agent says, for the whole call.

```
POST   /v1/ambience-sounds            # multipart upload -> one mono MP3 per transport rate
GET    /v1/ambience-sounds            # list
GET    /v1/ambience-sounds/{id}       # + rendition_urls, to hear what a caller will
GET    /v1/ambience-sounds/{id}/renditions/{rate}   # the MP3 itself — rendition_urls are file paths on local storage
DELETE /v1/ambience-sounds/{id}       # 409 naming the agents while any names it; deletes the objects too
```

```json
"ambience": {"sound": "<ambience sound id>", "volume": 0.3}
```

- **Normalized at upload, never validated.** pipecat's `SoundfileMixer` is
  silent on a wrong rate (mixes nothing) and on stereo (double speed), so every
  upload is decoded, forced to mono and rendered per rate in
  `transport_factory.VOICE_OUTPUT_RATES` — the constant every voice transport
  builds from. 10 MB (409, checked on `Content-Length` and the bytes), 60 s
  (409 — the mixer holds the file per call), 415 on anything libsndfile cannot
  decode, naming the formats and the `.m4a` fix.
- **The upload warns when a phone won't carry it** (`inaudible_on_phone`,
  advisory — the sound is stored either way). A sound can play and be silent:
  a phone line carries 300–3400 Hz, and a low rumble lives below it. Measured on
  a real call — a synthetic rumble at −57 dBFS in-band was inaudible where a
  restaurant recording at −29 was clear. The threshold is −50 dBFS in-band.
- **The sound id resolves against the call's project**, for stored and inline
  agents alike (#173). Stored agents are also checked at save (422).
- **Every voice transport, S2S included; never evals.** The mixer lives in the
  transport, so there is no TTS stage to gate on. An eval run carries an
  `ambience_skipped` warning instead. `run_call` builds the mixer at the
  edge's rate and hands it to the edge's transport factory, so every voice
  call gets one (`tests/integration/test_run_call.py`); each factory carrying
  the mixer it is given is `tests/unit/test_ambience_wiring.py`'s.
- **A streamed voice is judged before the mix** (#265). gpt-live-1 and the
  video avatars stream silence too, and pipecat finds the end of a reply by
  that silence *after* mixing the room in — so the bot never stopped speaking
  and the idle guard never armed. `SpeechBeforeAmbience`, right before the
  output, decides speech or silence first and ends a reply with a
  `TTSStoppedFrame`. `test_pipecat_still_needs_it` fails once pipecat is fixed.
- **It can never end a call.** Missing sound, missing rendition, failed fetch:
  a warning, and a silent room.
- In the call recording (the agent's channel carries the room, as the caller
  heard it) and still playing under the voicemail gate — both on purpose, see
  the ADR.

Key files: `services/ambience_ingest.py`, `api/v1/ambience.py`,
`orchestrator/ambience.py`, `storage/repositories/ambience_repo.py`.

## Noise suppression

RNNoise on the caller's audio (#573; the inbound mirror of ambience,
never called "noise cancellation"). Agent config `noise_suppression:
{"enabled": true}`, off by default, RNNoise only (`NoiseSuppressionConfig` in
the domain, `NoiseSuppressionSchema` at the API: a malformed value is a 422 on
a stored agent; an inline agent's reads as off with a warning, never failing
the call). pipecat's `RNNoiseFilter` becomes the transport's `audio_in_filter`,
so STT, VAD and a realtime model hear the cleaned audio, on every voice
transport, cascade and S2S. Needs pipecat's `rnnoise` extra (`pyrnnoise`).

- **`run_call` hands it over**, beside the ambience mixer:
  `make(mixer=, noise_filter=)` (`orchestrator/noise_suppression.build_noise_filter`),
  so no edge remembers it. Each voice factory takes `noise_filter`; the eval
  transport deliberately does not. `tests/unit/test_noise_suppression.py` fails
  on a factory that drops it, as `test_ambience_wiring.py` does for the mixer.
- **Never a reason to fail.** A transport rate outside `FILTER_RATES` is
  skipped at build; an engine that cannot start, or a filter that raises, lets
  the audio through unfiltered (`ReportingRNNoiseFilter`). Each records a
  stored-only `noise_suppression.unavailable {reason}` call event, the shape of
  `avatar.unavailable`: once per reason, never dispatched, none in an eval or
  with no database. `reason` is `NoiseSuppressionUnavailableReason`
  (`unsupported_rate`, `engine_unavailable`, `filter_failed`), an identifier
  in `redaction._IDENTIFIERS_BY_EVENT`.
- **Evals skip it**: the run carries a `noise_suppression_skipped` warning
  (`evals/run_warnings.warn_noise_suppression_skipped`). `turncall-demo`
  accepts agents with it on (no event is stored there).
