# Live tests

The unit suite never opens a socket, which is what makes it fast and hermetic —
and also why a dependency can move underneath the whole platform without a
single test going red. The openai 3 upgrade moved the HTTP stack beneath every
OpenAI service and nothing failed; the mcp 2 rename made every MCP server return
zero tools and nothing failed either; the pipecat 1.11 upgrade moved
google-genai across a major version and the whole smithy stack under Nova
Sonic, and nothing failed either.

These tests exist for exactly those cases. They talk to real providers, cost
real money (fractions of a cent), and are **skipped unless the relevant
credential is set**, so `make test` and CI are unaffected.

```bash
uv run pytest -m live            # everything you have keys for
uv run pytest -m live -rs        # ...and why the rest skipped
```

Each file names the gap it closes, from the open-items list:

| File | Gap |
|---|---|
| `test_live_openai_stack.py` | OpenAI STT/TTS and Realtime S2S under the openai 3 SDK |
| `test_live_anthropic.py` | a real Anthropic completion since the temperature fix |
| `test_live_mcp_third_party.py` | MCP against a real external server, not our fixture |
| `test_live_bedrock.py` | Claude on Bedrock — blocked on account model access |
| `test_live_gemini_live.py` | Gemini Live S2S under google-genai 2.x |
| `test_live_nova_sonic.py` | Nova Sonic S2S under aws-sdk-bedrock-runtime 0.9 / smithy 0.8 |
| `test_live_deepgram_keyterms.py` | Deepgram still splits `keyterm`/`keywords` by model |
| `test_live_stt_defaults.py` | every STT provider's default model is one it still serves |
| `test_live_assemblyai.py` | AssemblyAI's default models are served, it still refuses >100 keyterms, and an agent on it hears an audio-mode caller |
| `test_live_deepgram_flux.py` | a Flux agent completes a call, and its turn latency against Nova-3 + Smart Turn (#204); a Flux agent following Smart Turn completes one, every turn measured (#503) |
| `test_live_llm_defaults.py` | the same for LLM house models, and that the old default still 404s |
| `test_live_webrtc_nonna.py` | a real WebRTC call (aiortc peer) to Nonna Receptionist on the running local stack, cascade (through the builder backend's call-init) and S2S (OpenAI Realtime, inline from the test's own call-init): opening hours, the menu from its KB (the sushi check), a reservation up to the read-back. Needs `TURNCALL_API_KEY` + `NONNA_CALL_INIT_SECRET` |
| `test_live_webrtc_nonna_procedures.py` | the same, to Nonna Procedures (cascade and S2S): a booking up to the read-back, held to her `table_reservation` procedure's path on cascade, and the menu through her `nonna_menu_guide` skill. Needs `NONNA_PROCEDURES_API_KEY` and `NONNA_PROCEDURES_CALL_INIT_SECRET` |

They are not a substitute for a real phone call. Only the WebRTC test carries
audio over a peer connection, and nothing here carries it over a carrier, so transport-level faults still need a human with a handset.
