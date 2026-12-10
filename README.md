# Vibherpunk Audio

A live voice front-end that gives any agent harness ears and a voice. You talk
out loud; a fast conversation lane answers immediately, and anything needing
real work is delegated to the full agent in the background — its result is
spoken aloud when it lands.

It is a standalone program, not part of any harness: it runs as its own
services and talks to the agent through the harness's ordinary API. The
worker contract is one seam — an HTTP endpoint that takes a self-contained
task and returns a result ending in a spoken summary — so the brain behind
the voice can be swapped without touching the pipeline. The reference worker
adapter in this snapshot targets a Hermes gateway; the lane is any
OpenAI-compatible streaming endpoint.

The design borrows from multi-token prediction and speculative decoding: the
fast lane starts the low-risk social part of the reply while the large agent
does the authoritative work in parallel. Unlike draft tokens, spoken words
cannot be discarded after the fact, so the lane never speculates about facts
or results. Architecturally, the voice model is the front door and large
agents are its hands — tools, memory, and actions. Perception workers can
serve as its eyes through the same delegation seam; no camera worker is
connected in this snapshot. Reachy Mini is the physical reference point for
that pattern: an embodied voice surface with a camera, expressive movement,
pluggable speech-to-speech backends, and background tools.

> **Snapshot scope:** this commit brings the snapshot current with the
> source deployment as of 2026-10-27: the desk system (Phases 0–1), the
> mobile transport (`mobile_server.py` + `client/` — WebRTC with a private
> TURN relay, service-worker and wake-lock fixes, and the PWA access-token
> panel), the spoken sleep command with held results, the Sherpa
> open-vocabulary wake spotter ("hey clanker" / "hey viber"; the trained
> model remains as a one-setting rollback), the Vibherpunk rename in the
> served client and the spoken lane prompt (the worker is "the back
> office"), and the Phase 2 routed local lane (below). Internal
> file/service names still carry the original `hermes-voice` working
> name; the product was renamed **Vibherpunk Audio** on 2026-10-27
> because it was never Hermes-specific.
>
> **Phase 2 — routed local lane (in this snapshot, NOT shipped):** a
> local fast model (MLX) behind `HERMES_LANE_BACKEND=relay|local`
> (default `relay`) with three exits — answer / `quick_lookup` (bounded
> local-memory search, sourced facts only) / delegate — routed either
> in-generation or by a hybrid encoder decider (`HERMES_ROUTING`), plus
> a transcript-layer anticipator. It benched chat first-audio at a
> 0.40 s median (relay: 1.32 s, same harness) but missed the
> delegation-ack gate (1.51 s vs ≤1.25 s) and the 100% discipline hard
> rules, so the flag stays on `relay` in the source deployment too.
> Full measurements: `RUNBOOK.md`, routed-lane section.

Built on [Pipecat](https://github.com/pipecat-ai/pipecat): desk mic/speaker transport, mobile WebRTC PWA (`mobile_server.py` + `client/`), and Pixel Watch / Wear OS Opus WebSocket relay (`wearable_bridge/` + `wearable_android/`), with Silero VAD + Smart Turn end-of-turn detection, local speech-to-text (MLX Whisper), streaming local text-to-speech (Qwen3-TTS MLX by default, with Pocket TTS, Kyutai TTS, and cloud providers selectable), wake-word gating (`sherpa-onnx` / `openWakeWord`), and leading/trailing silence trimmers.

## Architecture

```
mic / WebRTC / Watch WS → wake gate → Whisper STT → conversation lane → Qwen3-TTS → audio out
                                                        │  (fast direct model call, small prompt,
                                                        │   one tool: delegating)
                                                        └─ delegate ─► back-office worker
                                                            (Muse API / agent gateway, tools + memory)
                                                            ─► spoken summary injected on completion
```

- **Tier 1 — conversation lane.** A direct streaming call to a fast model
  with a small, spoken-style system prompt. It answers chat itself and holds
  a hard discipline: it never states a result it hasn't been given, and a
  spoken promise without a real dispatch counts as a failure.
- **Tier 2 — the agent as worker.** Delegation is an async call to an
  OpenAI-compatible agent gateway (default profile: full tools + memory).
  On completion, the worker's own spoken summary is injected into the live
  conversation as an interruptible spoken turn.
- **Failure is spoken, never silent.** If the lane provider or the agent is
  unreachable, the front-end says so out loud and the conversation survives.
- `hermes_voice_phase0.py` is the earlier single-tier version (talk straight
  to the agent through a tool-trimmed profile), kept runnable for comparison.

## Measured performance (desk, October 2026)

| Stage | Time |
|---|---|
| Transcription (MLX Whisper small, warm) | 0.07–0.12 s |
| TTS first byte (Pocket, local) | 91–99 ms |
| Barge-in stop (simulated) | 155–162 ms |
| Chat reply, end of speech → first sound (relay lane) | ~1.3 s median (re-measured 2026-10-27) |
| Delegation acknowledgment (relay lane) | ~3.3 s median (re-measured) |
| Chat reply (local routed lane, not shipped) | 0.40 s median |
| Delegation acknowledgment (local routed lane, not shipped) | 1.51 s median |

For context: independent benchmarks put frontier speech-to-speech models at
0.8–1.2 s time-to-first-audio on real tasks, and most production voice agents
at 1.4–1.7 s median end-to-end. The local stages here (STT, TTS, barge-in)
run at best-in-class times at zero marginal cost; the remaining gap on the
relay route is the lane model's first token. The Phase 2 local lane closes
most of that gap on chat but is not shipped — it failed the discipline and
ack gates (see the snapshot-scope note above). Full reasoning and test
evidence: `RUNBOOK.md`.

## Running it

See `RUNBOOK.md` (Phase 1, the daily driver) — start/stop, wake behavior,
environment knobs, logs, and troubleshooting. `install.sh` sets up the
virtualenv.

## Requirements

- macOS (developed on Apple Silicon), Python 3.12, `portaudio` (for PyAudio)
- **Local speech engines** (default):
  - **STT**: MLX Whisper (`mlx-community/whisper-small-mlx` by default; faster-whisper or `HERMES_STT=kyutai` selectable)
  - **TTS**: Local Qwen3-TTS MLX sidecar (`HERMES_QWEN_TTS_URL`, default `http://127.0.0.1:18083`, speaker `Ryan`); Pocket TTS (`HERMES_TTS_ENGINE=pocket`) and Kyutai TTS 1.6B (`HERMES_TTS_ENGINE=kyutai`) remain selectable
- **Cloud mode (`--cloud` / `CLOUD_PROVIDERS_ONLY=1`)**: OpenRouter LLM + OpenAI/Deepgram/Groq STT + OpenAI/ElevenLabs/Cartesia TTS (no local MLX caches required)
- **Conversation lane**: Any OpenAI-compatible streaming endpoint (`LANE_BASE_URL` / `LANE_MODEL`), or optional `GEMINI_LIVE_BACKEND=gemini-live` speech-to-speech mode
- **Back-office worker**: Direct Muse API (`HERMES_WORKER_BACKEND=muse-api`, default) or an OpenAI-compatible agent bridge (`HERMES_WORKER_URL`, e.g. `http://127.0.0.1:8011/v1`)
- API keys supplied through environment / local `.env` files at runtime — no key is ever stored in this code.

## A note on this copy

This is a sanitized snapshot of a working personal deployment. Machine
specifics — absolute paths, the user's name in prompts and test fixtures,
keys — have been parameterized or replaced with placeholders (e.g.
`/path/to/hermes-voice` in the test scripts, "the user" in the lane prompt).
Behavior and measurements are unchanged. Audio fixtures (`tests/*.wav`)
from the original test runs are not included; the test scripts regenerate
what they need.

## The back office: you need an agent harness

Vibherpunk Audio is a voice front end, not an agent. The parts divide like this:

- **Whisper** hears (speech to text). **Pocket TTS** speaks. Neither does anything else.
- **The conversation lane** (default model: GLM-5.3-Flash) talks. It answers what
  can be answered on the spot and delegates everything that is real work.
- **OpenCode Go is only a model provider** — it rents access to the lane and
  worker models. It has no tools and cannot act on your computer.
- **Real work** — reading files, checking a calendar, searching memory, running
  commands, sending messages — is done by a back-office **agent harness** the
  lane delegates to.

The back office is reached through one OpenAI-shaped chat endpoint
(`HERMES_WORKER_URL`, default `http://127.0.0.1:8642/v1`). The reference build
uses the Hermes agent harness,
which runs on your computer with its own tools, memory, and skills, and reports
back when a delegated task is done; the result is then spoken aloud.

Any harness that exposes an equivalent endpoint can serve as the back office.
A bare model API cannot — it will reply with text but take no action, because
nothing behind it can touch your computer. Using a Claude- or
Antigravity-based agent as the back office would require a small bridge that
accepts the chat request, hands the task to that agent, and returns its
result; that bridge is not included in this repo.

Without a harness connected, the system still talks, but delegated requests
report that the back office is unavailable.

## License

Vibherpunk Audio is free for personal and other noncommercial use under the
PolyForm Noncommercial License 1.0.0 — see [LICENSE](LICENSE).

Commercial use of any kind is **not** covered by that license. That includes
using the software inside a business or in a product, even if the software
itself is given away for free. Commercial use requires a separate commercial
license from the copyright holder. To ask about one, open an issue on this repository.

## Current state — December 2026

- **Three transports**:
  - **Desk** ([hermes_voice.py](hermes_voice.py), `run.sh`): Local mic/speakers with `sherpa-onnx` wake-word gating and Silero VAD barge-in.
  - **Mobile WebRTC PWA** ([mobile_server.py](mobile_server.py), `run_mobile.sh`, `client/`): Single-screen PWA (`:8917`, typically exposed over Tailscale Serve `:8443` with private `coturn` TURN relay) featuring Talk / Mute / Volume controls, a Details drawer, and **live animated avatar lip-sync** (`#avatarRenderer` driving the 5 `vibherpunk-*.png` sprite frames from playback-locked PCM-RMS loudness, plus `AudioLevelTap` / `VisemeTap` and opt-in `FACE_SYNC_ENABLED=1` video).
  - **Pixel Watch / Wear OS relay** (`wearable_bridge/`, `wearable_android/`): Optional Opus-over-WebSocket relay (`:8918`, Tailscale `:8449`), Wear OS + phone companion Kotlin apps, optional `/ws/amuse` target, and guarded outbound phone-call handoff.
- **Speech & model stack**:
  - **TTS**: Defaulted to local **Qwen3-TTS** MLX (`127.0.0.1:18083`, `Qwen3TTSService` / `AvatarQwenTTS`), with Pocket TTS (`HERMES_TTS_ENGINE=pocket`), Kyutai 1.6B (`HERMES_TTS_ENGINE=kyutai`), and cloud TTS (`--cloud`) available.
  - **STT**: Local MLX Whisper (`whisper-small-mlx`) by default, with faster-whisper, Kyutai STT, and cloud STT (`--cloud`) available.
  - **Lane & Worker**: OpenAI-compatible fast conversation lane (`LANE_BASE_URL` / `LANE_MODEL`) + direct Muse API worker (`HERMES_WORKER_BACKEND=muse-api`, `muse-spark-1.3-contributor` with native agent tools) or an OpenAI-compatible agent bridge (`AGY_WORKER_URL` / `HERMES_WORKER_URL`), plus optional `GEMINI_LIVE_BACKEND=gemini-live`.
