# Vibherpunk Audio
**Own your voice loop.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-lightgrey.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)

A local desk voice front end for your own AI agent. It listens on your Mac, talks back on your Mac, and stops talking when you interrupt it.

We benchmarked it against MiniCPM-o 5.5 (27,497 GitHub stars, measured 2026-12-29), a full-duplex model. Single turn: dead tie on first audio (1,228 ms vs 1,238 ms). Long conversation: MiniCPM speaks first, we finish the sentence — 4 of 4 turns clean, theirs truncated 2 of 4. Full method and raw numbers in `BENCHMARKS.md`. We publish the losses too.

Ears and mouth run locally in both supported configurations. Transcripts go to the one lane endpoint you configure — point it at your own hardware and nothing leaves your network. There is no silent fallback to another provider: if your lane is down, the failure is spoken, not rerouted. On the cloud lane, OpenRouter routes the model you chose to its upstream providers — that routing is OpenRouter's, and this program sets no provider order or fallback preference.

![Cold install, security tests, and TTS/STT loop — real output](docs/demo.gif)

## Why
- **Interruptible:** barge-in stops playback; silence stays silent (VAD-gated).
- **Finishes sentences:** context survives correction turns ("teal… actually orange… what was it before?").
- **Failure is spoken, never silent:** if the lane or delegation harness dies, it says so instead of going quiet.
- **Your agent, your hardware:** the brain is one endpoint you pick; real work delegates over HTTP to your own agent harness, which owns tools and permissions.

## Benchmarks (measured 2026-12-29, M4 Max 36 GB)
| Test | Vibherpunk relay | MiniCPM-o 5.5 (local) |
|---|---|---|
| Single-turn first audio, warm, median n=7 | 1,228 ms | 1,238 ms |
| Consecutive turns first audio, median n=4 | 1,861 ms | 1,208 ms |
| Consecutive turns completed cleanly | 4/4 | 2/4 (2 truncated) |
| Consecutive complete-turn median | 6,396 ms | 3,652 ms |
| Context recall/correction | 4/4 | knew answers, cut off speaking them |
| 30 s silence | clean | clean (with VAD gate) |
| Barge-in | 5/5, ~827 ms median stop | 706 ms p50 in gated pilot |

MiniCPM is ~35% faster to first audio in long conversation. We are not claiming otherwise. Method and caveats: `BENCHMARKS.md`. The harness in `bench/` probes lane first-token latency only; it cannot reproduce the end-to-end table above.

## Quickstart
Requirements: macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/), `portaudio` (`brew install portaudio`). Python 3.12 is provisioned by uv into `.venv`.

Pick one lane configuration first — you supply the lane endpoint; this is the voice loop, not the brain:

- **Local lane:** run any OpenAI-compatible server on loopback (e.g. LM Studio at `http://127.0.0.1:1234/v1`) serving a model you name.
- **Cloud lane:** an OpenRouter API key. Speech-to-text and text-to-speech still run locally; only the conversation lane is cloud.

```sh
git clone <this-repo> vibherpunk-audio && cd vibherpunk-audio
cp templates/hermes.env.example .env && chmod 600 .env
# edit .env: local lane -> LANE_BASE_URL + LANE_MODEL
#             cloud lane -> OPENROUTER_API_KEY
./quickstart.sh          # creates .venv, installs deps, runs doctor
./run.sh                 # desk voice loop (local lane)
./run.sh --cloud         # desk voice loop (OpenRouter lane)
```

With a warm uv cache, install + doctor takes under 5 minutes; that excludes the first-run model download (MLX Whisper + Pocket TTS, ~676 MiB total — see `models-manifest.json`), which happens on first `./run.sh`. The Silero VAD (~2.2 MiB) and Smart Turn v3 (~8.3 MiB) models arrive bundled with the Pipecat install, not as a first-run download. Weights are never redistributed here.

`./quickstart.sh --doctor` (add `--cloud` for the cloud lane) checks platform, Python 3.12, portaudio, dependencies, and probes your configured lane for reachability and that it serves `LANE_MODEL`. Every failure names the exact remedy.

## How it works
```
mic -> Silero VAD + Smart Turn -> MLX Whisper STT (local) -> conversation lane -> Pocket TTS (local) -> speakers
                                                                  |
                                                                  +-- delegate --> your agent harness (HERMES_WORKER_URL, https or loopback)
                                                                                   --> spoken summary when it finishes
```
Built on [Pipecat](https://github.com/pipecat-ai/pipecat). The lane answers conversation itself and delegates real work to your harness over an OpenAI-shaped HTTP endpoint. Without a harness it still talks; delegated requests report the back office is unavailable. This program has no built-in file, shell, or web tools — your harness owns tools and permissions.

## Security — read this
- **One lane, no fallback.** Exactly one lane endpoint is used: your loopback server or OpenRouter. A local lane plus an OpenRouter key in `.env` never fails over to the cloud. Redirects are refused on every outbound request (lane, delegation, doctor, bench probe), so a key or transcript payload is never re-sent to a redirect target on another host or over cleartext.
- **Keys by exact host.** A key is attached only by exact host match over https or to loopback. Lookalike hosts get no key, unknown hosts get no key, and cleartext http to a known provider is refused. A configured endpoint receives its own key — that is how OpenAI-compatible clients work — so only configure endpoints you trust.
- **Delegation is https-or-loopback only**, and its key is sent only to the exact `HERMES_WORKER_URL` you configured. Cleartext delegation to a non-loopback host is refused before any request.
- **`.env` is allowlisted.** Only the documented keys in `templates/hermes.env.example` are read, only from `./.env`. No other app's env file is ever read. Keep `.env` at chmod 600; keys never live in this repo.
- **Transcript log.** Session events including truncated transcript and spoken text are logged locally to `logs/metrics.jsonl` (directory mode 0700, file mode 0600) and echoed to the console. Opt out entirely — no log file and no event text on the console — with `VIBHERPUNK_TRANSCRIPT_LOG=off` in `.env`. See `SECURITY.md`.

## Honest limits
- macOS / Apple Silicon only in v0.1.0; other platforms untested and doctor will say so.
- You supply the lane endpoint (local server or OpenRouter key) and, optionally, the agent harness.
- Direct dependencies are pinned in `requirements.txt`; transitive dependencies are resolved by uv at install time (no lockfile in v0.1.0).
- Spoken failure covers lane and delegation-harness failure. Microphone, speech-to-text, or text-to-speech failure cannot be spoken (there may be no working voice to speak with); check the console and doctor output.
- Best-effort support, no SLA. Issues need `./quickstart.sh --doctor` output.
- Not a model. If you want a full-duplex model, MiniCPM-o/Moshi are excellent.

## Roadmap (v0.2, not in this release)
- Mobile phone client (WebRTC PWA) and watch relay.
- Wake-word gating (dormant fail-closed code is in the tree but forced off and unreachable through documented configuration in v0.1.0).
- Built-in worker tools, if they can arrive with their own cold tests and security review. Until then, delegation to your harness is the supported path.

## Tests
Behavior tests for the claims above (key routing, cleartext and redirect refusal, `.env` allowlist, no cloud fallback or provider preference, delegation key scope, log permissions and console opt-out, doctor probe, wake fail-closed) run with a plain runner — no pytest required:

```sh
python3 tests/test_security_defaults.py
```

## Topics
`voice-assistant` `speech-to-speech` `local-ai` `whisper` `tts` `barge-in` `macos` `self-hosted` `ai-agent`

## License
Apache-2.0 — see [LICENSE](LICENSE). Model weights keep their own upstream licenses; see `models-manifest.json` and [NOTICE](NOTICE).
