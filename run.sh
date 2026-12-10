#!/bin/zsh
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Vibherpunk Audio (formerly hermes-voice) — Phase 1 two-tier front-end (daily driver entry point).
# Conversation lane: an OpenAI-compatible endpoint (LANE_BASE_URL, reasoning off by default). Worker runs Muse Spark 1.3 Contributor via the direct Muse API with native agent tools.
# Exports the keys the bot needs from ~/.gemini/antigravity/voice/.env (values are
# never printed), then runs the bot from the project venv.
VOICE_ENV="${HOME}/.gemini/antigravity/voice/.env"
if [ ! -f "$VOICE_ENV" ]; then
  VOICE_ENV="${HOME}/.hermes/.env"
fi
export API_SERVER_KEY=$(grep '^API_SERVER_KEY' "$VOICE_ENV" | head -1 | cut -d= -f2-)
export OPENCODE_GO_API_KEY=$(grep '^OPENCODE_GO_API_KEY' "$VOICE_ENV" | head -1 | cut -d= -f2-)
export OPENDESIGN_API_KEY=$(grep '^CUSTOM_PROVIDER_OPENDESIGN_KEY=' "${HOME}/.hermes/.env" | head -1 | cut -d= -f2- | tr -d "\"'")
export LANE_API_KEY="${LANE_API_KEY:-$OPENDESIGN_API_KEY}"
# Cloud provider mode switch (when --cloud argument passed or CLOUD_PROVIDERS_ONLY=1)
if [ "${1:-}" = "--cloud" ] || [ "${CLOUD_PROVIDERS_ONLY:-}" = "1" ] || [ "${HERMES_VOICE_MODE:-}" = "cloud" ]; then
  export CLOUD_PROVIDERS_ONLY=1
  export LANE_PROVIDER=openrouter
  export LANE_BASE_URL="${LANE_BASE_URL:-https://openrouter.ai/api/v1}"
  export LANE_MODEL="${LANE_MODEL:-openai/gpt-4o-mini}"
  export HERMES_STT="${HERMES_STT:-cloud}"
  export HERMES_TTS_ENGINE="${HERMES_TTS_ENGINE:-cloud}"
  export OPENAI_TTS_VOICE="${OPENAI_TTS_VOICE:-nova}"
fi

export LANE_BASE_URL="${LANE_BASE_URL:-http://127.0.0.1:1234/v1}"
export LANE_MODEL="${LANE_MODEL:-gemma-4-26b-a4b-it-qat-mlx}"
export LANE_MTPLX_BASE_URL=""
export LANE_REASONING_EFFORT="${LANE_REASONING_EFFORT:-none}"
export HERMES_LANE_BACKEND="${HERMES_LANE_BACKEND:-relay}"
export GEMINI_LIVE_API_KEY=$(grep '^GEMINI_LIVE_API_KEY' "$VOICE_ENV" | head -1 | cut -d= -f2-)
export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"
# Back-office worker (changed 2026-12-07): Muse Spark 1.3 Contributor via
# the direct Meta Muse API (https://api.meta.ai/v1) with native agent tools
# (replaces Muse Code CLI to eliminate ~40k/step CLI prompt bloat and ~8s MCP startup).
export HERMES_WORKER_BACKEND="${HERMES_WORKER_BACKEND:-muse-api}"
export MUSE_API_BASE_URL="${MUSE_API_BASE_URL:-https://api.meta.ai/v1}"
export HERMES_WORKER_MODEL="${HERMES_WORKER_MODEL:-muse-spark-1.3-contributor}"
export HERMES_WORKER_WORKSPACE="${HERMES_WORKER_WORKSPACE:-${HOME}}"
# Kyutai lane (2026-11-21, feature-flagged alternate; defaults below are UNSET = current lane):
# export HERMES_STT=kyutai            # ears: Kyutai STT via adapter :8084 (default: mlx Whisper)
# export HERMES_TTS_ENGINE=kyutai     # voice: Kyutai TTS 1.6B via adapter :8084 (default: qwen)
# export HERMES_KYUTAI_URL=http://127.0.0.1:8084
# export HERMES_KYUTAI_TTS_VOICE=     # empty = adapter default Kyutai voice
export HERMES_VOICE="${SCRIPT_DIR}/voices/aussie-clone-v2.wav"
export HERMES_TTS_TEMP=0.9
export HERMES_WAKE_ENGINE=sherpa
cd "${SCRIPT_DIR}"
exec .venv/bin/python hermes_voice.py
