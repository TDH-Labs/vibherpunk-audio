#!/bin/zsh
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Vibherpunk Audio (formerly hermes-voice) — MOBILE transport server entry point.
# Conversation lane: an OpenAI-compatible endpoint (LANE_BASE_URL, reasoning off by default). Worker runs Muse Spark 1.3 Contributor via the direct Muse API with native agent tools.
# Same key discipline as run.sh: values are read from local files at runtime
# and never printed. The mobile access token lives in
# ~/.gemini/antigravity/voice/mobile-voice-token (created 0600 on first run if absent).
VOICE_ENV="${HOME}/.gemini/antigravity/voice/.env"
if [ ! -f "$VOICE_ENV" ]; then
  VOICE_ENV="${HOME}/.hermes/.env"
fi
export API_SERVER_KEY=$(grep '^API_SERVER_KEY' "$VOICE_ENV" | head -1 | cut -d= -f2-)
export OPENCODE_GO_API_KEY=$(grep '^OPENCODE_GO_API_KEY' "$VOICE_ENV" | head -1 | cut -d= -f2-)
export OPENDESIGN_API_KEY=$(grep '^CUSTOM_PROVIDER_OPENDESIGN_KEY=' "${HOME}/.hermes/.env" | head -1 | cut -d= -f2- | tr -d "\"'")
export LANE_API_KEY="${LANE_API_KEY:-$OPENDESIGN_API_KEY}"
# Talker lane (changed 2026-11-27): local Qwen on oMLX —
# measured ~1.3 s/reply vs ~13 s via the AGY bridge and ~6.1 s/turn for
# the old Gemma/LM Studio lane (LM Studio also currently down). Override
# with LANE_BASE_URL/LANE_MODEL env to go back.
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

export LANE_BASE_URL="${LANE_BASE_URL:-http://127.0.0.1:8000/v1}"
export LANE_MODEL="${LANE_MODEL:-Qwen3.6-35B-A3B-oQ3e-mtp}"
export LANE_MTPLX_BASE_URL=""
export LANE_REASONING_EFFORT="${LANE_REASONING_EFFORT:-none}"
export HERMES_LANE_BACKEND="${HERMES_LANE_BACKEND:-relay}"
export GEMINI_LIVE_API_KEY=$(grep '^GEMINI_LIVE_API_KEY' "$VOICE_ENV" | head -1 | cut -d= -f2-)
if [ -z "$OPENCODE_GO_API_KEY" ]; then
  # Fallback: the desk run.sh carries it (same local-only discipline).
  export OPENCODE_GO_API_KEY=$(grep '^export OPENCODE_GO_API_KEY=' "${SCRIPT_DIR}/run.sh" | head -1 | cut -d= -f2-)
fi
TOKEN_FILE="${HOME}/.gemini/antigravity/voice/mobile-voice-token"
if [ ! -f "$TOKEN_FILE" ] && [ -f "${HOME}/.hermes/mobile-voice-token" ]; then
  TOKEN_FILE="${HOME}/.hermes/mobile-voice-token"
fi
if [ ! -f "$TOKEN_FILE" ]; then
  umask 077
  mkdir -p "${HOME}/.gemini/antigravity/voice"
  head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$TOKEN_FILE"
fi
chmod 600 "$TOKEN_FILE"
export MOBILE_ACCESS_TOKEN=$(cat "$TOKEN_FILE")
export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"
# Back-office worker (changed 2026-12-07): Muse Spark 1.3 Contributor via
# the direct Meta Muse API (https://api.meta.ai/v1) with native agent tools
# (replaces Muse Code CLI to eliminate ~40k/step CLI prompt bloat and ~8s MCP startup).
export HERMES_WORKER_BACKEND="${HERMES_WORKER_BACKEND:-muse-api}"
export MUSE_API_BASE_URL="${MUSE_API_BASE_URL:-https://api.meta.ai/v1}"
export HERMES_WORKER_MODEL="${HERMES_WORKER_MODEL:-muse-spark-1.3-contributor}"
export HERMES_WORKER_WORKSPACE="${HERMES_WORKER_WORKSPACE:-${HOME}}"
export FACE_SYNC_ENABLED="${FACE_SYNC_ENABLED:-0}"
export HERMES_VOICE="${SCRIPT_DIR}/voices/aussie-clone-v2.wav"
export HERMES_TTS_TEMP=0.9
cd "${SCRIPT_DIR}"
exec .venv/bin/python mobile_server.py
