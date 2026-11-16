#!/bin/zsh
# Vibherpunk Audio (formerly hermes-voice) — MOBILE transport server entry point.
# Conversation lane: Gemma 4 26B-A4B (local MLX :8123 -> MTPLX :8271) with OpenRouter (openai/gpt-oss-120b) failover. Worker stays on the Hermes API server.
# Same key discipline as run.sh: values are read from local files at runtime
# and never printed. The mobile access token lives in
# ~/.gemini/antigravity/voice/mobile-voice-token (created 0600 on first run if absent).
VOICE_ENV="${HOME}/.gemini/antigravity/voice/.env"
if [ ! -f "$VOICE_ENV" ]; then
  VOICE_ENV="${HOME}/.hermes/.env"
fi
export API_SERVER_KEY=$(grep '^API_SERVER_KEY=' "$VOICE_ENV" | head -1 | cut -d= -f2- | tr -d "\"'" || true)
export OPENCODE_GO_API_KEY=$(grep '^OPENCODE_GO_API_KEY=' "$VOICE_ENV" | head -1 | cut -d= -f2- | tr -d "\"'" || true)
HERMES_ENV="${HOME}/.hermes/.env"
if [ -f "$HERMES_ENV" ]; then
  export OPENDESIGN_API_KEY=$(grep '^CUSTOM_PROVIDER_OPENDESIGN_KEY=' "$HERMES_ENV" | head -1 | cut -d= -f2- | tr -d "\"'" || true)
  if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    export OPENROUTER_API_KEY=$(grep '^OPENROUTER_API_KEY=' "$HERMES_ENV" | head -1 | cut -d= -f2- | tr -d "\"'" || true)
  fi
  if [ -z "${OPENAI_API_KEY:-}" ]; then
    export OPENAI_API_KEY=$(grep -E '^(OPENAI_API_KEY|VOICE_TOOLS_OPENAI_KEY)=' "$HERMES_ENV" | head -1 | cut -d= -f2- | tr -d "\"'" || true)
  fi
fi
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  export OPENROUTER_API_KEY=$(grep '^OPENROUTER_API_KEY=' "$VOICE_ENV" 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"'" || true)
fi
if [ -z "${OPENAI_API_KEY:-}" ]; then
  export OPENAI_API_KEY=$(grep '^OPENAI_API_KEY=' "$VOICE_ENV" 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"'" || true)
fi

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

export LANE_BASE_URL="${LANE_BASE_URL:-http://127.0.0.1:8123/v1}"
export LANE_MODEL="${LANE_MODEL:-/Users/ai/.mtplx/models/mlx-community--gemma-4-26b-a4b-it-4bit}"
export LANE_MTPLX_BASE_URL="${LANE_MTPLX_BASE_URL:-http://127.0.0.1:8271/v1}"
export LANE_MTPLX_MODEL="${LANE_MTPLX_MODEL:-mlx-community-gemma-4-26b-a4b-it-4bit}"
export LANE_FALLBACK_BASE_URL="${LANE_FALLBACK_BASE_URL:-https://openrouter.ai/api/v1}"
export LANE_FALLBACK_MODEL="${LANE_FALLBACK_MODEL:-openai/gpt-oss-120b}"
if [ -z "$OPENCODE_GO_API_KEY" ]; then
  # Fallback: the desk run.sh carries it (same local-only discipline).
  export OPENCODE_GO_API_KEY=$(grep '^export OPENCODE_GO_API_KEY=' /Users/ai/workspace/hermes-voice/run.sh | head -1 | cut -d= -f2- || true)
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
export AGY_WORKER_URL="${AGY_WORKER_URL:-http://127.0.0.1:8011/v1}"
export AGY_WORKER_MODEL="${AGY_WORKER_MODEL:-claude-sonnet-5-5}"
export HERMES_WORKER_URL="$AGY_WORKER_URL"
export HERMES_WORKER_MODEL="$AGY_WORKER_MODEL"
export HERMES_VOICE=/Users/ai/workspace/hermes-voice/voices/aussie-clone-v2.wav
export HERMES_TTS_TEMP=0.9
cd /Users/ai/workspace/hermes-voice
exec env -u PYTHONPATH /Users/ai/workspace/hermes-voice/.venv/bin/python mobile_server.py
