#!/bin/zsh
# Vibherpunk Audio wearable bridge — launchd entry point.
set -euo pipefail

VOICE_ENV="${HOME}/.gemini/antigravity/voice/.env"
if [ ! -f "$VOICE_ENV" ]; then
  VOICE_ENV="${HOME}/.hermes/.env"
fi

if [ -f "$VOICE_ENV" ]; then
  export API_SERVER_KEY=$(grep '^API_SERVER_KEY=' "$VOICE_ENV" | head -1 | cut -d= -f2- || true)
  export OPENCODE_GO_API_KEY=$(grep '^OPENCODE_GO_API_KEY=' "$VOICE_ENV" | head -1 | cut -d= -f2- || true)
fi

export LANE_BASE_URL="${LANE_BASE_URL:-http://127.0.0.1:8000/v1}"
export LANE_MODEL="${LANE_MODEL:-Qwen3.6-35B-A3B-oQ3e-mtp}"
export LANE_REASONING_EFFORT="${LANE_REASONING_EFFORT:-none}"
export HERMES_ASR_LOCAL_URL="${HERMES_ASR_LOCAL_URL:-http://127.0.0.1:18082}"
export HERMES_QWEN_TTS_URL="${HERMES_QWEN_TTS_URL:-http://127.0.0.1:18083}"
export AGY_BRIDGE_URL="${AGY_BRIDGE_URL:-http://127.0.0.1:8011}"
export AMUSE_VOICE_WS_URL="${AMUSE_VOICE_WS_URL:-ws://127.0.0.1:3001/api/voice/ws}"
export FACE_SYNC_ENABLED="${FACE_SYNC_ENABLED:-0}"
export WEARABLE_BRIDGE_HOST="${WEARABLE_BRIDGE_HOST:-127.0.0.1}"
export WEARABLE_BRIDGE_PORT="${WEARABLE_BRIDGE_PORT:-8918}"
SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${SCRIPT_DIR:h}"
export HERMES_VOICE_DIR="${HERMES_VOICE_DIR:-${REPO_ROOT}}"
export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"

export HERMES_SHARED_MEMORY_DIR="${HERMES_SHARED_MEMORY_DIR:-${REPO_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${HERMES_VOICE_DIR}:${PYTHONPATH:-}"

cd "${REPO_ROOT}"
exec "${HERMES_VOICE_DIR}/.venv/bin/python" -m wearable_bridge.server
