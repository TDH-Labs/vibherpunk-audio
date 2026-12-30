#!/bin/sh
# Vibherpunk Audio v0.1.0 — desk voice loop.
#   ./run.sh          local lane (LANE_BASE_URL/LANE_MODEL in ./.env)
#   ./run.sh --cloud  OpenRouter lane (OPENROUTER_API_KEY in ./.env);
#                     speech-to-text and text-to-speech stay local.
# Configuration is read only from ./.env, allowlisted keys only
# (vibherpunk_env.py). No other app's env file is ever read.
set -eu
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
if [ ! -x .venv/bin/python ]; then
  echo "run.sh: .venv missing — run ./quickstart.sh first" >&2
  exit 1
fi
CLOUD=""
if [ "${1:-}" = "--cloud" ]; then CLOUD="--cloud"; fi
# Allowlisted .env loader: prints exports for documented keys only.
eval "$(.venv/bin/python vibherpunk_env.py $CLOUD .env)"
export LANE_BASE_URL="${LANE_BASE_URL:-http://127.0.0.1:1234/v1}"
export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"
exec .venv/bin/python hermes_voice.py
