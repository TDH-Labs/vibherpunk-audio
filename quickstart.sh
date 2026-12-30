#!/bin/sh
# Vibherpunk Audio quickstart: create .venv (Python 3.12 via uv), install
# pinned direct dependencies, run doctor.
#   ./quickstart.sh            install + doctor
#   ./quickstart.sh --doctor   doctor only
#   ./quickstart.sh --cloud    install + doctor for the OpenRouter lane
set -eu
cd "$(dirname "$0")"
CLOUD=""
DOCTOR_ONLY=""
for arg in "$@"; do
  case "$arg" in
    --cloud) CLOUD="--cloud" ;;
    --doctor) DOCTOR_ONLY="1" ;;
    *) echo "quickstart.sh: unknown argument $arg" >&2; exit 2 ;;
  esac
done
if [ -n "$DOCTOR_ONLY" ]; then
  if [ ! -x .venv/bin/python ]; then
    echo "doctor: .venv missing — remedy: run ./quickstart.sh to create it" >&2
    exit 1
  fi
  exec .venv/bin/python doctor.py $CLOUD
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "quickstart: uv not found — remedy: install uv (https://docs.astral.sh/uv/getting-started/installation/) and brew install portaudio, then rerun ./quickstart.sh" >&2
  exit 1
fi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python doctor.py $CLOUD
echo "Next: ./run.sh $CLOUD"
