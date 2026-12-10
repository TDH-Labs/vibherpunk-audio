"""Configuration constants for the Vibherpunk Audio wearable bridge."""

from __future__ import annotations

import os
from pathlib import Path

BIND_HOST = os.environ.get("WEARABLE_BRIDGE_HOST", "127.0.0.1")
BIND_PORT = int(os.environ.get("WEARABLE_BRIDGE_PORT", "8918"))
TAILSCALE_HTTPS_PORT = int(os.environ.get("WEARABLE_TAILSCALE_PORT", "8449"))

ASR_LOCAL_URL = os.environ.get("HERMES_ASR_LOCAL_URL", "http://127.0.0.1:18082").rstrip("/")
TTS_LOCAL_URL = os.environ.get("HERMES_QWEN_TTS_URL", "http://127.0.0.1:18083").rstrip("/")
LANE_BASE_URL = os.environ.get("LANE_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
LANE_MODEL = os.environ.get("LANE_MODEL", "Qwen3.6-35B-A3B-oQ3e-mtp")
LANE_REASONING_EFFORT = os.environ.get("LANE_REASONING_EFFORT", "none")
AGY_BRIDGE_URL = os.environ.get("AGY_BRIDGE_URL", "http://127.0.0.1:8011").rstrip("/")
AMUSE_VOICE_WS_URL = os.environ.get(
    "AMUSE_VOICE_WS_URL", "ws://127.0.0.1:3001/api/voice/ws"
).strip()
AMUSE_CHAT_ID = int(os.environ.get("AMUSE_CHAT_ID", "1"))
AMUSE_VOICE_WS_CONNECT_TIMEOUT_S = float(
    os.environ.get("AMUSE_VOICE_WS_CONNECT_TIMEOUT_S", "5.0")
)

HERMES_VOICE_DIR = Path(
    os.environ.get("HERMES_VOICE_DIR", str(Path(__file__).resolve().parent.parent))
)
WEARABLE_DIR = Path(
    os.environ.get(
        "WEARABLE_DATA_DIR",
        str(Path.home() / ".gemini" / "antigravity" / "voice" / "wearable"),
    )
)
TOKENS_FILE = Path(os.environ.get("WEARABLE_TOKENS_FILE", str(WEARABLE_DIR / "tokens.json")))
HELD_FILE = Path(os.environ.get("WEARABLE_HELD_FILE", str(WEARABLE_DIR / "held.json")))

# Audio & framing contract
UPLINK_SAMPLE_RATE = 16000
DOWNLINK_SAMPLE_RATE = 24000
AUDIO_CHANNELS = 1
SUPPORTED_FRAME_MS = (20, 40, 60)
DEFAULT_FRAME_MS = 20
OPUS_BITRATE = int(os.environ.get("WEARABLE_OPUS_BITRATE", "24000"))

# Performance bar: local_balanced
PERF_BAR = "local_balanced"
PERF_HARD_MAX_S = 5.0
PERF_BRIDGE_WARM_P95_S = 1.8

# ASR pre-speech buffer & short-word-safe VAD+RMS gate
ASR_PRESPEECH_SECS = 2.5
ASR_MIN_SEGMENT_SECS = 0.16
ASR_MIN_RMS = 0.002

# Disconnect drain timeout before force-canceling Pipecat pipeline
DISCONNECT_DRAIN_TIMEOUT_S = 3.0
SESSION_START_NEGOTIATION_TIMEOUT_S = 1.5

# VibeHard Phone (voice-live) handoff configuration
VOICE_LIVE_URL = os.environ.get("VOICE_LIVE_URL", "http://127.0.0.1:18081").rstrip("/")
VOICE_LIVE_ACCOUNT = os.environ.get("VOICE_LIVE_ACCOUNT", "personal")
VOICE_LIVE_FROM_NUMBER = os.environ.get("VOICE_LIVE_FROM_NUMBER", "")
OUTBOUND_CALLBACK_TOKEN_FILE = Path(
    os.environ.get(
        "OUTBOUND_CALLBACK_TOKEN_FILE",
        str(WEARABLE_DIR / "callback-secret"),
    )
).expanduser()

CALL_CONFIRM_MODE = "tap_required_external"
CALL_PENDING_TTL_S = float(os.environ.get("WEARABLE_CALL_PENDING_TTL_S", "120.0"))
CALL_POLL_INTERVAL_S = float(os.environ.get("WEARABLE_CALL_POLL_INTERVAL_S", "3.0"))
CALL_POLL_MAX_DURATION_S = float(os.environ.get("WEARABLE_CALL_POLL_MAX_DURATION_S", "2100.0"))
CALL_MIN_SPOKEN_RMS = float(os.environ.get("WEARABLE_CALL_MIN_SPOKEN_RMS", "0.004"))
CALL_VAD_IDLE_WAIT_S = float(os.environ.get("WEARABLE_CALL_VAD_IDLE_WAIT_S", "15.0"))

# Strict allowlisted numbers eligible for guarded spoken-yes OR watch tap;
# ANY other number requires a signed physical watch call.approve tap.
CALL_ALLOWLISTED_NUMBERS = frozenset(
    n.strip()
    for n in os.environ.get("WEARABLE_CALL_ALLOWLISTED_NUMBERS", "").split(",")
    if n.strip()
)
