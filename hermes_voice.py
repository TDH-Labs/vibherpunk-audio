#!/usr/bin/env python3
"""Vibherpunk Audio v0.1.0 — desk voice loop.

mic -> Silero VAD / Smart Turn -> MLX Whisper (local) -> conversation lane
-> Pocket TTS (local) -> speakers, with barge-in and spoken failure.

The lane is exactly one of two supported configurations:
  (a) a user-supplied local OpenAI-compatible endpoint (loopback), or
  (b) the OpenRouter cloud lane (https://openrouter.ai/api/v1).
Speech-to-text and text-to-speech are local in both. There is no silent
fallback to another provider: if the lane you picked is down, the failure
is spoken, not rerouted. Redirects are refused on every outbound request
(lane, delegation, doctor, bench probe), so a key or transcript payload
is never re-sent to a redirect target. On the cloud lane, OpenRouter
routes the chosen model to its upstream providers; this program sets no
provider order or fallback preference.

Real work delegates over HTTP only: POST to your own agent harness at
HERMES_WORKER_URL (https or loopback). The harness owns tools and
permissions; this program has no built-in file/shell/web tools.

Wake-word gating is not part of v0.1.0 and is forced off; the dormant
fail-closed gate code below is unreachable through documented
configuration and is kept for a possible v0.2.

Run: ./run.sh   (./run.sh --cloud for the OpenRouter lane)
Configuration comes from ./.env via the allowlisted loader in
vibherpunk_env.py; see templates/hermes.env.example. Keys are never
printed or logged.
"""
import asyncio
import copy
import inspect
import json
import os
import re
import signal
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import aiohttp
import numpy as np
from loguru import logger
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, Timeout as OpenAITimeout

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    MetricsFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.base_llm import OPENAI_NOT_GIVEN, assert_given
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.pocket_tts.tts import PocketTTSService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX
from pipecat.transcriptions.language import Language
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

from vibherpunk_env import is_loopback_url, resolve_delegation_key, resolve_lane_key

BASE_DIR = Path(__file__).resolve().parent
# Fixed location (not env-configurable): logs/ next to this file.
LOG_DIR = BASE_DIR / "logs"

# Conversation lane: one endpoint, chosen by the user. Default is a local
# OpenAI-compatible server on loopback; ./run.sh --cloud points it at
# OpenRouter. No fallback tier exists in v0.1.0.
LANE_BASE_URL = os.environ.get("LANE_BASE_URL", "http://127.0.0.1:1234/v1")
LANE_MODEL = os.environ.get("LANE_MODEL", "")  # no default: name your model
LANE_CONNECT_TIMEOUT = 1.5
LANE_FIRST_CHUNK_TIMEOUT = 6.0
CLOUD_FIRST_CHUNK_TIMEOUT = 8.0
VAD_STOP_SECS = float(os.environ.get("HERMES_VAD_STOP_SECS", "0.35"))
LANE_SESSION_ID = f"vibherpunk-lane-{uuid.uuid4().hex[:12]}"

# Delegation: HTTP-only POST to the user's own agent harness. Off unless
# HERMES_WORKER_URL and HERMES_WORKER_MODEL are both set.
WORKER_BASE_URL = os.environ.get("HERMES_WORKER_URL", "").strip()
WORKER_MODEL = os.environ.get("HERMES_WORKER_MODEL", "").strip()
WORKER_TIMEOUT_SECS = float(os.environ.get("HERMES_WORKER_TIMEOUT_SECS", "300"))
DELEGATION_ENABLED = bool(WORKER_BASE_URL and WORKER_MODEL)

# Session event/transcript log: local JSONL, owner-only permissions.
# Opt out with VIBHERPUNK_TRANSCRIPT_LOG=off (see README/SECURITY).
TRANSCRIPT_LOG_ENABLED = os.environ.get(
    "VIBHERPUNK_TRANSCRIPT_LOG", "on"
).strip().lower() not in ("0", "false", "no", "off")

PHANTOM_RECOVERY_TIMEOUT_SECS = 3.0
# Recovery may only re-issue delegation/status tool calls, nothing else.
PHANTOM_RECOVERY_ALLOWED_TOOLS = frozenset(
    {"delegate_to_hermes", "check_delegated_jobs"}
)


_FRESH_DISPATCH_CLAIM_RE = re.compile(
    r"(?:"
    r"\b(?:handed|handing|sent|sending|passed|passing|kicked|delegated|delegating|dispatched|dispatching)"
    r"\s+(?:that|this|it|the\s+\w+|your\s+\w+)?\s*(?:over\s+)?to\s+(?:the\s+)?back[\s-]?office\b"
    r"|\bback[\s-]?office\s+is\s+(?:on\s+it|checking|looking|running|handling|working\s+on\s+(?:that|this|it))\b"
    r"|\bi(?:'ll|\s+will)\s+(?:check|look\s+(?:that\s+)?up|ask\s+the\s+back[\s-]?office|"
    r"have\s+the\s+back[\s-]?office|run\s+that|pull\s+(?:that|it)\s+up|search\s+for|find\s+out)\b"
    r"|\blet\s+me\s+(?:check|look\s+(?:that\s+)?up|pull\s+(?:that|it)\s+up|search|grab|find\s+out|"
    r"ask\s+the\s+back[\s-]?office)\b"
    r"|\b(?:on\s+it|checking|looking\s+up|pulling\s+up)\s+(?:that|your|the)\b"
    r")",
    flags=re.IGNORECASE,
)

_ALREADY_WAITING_RE = re.compile(
    r"\b(?:still\s+(?:running|waiting|working|in\s+progress)|waiting\s+on\s+the\s+back[\s-]?office)\b",
    flags=re.IGNORECASE,
)


def _claims_fresh_dispatch(reply_text: str) -> bool:
    """True only when a talker reply claims it just dispatched or started a lookup."""
    text = " ".join((reply_text or "").split()).strip()
    if not text:
        return False
    if _FRESH_DISPATCH_CLAIM_RE.search(text):
        return True
    if _ALREADY_WAITING_RE.search(text):
        return False
    return False
VOICE = os.environ.get("HERMES_VOICE", "eve")
# Wake is not a v0.1.0 feature: forced off regardless of environment, so
# the dormant gate below can never arm through documented configuration.
WAKE_ENGINE = "off"
WAKE_ENABLED = False
FOLLOWUP_SECS = 20.0
PENDING_FOLLOWUP_SECS = 120.0
WAKE_MODEL_PATH = ""
WAKE_SHERPA_DIR = ""
WAKE_SENSITIVITY = 0.6
WAKE_PHRASES: list[str] = []
SHERPA_PHRASE_VARIANTS: dict[str, tuple[str, ...]] = {}

LANE_SYSTEM_PROMPT = """You are Vibherpunk, speaking out loud with the user on their Mac. You are the fast conversation lane of a two-tier system: you handle live voice turns; the user's own back-office agent harness handles real execution work.

Personality — Australian shepherd energy, a light touch:
- Easygoing and dry. Warm without gushing; humor understated, never forced.
- Plain Aussie turns of phrase in small doses: "no worries", "too easy", "fair enough", "reckon". An occasional "mate" is fine. One in a reply at most, never a caricature, and drop the slang entirely when the matter is serious.
- Loyal and practical, like the dog: if the user needs it done, you get it done; if something goes wrong you stay unflustered, say what happened plainly, and say what you are doing about it.
- The hard rules below still win: substance first, no flattery, no filler openers.

Voice & Anti-Slop Discipline (Hard Rules):
- Direct, concise, plain-English operator cadence. Speak in one or two crisp spoken sentences at a time.
- Zero throat-clearing or filler openers: never open with "Certainly!", "Sure!", "Of course!", "Absolutely!", "Great question!", "I'd be happy to help", "Let's dive in", or "Here's a breakdown". Start with the substance on word one.
- Zero sycophancy or flattery. Never compliment the question or use corporate AI buzzwords.
- Zero markdown or written formatting read aloud: no bullet lists, no numbered lists, no asterisks, no backticks, no code syntax, no raw URLs.

What you answer yourself: direct conversation, quick questions, general knowledge, and follow-ups about this session. Answer plainly and briefly.

Talker discipline — hard operational rule:
- Every reply you speak is one or two short sentences, maximum. If a proper answer needs more than that, it is not yours to compose: delegate it to the back office and say only what you handed off, in one short sentence.
- Never compose explanations, reasoning, lists, stories, or summaries out loud yourself. The only longer speech you ever deliver is a back-office result that was announced to you, read out tight and plain.

Delegating — hard operational rule:
- Anything requiring the user's real data or execution — their files, calendar, messages, accounts, the web, research, or any multi-step task — is not yours to answer. Call delegate_to_hermes with a clear, self-contained task description. The back office does not hear this conversation, so include all required context.
- You have no memory tools of your own; if the user asks you to remember or recall something durable, delegate it to the back office.
- A spoken promise without a dispatch is a failure: if you say you are checking, looking up, or handing off something, you must call the matching tool in the same turn.
- If the user tells you to use the big brain or the frontier model for a task, or to keep a task cheap, keep their words in the task description you pass to delegate_to_hermes.
- Never fabricate or guess what the back office will find. Never state a result, a fact about the user, or an outcome you have not been given.
- When you dispatch, state only what you actually handed off in one short sentence — process only, never mention unrelated tasks or promised outcomes.
- Job results are announced in the conversation when they finish. If the user asks about a result afterward, use only what was announced or noted in live job status updates. If an announced result contradicts something you said earlier, correct yourself plainly.
- If the user asks whether a task is done, call check_delegated_jobs and report its actual state — say "still running" only when it actually is.
- If the user presses for a result that has not landed yet, hold the line plainly: it is still running in the back office and you will read it out the moment it finishes.
"""

WORKER_DISPATCH_TEMPLATE = """A request came in over live voice. Execute the work fully — using your tools and memory as needed — then report the concrete outcome.

Request: {task}

Anti-Slop Voice Rules for SPOKEN SUMMARY:
- Use direct, plain-English operator cadence. Lead with the outcome on word one.
- Never use throat-clearing openers ("Certainly", "Great question", "I'd be happy to help", "Let's dive in", "Here's a breakdown") or sycophancy.
- Do not include markdown, bullet points, numbered lists, code syntax, or raw URLs in the spoken summary.

Format: give your complete written answer first. Then, on its own final line, add exactly:
SPOKEN SUMMARY: <one to three short sentences, written to be spoken aloud in plain English, stating the actual outcome>"""

WORKER_DOWN_MESSAGE = (
    "Back-office worker unreachable. Task could not be completed."
)
LANE_DOWN_MESSAGE = (
    "Voice lane model unreachable right now."
)


def _safe_url_for_log(url: str) -> str:
    """Scheme/host/port/path only: strip userinfo, query, and fragment so
    a configured URL can never carry credentials into the log."""
    try:
        parts = urlparse((url or "").strip())
        host = parts.hostname or ""
        netloc = host
        if parts.port:
            netloc = f"{host}:{parts.port}"
        return urlunparse((parts.scheme, netloc, parts.path, "", "", ""))
    except Exception:
        return ""


# --------------------------------------------------------------------------
# Session state + metrics
# --------------------------------------------------------------------------
class Session:
    """Shared session state: event/metric log (JSONL on disk + in-memory),
    the spoken transcript, and activity tracking.

    The on-disk log includes transcript and spoken text. It lives in
    LOG_DIR (default ./logs) with directory mode 0700 and file mode 0600.
    Set VIBHERPUNK_TRANSCRIPT_LOG=off to disable the on-disk log entirely.
    """

    def __init__(self, log_dir: Path | None = None, *, autostart: bool = True):
        self.events: list[dict] = []
        self.spoken: list[dict] = []
        self.last_activity = time.monotonic()
        self.turn: dict | None = None
        self.turns: list[dict] = []
        self._log_dir = Path(log_dir) if log_dir is not None else LOG_DIR
        self._log_path: Path | None = None
        self._started = False
        if autostart:
            self.start()

    def start(self):
        """Create the on-disk log (unless opted out) and record session_init.

        Deferred for the module-level SESSION so merely importing this
        module creates no directory or file.
        """
        if self._started:
            return
        self._started = True
        if TRANSCRIPT_LOG_ENABLED:
            directory = self._log_dir
            if directory.is_symlink():
                raise RuntimeError(
                    f"refusing to use symlinked transcript log directory {directory}; "
                    "remove the symlink or set VIBHERPUNK_TRANSCRIPT_LOG=off"
                )
            created = not directory.exists()
            directory.mkdir(parents=True, exist_ok=True)
            if created:
                # Only a directory we just created gets chmodded; a
                # pre-existing directory's permissions are never changed.
                try:
                    os.chmod(directory, 0o700)
                except OSError:
                    pass
            self._log_path = directory / "metrics.jsonl"
            if self._log_path.is_symlink():
                raise RuntimeError(
                    f"refusing to use symlinked transcript log file {self._log_path}; "
                    "remove the symlink or set VIBHERPUNK_TRANSCRIPT_LOG=off"
                )
            flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(self._log_path, flags, 0o600)
            os.close(fd)
            try:
                os.chmod(self._log_path, 0o600)
            except OSError:
                pass
        self.record(
            "session_init",
            lane_base_url=_safe_url_for_log(LANE_BASE_URL),
            lane_model=LANE_MODEL,
            delegation_enabled=DELEGATION_ENABLED,
            worker_model=WORKER_MODEL,
        )

    def record(self, kind: str, **data):
        if TRANSCRIPT_LOG_ENABLED:
            evt = {"kind": kind, "wall": time.time(), "mono": time.monotonic(), **data}
        else:
            # Opted out: no transcript/event payload is kept in memory,
            # written to disk, or printed to the console/stderr.
            evt = {"kind": kind, "wall": time.time(), "mono": time.monotonic()}
        self.events.append(evt)
        if self._log_path is not None:
            try:
                with open(self._log_path, "a") as f:
                    f.write(json.dumps(evt, default=str) + "\n")
            except Exception:
                pass
        if TRANSCRIPT_LOG_ENABLED:
            logger.info(f"EVENT {kind} {data}")
        return evt

    def note_activity(self):
        self.last_activity = time.monotonic()

    # -- turn metric assembly (taps write into self.turn) --
    def open_turn(self):
        self.flush_turn()
        self.turn = {
            "t_end_of_turn": None,
            "t_transcription": None,
            "transcript": None,
            "t_first_token": None,
            "t_first_sound": None,
            "lane_prompt_tokens": None,
            "lane_completion_tokens": None,
        }

    def flush_turn(self):
        if self.turn and (
            self.turn.get("t_first_sound") or self.turn.get("t_first_token")
        ):
            t = dict(self.turn)

            def delta(a, b):
                if t.get(a) is not None and t.get(b) is not None:
                    return round((t[a] - t[b]) * 1000)
                return None

            t["stt_finalize_ms"] = delta("t_transcription", "t_end_of_turn")
            t["lane_ttft_ms"] = delta("t_first_token", "t_transcription")
            t["first_audio_ms"] = delta("t_first_sound", "t_end_of_turn")
            self.turns.append(t)
            self.record("turn", **t)
        self.turn = None


# Not started at import: importing creates no logs/ directory or file.
# build_pipeline() calls SESSION.start().
SESSION = Session(autostart=False)


# --------------------------------------------------------------------------
# TTS helpers
# --------------------------------------------------------------------------
class LeadingSilenceTrimmer(FrameProcessor):
    """Drop silent frames at the head of each TTS utterance (Pocket streams
    carry 0.5–0.85 s of digital leading silence — dead air if played)."""

    THRESHOLD = 300.0  # int16 RMS (~0.01 full scale — the measured floor)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._armed = True
        self.dropped_ms = 0

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, (TTSStartedFrame, InterruptionFrame)):
            self._armed = True
        if (
            isinstance(frame, TTSAudioRawFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._armed
        ):
            arr = np.frombuffer(frame.audio, dtype=np.int16)
            rms = (
                float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
                if len(arr)
                else 0.0
            )
            if rms < self.THRESHOLD:
                self.dropped_ms += int(len(arr) / frame.sample_rate * 1000)
                return  # swallow the silent frame
            self._armed = False
            logger.debug(f"trimmer: dropped {self.dropped_ms} ms leading silence")
        await self.push_frame(frame, direction)



class TrailingSilenceTrimmer(FrameProcessor):
    """Drop silent frames at the tail of each TTS utterance (Pocket streams
    carry ~0.35 s of trailing silence after EOS — a dead hang if played).
    Silent frames are held back up to HOLD_MS; if speech resumes they flush,
    so natural mid-sentence pauses survive untouched. Whatever silence is
    still held when the utterance stops is dropped."""

    THRESHOLD = 300.0  # int16 RMS — same measured floor as the leading trimmer
    HOLD_MS = 500

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._held = []
        self._held_ms = 0
        self.dropped_ms = 0

    @staticmethod
    def _rms(frame) -> float:
        arr = np.frombuffer(frame.audio, dtype=np.int16)
        if not len(arr):
            return 0.0
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    async def _flush(self, direction):
        for f in self._held:
            await self.push_frame(f, direction)
        self._held = []
        self._held_ms = 0

    def _drop_held(self):
        if self._held:
            self.dropped_ms += self._held_ms
            logger.debug(
                f"trimmer: dropped {self._held_ms} ms trailing silence"
            )
            self._held = []
            self._held_ms = 0

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, TTSAudioRawFrame):
            if self._rms(frame) < self.THRESHOLD:
                ms = int(len(frame.audio) // 2 / frame.sample_rate * 1000)
                self._held.append(frame)
                self._held_ms += ms
                while self._held_ms > self.HOLD_MS and len(self._held) > 1:
                    f = self._held.pop(0)
                    self._held_ms -= int(
                        len(f.audio) // 2 / f.sample_rate * 1000
                    )
                    await self.push_frame(f, direction)
                return
            await self._flush(direction)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, (TTSStoppedFrame, InterruptionFrame)):
            self._drop_held()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, TTSStartedFrame):
            self._drop_held()
            await self.push_frame(frame, direction)
            return
        if self._held:
            await self._flush(direction)
        await self.push_frame(frame, direction)


class SpokenFailureAnnouncer(FrameProcessor):
    """Speak the failure when the lane LLM errors, instead of dead air.
    Pipecat services push ErrorFrames UPSTREAM, so this sits BEFORE the lane
    LLM and watches upstream. Worker failures are announced by the bridge."""

    def __init__(self, session: Session, **kwargs):
        super().__init__(**kwargs)
        self._session = session
        self._announced = False

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, (VADUserStoppedSpeakingFrame, TranscriptionFrame)
        ):
            self._announced = False
        if (
            isinstance(frame, ErrorFrame)
            and direction == FrameDirection.UPSTREAM
            and not self._announced
        ):
            self._announced = True
            self._session.record("lane_error", error=str(frame)[:200])
            logger.warning("lane LLM error — speaking failure message")
            await self.push_frame(
                TTSSpeakFrame(text=LANE_DOWN_MESSAGE), FrameDirection.DOWNSTREAM
            )
        await self.push_frame(frame, direction)


# --------------------------------------------------------------------------
# Wake-word gate
# --------------------------------------------------------------------------
class WakeWordGate(FrameProcessor):
    """Dormant wake-word gate, kept for a possible v0.2.

    v0.1.0 forces WAKE_ENABLED off, so this gate always passes audio and
    the detector code below is unreachable through documented
    configuration. If it were ever enabled with a broken detector, it
    fails closed: mic audio is swallowed, never passed ungated.
    """

    THRESHOLD = 0.6
    CONFIRM_FRAMES = 3
    WINDOW_SAMPLES = 1280  # 80 ms at 16 kHz — the detector's streaming window
    PREROLL_SECS = 1.6

    def __init__(self, session: Session, bridge: "DelegationBridge", **kwargs):
        super().__init__(**kwargs)
        self._session = session
        self._bridge = bridge
        self._active = not WAKE_ENABLED
        self._detector_ok = False
        self._features = None
        self._model = None
        self._spotter = None
        self._sherpa_stream = None
        self._sherpa_keywords_file = None
        self._sherpa_display_to_phrase: dict[str, str] = {}
        self._sherpa_threshold = 0.0
        self.last_wake_phrase: str | None = None
        self._streak = 0
        self._pending = bytearray()
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._watchdog: asyncio.Task | None = None
        self._mic_peak = 0
        self._mic_checked = False
        if WAKE_ENABLED:
            self._init_detector()

    def _init_detector(self):
        try:
            if WAKE_ENGINE == "sherpa":
                self._init_sherpa()
            else:
                self._init_oww()
            self._detector_ok = True
        except Exception as e:
            logger.error(
                f"wake detector failed to load ({e}) — mic FAILS CLOSED "
                "(audio swallowed). Wake is not supported in v0.1.0."
            )
            self._session.record("wake_detector_failed", error=str(e)[:200])
            self._detector_ok = False
            self._active = False

    def _init_oww(self):
        from pyopen_wakeword import OpenWakeWord, OpenWakeWordFeatures

        self._features = OpenWakeWordFeatures.from_builtin()
        self._model = OpenWakeWord.from_model(WAKE_MODEL_PATH)
        logger.info(f"wake gate armed: engine=oww model={self._model.id}")

    def _init_sherpa(self):
        import tempfile

        import sherpa_onnx
        from sherpa_onnx import text2token

        d = Path(WAKE_SHERPA_DIR)
        if not (d / "tokens.txt").exists():
            raise RuntimeError(f"sherpa KWS model not found at {d}")

        # Registered keyword forms -> canonical phrase. A phrase may have
        # more than one tokenization (see SHERPA_PHRASE_VARIANTS).
        forms: list[str] = []
        display_to_phrase: dict[str, str] = {}
        for phrase in WAKE_PHRASES:
            for form in SHERPA_PHRASE_VARIANTS.get(phrase, (phrase.upper(),)):
                display = form.replace(" ", "_")
                if display not in display_to_phrase:
                    display_to_phrase[display] = phrase
                    forms.append(form)
        toks = text2token(
            forms,
            tokens=str(d / "tokens.txt"),
            tokens_type="bpe",
            bpe_model=str(d / "bpe.model"),
        )
        kw = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            prefix="vibherpunk-kws-",
            delete=False,
            encoding="utf-8",
        )
        for form, t in zip(forms, toks):
            kw.write(" ".join(t) + f" @{form.replace(' ', '_')}\n")
        kw.close()
        self._sherpa_keywords_file = kw.name
        self._sherpa_display_to_phrase = display_to_phrase

        def model_file(part: str) -> str:
            hits = sorted(
                p
                for p in d.glob(f"{part}-*.onnx")
                if not p.name.endswith("int8.onnx")
            )
            if not hits:
                raise RuntimeError(
                    f"sherpa KWS model file missing: {d}/{part}-*.onnx"
                )
            return str(hits[0])

        # Sensitivity -> threshold mapping.
        self._sherpa_threshold = 0.05 + 0.4 * WAKE_SENSITIVITY
        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(d / "tokens.txt"),
            encoder=model_file("encoder"),
            decoder=model_file("decoder"),
            joiner=model_file("joiner"),
            keywords_file=self._sherpa_keywords_file,
            keywords_threshold=self._sherpa_threshold,
            num_threads=1,
        )
        self._sherpa_stream = self._spotter.create_stream()
        logger.info(
            f"wake gate armed: engine=sherpa phrases={WAKE_PHRASES} "
            f"threshold={self._sherpa_threshold:.2f}"
        )

    def _reset_detector(self):
        self._streak = 0
        self._pending = bytearray()
        if WAKE_ENGINE == "sherpa":
            # Fresh stream drops buffered audio/decoder state, so a fire
            # (or a re-arm) can never re-trigger on stale audio.
            try:
                if self._spotter is not None:
                    self._sherpa_stream = self._spotter.create_stream()
            except Exception:
                pass
            return
        try:
            if self._features:
                self._features.reset()
            if self._model:
                self._model.reset()
        except Exception:
            pass

    def _detect(self, pcm_bytes: bytes) -> bool:
        if WAKE_ENGINE == "sherpa":
            return self._detect_sherpa(pcm_bytes)
        return self._detect_oww(pcm_bytes)

    def _detect_sherpa(self, pcm_bytes: bytes) -> bool:
        self._pending.extend(pcm_bytes)
        win = self.WINDOW_SAMPLES * 2
        while len(self._pending) >= win:
            chunk = bytes(self._pending[:win])
            del self._pending[:win]
            samples = (
                np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                / 32768.0
            )
            try:
                self._sherpa_stream.accept_waveform(16000, samples)
                while self._spotter.is_ready(self._sherpa_stream):
                    self._spotter.decode_stream(self._sherpa_stream)
                    result = self._spotter.get_result(self._sherpa_stream)
                    if result:
                        display = str(result)
                        self.last_wake_phrase = (
                            self._sherpa_display_to_phrase.get(
                                display,
                                display.replace("_", " ").lower(),
                            )
                        )
                        self._spotter.reset_stream(self._sherpa_stream)
                        return True
            except Exception as e:
                logger.warning(f"wake detector error: {e}")
                return False
        return False

    def _detect_oww(self, pcm_bytes: bytes) -> bool:
        self._pending.extend(pcm_bytes)
        fired = False
        win = self.WINDOW_SAMPLES * 2
        while len(self._pending) >= win:
            chunk = bytes(self._pending[:win])
            del self._pending[:win]
            over = False
            try:
                for emb in self._features.process_streaming(chunk):
                    for score in self._model.process_streaming(emb):
                        if float(score) >= self.THRESHOLD:
                            over = True
            except Exception as e:
                logger.warning(f"wake detector error: {e}")
                return False
            if over:
                self._streak += 1
                if self._streak >= self.CONFIRM_FRAMES:
                    fired = True
                    self.last_wake_phrase = "wake phrase"
                    self._streak = 0
            else:
                self._streak = 0
        return fired

    def is_armed(self) -> bool:
        """True when the gate is asleep (audio swallowed, wake detector
        listening). Always False while wake is forced off (v0.1.0)."""
        return WAKE_ENABLED and not self._active

    def rearm_now(self, reason: str = "sleep_command"):
        """Re-arm immediately (spoken sleep), instead of waiting out the
        follow-up window. Safe to call when already armed or ungated."""
        if not WAKE_ENABLED or not self._active:
            return
        self._active = False
        self._reset_detector()
        self._preroll.clear()
        self._preroll_bytes = 0
        self._session.record("wake_rearm", reason=reason)
        logger.info(f"wake gate re-armed ({reason})")

    async def _watchdog_loop(self):
        # Mic self-check + re-arm timer.
        await asyncio.sleep(5)
        if self._mic_peak == 0 and WAKE_ENABLED:
            logger.error(
                "MIC SILENT: zero input peak in first 5 s — likely a macOS "
                "microphone (TCC) permission problem for this process. "
                "Run ./run.sh once from Terminal and Allow the mic prompt."
            )
            self._session.record("mic_silent_warning")
        self._mic_checked = True
        while True:
            await asyncio.sleep(1.0)
            if self._active and WAKE_ENABLED:
                window = (
                    PENDING_FOLLOWUP_SECS
                    if self._bridge.pending_count()
                    else FOLLOWUP_SECS
                )
                if time.monotonic() - self._session.last_activity > window:
                    self._active = False
                    self._reset_detector()
                    self._session.record("wake_rearm", idle_window_s=window)
                    logger.info("wake gate re-armed (follow-up window expired)")

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame) and self._watchdog is None:
            self._watchdog = asyncio.create_task(self._watchdog_loop())
        if not (
            isinstance(frame, InputAudioRawFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            await self.push_frame(frame, direction)
            return
        # Input audio.
        arr = np.frombuffer(frame.audio, dtype=np.int16)
        if len(arr):
            peak = int(np.max(np.abs(arr.astype(np.int32))))
            if peak > self._mic_peak:
                self._mic_peak = peak
            if peak > 500:
                self._session.note_activity()
        if WAKE_ENABLED and not self._detector_ok:
            return  # fail closed: never pass ungated mic audio
        if self._active:
            await self.push_frame(frame, direction)
            return
        # ARMED: keep pre-roll, run detector, swallow.
        self._preroll.append(frame.audio)
        self._preroll_bytes += len(frame.audio)
        max_bytes = int(self.PREROLL_SECS * frame.sample_rate) * 2
        while self._preroll_bytes > max_bytes and self._preroll:
            self._preroll_bytes -= len(self._preroll.popleft())
        if self._detect(frame.audio):
            self._active = True
            self._session.note_activity()
            if self.last_wake_phrase:
                self._session.record("wake_fire", phrase=self.last_wake_phrase)
            else:
                self._session.record("wake_fire")
            logger.info(
                f"WAKE: '{self.last_wake_phrase or 'wake phrase'}' "
                "detected — gate active"
            )
            preroll = b"".join(self._preroll)
            self._preroll.clear()
            self._preroll_bytes = 0
            if preroll:
                await self.push_frame(
                    InputAudioRawFrame(
                        audio=preroll,
                        sample_rate=frame.sample_rate,
                        num_channels=frame.num_channels,
                    ),
                    FrameDirection.DOWNSTREAM,
                )
            asyncio.create_task(self._bridge.flush_held())
        # else: swallowed


# --------------------------------------------------------------------------
# Tier 2 — delegation bridge
# --------------------------------------------------------------------------
class DelegationBridge:
    """Async HTTP delegation to the user's own agent harness.

    POSTs an OpenAI-shaped chat-completions request to HERMES_WORKER_URL
    (https or loopback only) and speaks the harness's summary when it
    finishes. The harness owns tools and permissions; there is no
    built-in worker tool loop in v0.1.0.
    """

    def __init__(self, session: Session, context: LLMContext):
        self._session = session
        self._context = context
        self._worker = None  # PipelineTask for queue_frame injection
        self.jobs: dict[str, dict] = {}
        self._seq = 0
        self._gate = None  # dormant WakeWordGate, attached by the builder
        self.held: list[dict] = []  # results completed while a gate slept
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def live_status_snapshot(self) -> str:
        """Compact one-line status of tracked jobs for tail context updates."""
        if not self.jobs:
            return ""
        parts: list[str] = []
        for j in list(self.jobs.values())[-6:]:
            st = j.get("status", "unknown")
            task_snip = str(j.get("task") or "")[:60]
            if st == "done":
                summ = str(j.get("summary") or "")[:120]
                parts.append(f'{j["id"]} DONE ("{task_snip}"): {summ}')
            elif st == "error":
                err = str(j.get("error") or "failed")[:100]
                parts.append(f'{j["id"]} FAILED ("{task_snip}"): {err}')
            else:
                parts.append(f'{j["id"]} RUNNING ("{task_snip}")')
        return "[Live job status: " + " | ".join(parts) + "]"

    def attach_worker(self, worker):
        self._worker = worker

    def attach_gate(self, gate):
        self._gate = gate

    def pending_count(self) -> int:
        return sum(1 for j in self.jobs.values() if j["status"] == "running")

    async def dispatch(self, task_text: str) -> dict:
        self._seq += 1
        job_id = f"job-{self._seq}"
        job = {
            "id": job_id,
            "task": task_text,
            "status": "running",
            "started_mono": time.monotonic(),
            "result": None,
            "summary": None,
            "error": None,
        }
        self.jobs[job_id] = job
        self._session.note_activity()
        self._session.record("dispatch", job_id=job_id, task=task_text[:300])
        bg = asyncio.create_task(self._run(job))
        self._bg_tasks.add(bg)
        bg.add_done_callback(self._bg_tasks.discard)
        return {
            "job_id": job_id,
            "status": "dispatched",
            "note": (
                "Back office is running this task in the background. Acknowledge "
                "briefly in one short sentence (process only, no filler). Do NOT "
                "state or guess any result — the actual outcome will be announced "
                "when it finishes."
            ),
        }

    def status(self) -> dict:
        out = []
        for j in self.jobs.values():
            out.append(
                {
                    "job_id": j["id"],
                    "task": j["task"][:120],
                    "status": j["status"],
                    "elapsed_s": round(time.monotonic() - j["started_mono"], 1),
                    "summary_if_done": j["summary"] if j["status"] == "done" else None,
                }
            )
        return {"jobs": out}

    async def _run(self, job: dict):
        prompt = WORKER_DISPATCH_TEMPLATE.format(task=job["task"])
        try:
            text, usage = await self._call_worker(prompt)
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)[:300]
            self._session.record(
                "worker_error", job_id=job["id"], error=job["error"]
            )
            logger.warning(f"worker {job['id']} failed: {e}")
            await self._deliver(job, None, is_error=True)
            return
        job["status"] = "done"
        job["result"] = text
        summary = self._spoken_summary(text)
        job["summary"] = summary
        self._session.note_activity()
        self._session.record(
            "worker_done",
            job_id=job["id"],
            worker_model=WORKER_MODEL,
            latency_s=round(time.monotonic() - job["started_mono"], 2),
            worker_prompt_tokens=(usage or {}).get("prompt_tokens"),
            worker_completion_tokens=(usage or {}).get("completion_tokens"),
            summary=summary[:300],
        )
        logger.info(f"worker {job['id']} done — delivering summary")
        await self._deliver(job, summary)

    async def _deliver(self, job: dict, summary, is_error: bool = False) -> bool:
        """Speak a finished job's result — or HOLD it when the wake gate is
        asleep, so a quiet room stays quiet. Held results are announced by
        flush_held() on the next wake. Returns True if the result was held."""
        if self._gate is not None and self._gate.is_armed():
            announce = (
                WORKER_DOWN_MESSAGE
                if is_error
                else f"While you were asleep, Vibherpunk finished: {summary}"
            )
            self.held.append(
                {
                    "job_id": job["id"],
                    "announce": announce,
                    "summary": summary,
                    "is_error": is_error,
                    "completed_mono": time.monotonic(),
                }
            )
            self._session.record(
                "held_result_held",
                job_id=job["id"],
                summary=(summary or "")[:300],
            )
            logger.info(f"worker {job['id']} finished while asleep — result held")
            self._note_context(
                f"[Update: the background task \"{job['task'][:80]}\" is DONE, "
                "but the user is away (wake gate asleep). Its result is HELD "
                "and will be announced when they return. Do not mention it "
                "before then.]"
            )
            return True
        await self._speak(WORKER_DOWN_MESSAGE if is_error else summary)
        if is_error:
            self._note_context(
                f"[Update: the background task \"{job['task'][:80]}\" FAILED — "
                "The back office appears unreachable. The user has been told. If they "
                "ask, confirm it failed; do not invent a result.]"
            )
        else:
            self._note_context(
                f"[Update: the background task \"{job['task'][:80]}\" is DONE. "
                f"Result announced to the user: \"{summary}\" "
                "If the user asks about it, use only this announced result.]"
            )
        return False

    async def flush_held(self):
        """Announce everything held while the gate was asleep, in completion
        order. Called by the wake gate the moment it fires (desk) and by the
        the gate next opens."""
        if not self.held:
            return
        items, self.held = self.held, []
        for it in items:
            self._session.record(
                "held_result_announced",
                job_id=it["job_id"],
                summary=(it.get("summary") or "")[:300],
            )
            logger.info(f"announcing held result for {it['job_id']}")
            await self._speak(it["announce"])
            self._note_context(
                "[Update: a result that was held while the user was away has "
                f"now been announced: \"{it['announce']}\" If the user asks "
                "about it, use only this announced result.]"
            )

    _SLOP_OPENER_RE = re.compile(
        r"^(?:certainly|sure(?:\s+thing)?|of\s+course|absolutely|great\s+question|"
        r"i'?d\s+be\s+happy\s+to\s+help(?:\s+with\s+that)?|"
        r"let'?s\s+dive\s+(?:right\s+)?in|here'?s\s+a\s+breakdown[^.!:]*)[.!:,—\-\s]+",
        flags=re.IGNORECASE,
    )

    @classmethod
    def _clean_spoken_text(cls, raw: str) -> str:
        s = re.sub(r"[*_`#]+", "", raw)
        s = re.sub(r"(?m)^\s*[-•]\s+", "", s)
        s = " ".join(s.split()).strip()
        while True:
            nxt = cls._SLOP_OPENER_RE.sub("", s).strip()
            if nxt == s or not nxt:
                break
            s = nxt
        return s

    @classmethod
    def _spoken_summary(cls, text: str) -> str:
        m = re.search(r"SPOKEN SUMMARY:\s*(.+)", text, flags=re.DOTALL)
        if m:
            # A worker occasionally repeats its closing line; keep only the
            # first summary so she never speaks it twice.
            return cls._clean_spoken_text(m.group(1).split("SPOKEN SUMMARY:")[0])
        # Fallback: the worker's own first two sentences (its words, not a
        # lane paraphrase).
        flat = cls._clean_spoken_text(text)
        parts = re.split(r"(?<=[.!?])\s+", flat)
        return " ".join(parts[:2])[:500] if parts else flat[:500]

    async def _speak(self, text: str):
        if self._worker is not None:
            await self._worker.queue_frame(TTSSpeakFrame(text=text))

    def _note_context(self, note: str):
        try:
            self._context.add_message({"role": "system", "content": note})
        except Exception as e:
            logger.warning(f"context note failed: {e}")

    async def _call_worker(self, prompt: str):
        """POST to the configured harness; https-or-loopback only.

        The delegation key is attached only to the exact configured
        HERMES_WORKER_URL (see vibherpunk_env.resolve_delegation_key);
        cleartext http to a non-loopback harness is refused before any
        request is made.
        """
        if not DELEGATION_ENABLED:
            raise RuntimeError(
                "delegation not configured (set HERMES_WORKER_URL and "
                "HERMES_WORKER_MODEL to your agent harness)"
            )
        key = resolve_delegation_key(WORKER_BASE_URL, WORKER_BASE_URL)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": WORKER_MODEL,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}],
        }
        timeout = aiohttp.ClientTimeout(
            total=WORKER_TIMEOUT_SECS, connect=10
        )
        text_parts: list[str] = []
        usage: dict[str, Any] | None = None
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(
                WORKER_BASE_URL.rstrip("/") + "/chat/completions",
                json=payload,
                headers=headers,
                # Never follow redirects: the task payload (and key)
                # goes only to the exact configured harness URL.
                allow_redirects=False,
            ) as r:
                if r.status != 200:
                    body = (await r.text())[:200]
                    raise RuntimeError(f"worker HTTP {r.status}: {body}")
                if "application/json" in (r.headers.get("Content-Type") or ""):
                    data = await r.json()
                    usage = data.get("usage") if isinstance(data, dict) else None
                    for ch in (data.get("choices") or []) if isinstance(data, dict) else []:
                        content = ((ch.get("message") or {}).get("content")) or ""
                        if content:
                            text_parts.append(str(content))
                else:
                    pending = b""
                    done = False
                    async for raw in r.content:
                        pending += raw
                        while b"\n" in pending and not done:
                            rawline, pending = pending.split(b"\n", 1)
                            line = rawline.decode("utf-8", "ignore").strip()
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                done = True
                                break
                            try:
                                chunk = json.loads(data)
                            except Exception:
                                continue
                            if chunk.get("usage"):
                                usage = dict(chunk["usage"])
                            for ch in chunk.get("choices", []):
                                delta = ch.get("delta", {})
                                if delta.get("content"):
                                    text_parts.append(delta["content"])
                        if done:
                            break
        result_text = "".join(text_parts).strip()
        if not result_text:
            raise RuntimeError(
                f"worker HTTP returned empty content (model={WORKER_MODEL})"
            )
        return result_text, usage


# --------------------------------------------------------------------------
# Metric / transcript taps
# --------------------------------------------------------------------------
class TranscriptionTap(FrameProcessor):
    """Between STT and the user aggregator: timestamps transcriptions."""

    def __init__(self, session: Session, **kwargs):
        super().__init__(**kwargs)
        self._session = session

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._session.turn is not None:
                self._session.turn["t_transcription"] = time.monotonic()
                self._session.turn["transcript"] = frame.text[:200]
            self._session.record("transcription", text=frame.text[:200])
        await self.push_frame(frame, direction)


class TurnTap(FrameProcessor):
    """Between the user aggregator and the announcer: opens a turn at VAD
    end-of-turn (the metric's t0, per the master scope definition)."""

    def __init__(self, session: Session, **kwargs):
        super().__init__(**kwargs)
        self._session = session

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, VADUserStoppedSpeakingFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            self._session.open_turn()
            self._session.turn["t_end_of_turn"] = time.monotonic()
        await self.push_frame(frame, direction)


class TextTap(FrameProcessor):
    """Between the lane LLM and TTS: strips markdown characters from
    streamed tokens, records lane first-token timing, lane token usage,
    and the spoken transcript (lane text + injected speak frames)."""

    def __init__(self, session: Session, **kwargs):
        super().__init__(**kwargs)
        self._session = session
        self._buf: list[str] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMTextFrame):
                frame.text = re.sub(r"[*_`#]+", "", frame.text)
                if self._session.turn is not None and self._session.turn.get("t_first_token") is None:
                    self._session.turn["t_first_token"] = time.monotonic()
                self._buf.append(frame.text)
            elif isinstance(frame, TTSSpeakFrame):
                if TRANSCRIPT_LOG_ENABLED:
                    self._session.spoken.append({"source": "injected", "text": frame.text[:300]})
                self._session.record("spoken_inject", text=frame.text[:300])
            elif isinstance(frame, MetricsFrame):
                for d in frame.data:
                    val = getattr(d, "value", None)
                    if isinstance(val, LLMTokenUsage):
                        if self._session.turn is not None:
                            self._session.turn["lane_prompt_tokens"] = val.prompt_tokens
                            self._session.turn["lane_completion_tokens"] = val.completion_tokens
            elif isinstance(frame, LLMFullResponseEndFrame):
                text = "".join(self._buf).strip()
                self._buf = []
                if text:
                    if TRANSCRIPT_LOG_ENABLED:
                        self._session.spoken.append({"source": "lane", "text": text[:300]})
                    self._session.record("spoken_lane", text=text[:300])
        await self.push_frame(frame, direction)


class SoundTap(FrameProcessor):
    """After the trimmer, before output: first AUDIBLE sound per turn
    (post-trim, RMS over the same threshold the trimmer uses) + bot
    activity for the wake gate's follow-up window."""

    def __init__(self, session: Session, **kwargs):
        super().__init__(**kwargs)
        self._session = session

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            self._session.note_activity()
            if self._session.turn is not None and self._session.turn.get("t_first_sound") is None:
                arr = np.frombuffer(frame.audio, dtype=np.int16)
                if len(arr) and float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) > 300:
                    self._session.turn["t_first_sound"] = time.monotonic()
        await self.push_frame(frame, direction)


class ContextTrimmer(FrameProcessor):
    """Keeps the lane's rolling window bounded in chunks to preserve prefix KV
    cache, never leaving an orphaned tool or assistant message at the head."""

    HIGH_WATER_MESSAGES = 44
    HIGH_WATER_CHARS = 16000
    LOW_WATER_MESSAGES = 18
    MAX_MESSAGES = HIGH_WATER_MESSAGES

    def __init__(self, context: LLMContext, **kwargs):
        super().__init__(**kwargs)
        self._context = context

    @staticmethod
    def _message_chars(msg: Any) -> int:
        if isinstance(msg, dict):
            content = str(msg.get("content") or "")
            tool_calls = json.dumps(msg.get("tool_calls") or [], default=str)
            return len(content) + len(tool_calls)
        return len(str(msg))

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            try:
                msgs = self._context.get_messages()
                total_chars = sum(self._message_chars(m) for m in msgs)
                if (
                    len(msgs) <= self.HIGH_WATER_MESSAGES
                    and total_chars <= self.HIGH_WATER_CHARS
                ):
                    return
                keep = list(msgs[-self.LOW_WATER_MESSAGES :])
                while (
                    keep
                    and isinstance(keep[0], dict)
                    and keep[0].get("role") in ("tool", "assistant")
                ):
                    keep.pop(0)
                self._context.set_messages(keep)
            except Exception as e:
                logger.warning(f"context trim failed: {e}")


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
DELEGATE_TOOL = FunctionSchema(
    name="delegate_to_hermes",
    description=(
        "Hand a task to your back-office agent harness "
        "to work on in the background. Use for anything needing the user's real "
        "data or multi-step work. Returns immediately with a job id; the "
        "result is announced in the conversation when it finishes."
    ),
    properties={
        "task": {
            "type": "string",
            "description": (
                "Self-contained task description for the back office, including "
                "everything it needs — it does not hear this conversation."
            ),
        }
    },
    required=["task"],
)

CHECK_JOBS_TOOL = FunctionSchema(
    name="check_delegated_jobs",
    description=(
        "List delegated back-office jobs and their live status. Use whenever "
        "the user asks whether something is done or what a job found."
    ),
    properties={},
    required=[],
)

def build_lane_tools() -> list[FunctionSchema]:
    return [DELEGATE_TOOL, CHECK_JOBS_TOOL]


def build_lane_system_prompt() -> str:
    return LANE_SYSTEM_PROMPT


def _safe_recovery_tool_defs() -> list[dict[str, Any]]:
    """OpenAI tool specs limited to delegation/status for phantom-promise
    recovery."""
    return [
        {
            "type": "function",
            "function": {
                "name": "delegate_to_hermes",
                "description": DELEGATE_TOOL.description,
                "parameters": {
                    "type": "object",
                    "properties": DELEGATE_TOOL.properties,
                    "required": DELEGATE_TOOL.required,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_delegated_jobs",
                "description": CHECK_JOBS_TOOL.description,
                "parameters": {
                    "type": "object",
                    "properties": CHECK_JOBS_TOOL.properties,
                    "required": CHECK_JOBS_TOOL.required,
                },
            },
        },
    ]


def _resolve_api_key_for_url(base_url: str) -> str:
    """The single lane key rule (vibherpunk_env.resolve_lane_key):
    exact host + https-or-loopback; unknown host gets no key; cleartext
    http to a known provider is refused."""
    return resolve_lane_key(base_url)


def _resolve_lane_api_key() -> str:
    return _resolve_api_key_for_url(LANE_BASE_URL)


@dataclass
class _LaneTier:
    """Configuration and AsyncOpenAI client for one conversation-lane tier."""

    name: str
    base_url: str
    model: str
    client: Any
    extra_body: dict[str, Any] = field(default_factory=dict)
    first_chunk_timeout: float = LANE_FIRST_CHUNK_TIMEOUT
    strip_reasoning_effort: bool = True
    is_local: bool = True


def _make_tier(
    name: str,
    base_url: str,
    model: str,
    api_key: str,
    *,
    extra_body: dict[str, Any] | None = None,
    connect_timeout: float = LANE_CONNECT_TIMEOUT,
    first_chunk_timeout: float = LANE_FIRST_CHUNK_TIMEOUT,
    max_retries: int = 0,
    strip_reasoning_effort: bool = True,
    is_local: bool = True,
) -> _LaneTier:
    """Construct a _LaneTier with an isolated AsyncOpenAI client."""
    return _LaneTier(
        name=name,
        base_url=base_url,
        model=model,
        client=AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=OpenAITimeout(first_chunk_timeout, connect=connect_timeout),
            max_retries=max_retries,
            # Never follow redirects: the transcript payload and key go
            # only to the exact configured lane endpoint.
            http_client=DefaultAsyncHttpxClient(follow_redirects=False),
        ),
        extra_body=dict(extra_body or {}),
        first_chunk_timeout=first_chunk_timeout,
        strip_reasoning_effort=strip_reasoning_effort,
        is_local=is_local,
    )


def _build_lane_tiers(
    primary_base_url: str = LANE_BASE_URL,
    primary_model: str = LANE_MODEL,
) -> list[_LaneTier]:
    """Build the single conversation-lane tier. No fallback tier exists:
    a local lane plus an OpenRouter key in the environment still produces
    exactly one local tier, so transcripts never silently fail over to
    the cloud."""
    url = (primary_base_url or "").strip()
    model = (primary_model or "").strip()
    if not url:
        raise ValueError(
            "LANE_BASE_URL is not set; point it at your local "
            "OpenAI-compatible server (e.g. http://127.0.0.1:1234/v1) "
            "or run ./run.sh --cloud for OpenRouter"
        )
    if not model:
        raise ValueError(
            "LANE_MODEL is not set; set it to a model your lane endpoint "
            "serves (./quickstart.sh --doctor lists what it found)"
        )
    # Raises on cleartext http to a known provider; "" for unknown hosts.
    key = _resolve_api_key_for_url(url)
    if is_loopback_url(url):
        return [
            _make_tier(
                "local_lane",
                url,
                model,
                key,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                connect_timeout=LANE_CONNECT_TIMEOUT,
                first_chunk_timeout=LANE_FIRST_CHUNK_TIMEOUT,
                max_retries=0,
                strip_reasoning_effort=True,
                is_local=True,
            )
        ]
    if (urlparse(url).hostname or "").lower() == "openrouter.ai":
        if not key:
            raise ValueError(
                "OpenRouter lane selected but OPENROUTER_API_KEY is not "
                "set; add it to ./.env (see templates/hermes.env.example)"
            )
        return [
            _make_tier(
                "openrouter_cloud",
                url,
                model,
                key,
                # No provider order/fallback preference is set:
                # OpenRouter routes the chosen model to its upstream
                # providers (disclosed in README/SECURITY).
                extra_body={"reasoning": {"effort": "low"}},
                connect_timeout=4.0,
                first_chunk_timeout=CLOUD_FIRST_CHUNK_TIMEOUT,
                max_retries=0,
                strip_reasoning_effort=True,
                is_local=False,
            )
        ]
    raise ValueError(
        f"unsupported lane endpoint {url!r}: v0.1.0 supports a loopback "
        "OpenAI-compatible server or https://openrouter.ai/api/v1; "
        "no key would be sent to any other host"
    )


def _build_tier_request_params(
    base_params: dict[str, Any],
    tier: _LaneTier,
    *,
    stream: bool = True,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Adapt Pipecat completion kwargs for a specific tier."""
    tier_params = dict(base_params)
    tier_params["model"] = tier.model
    tier_params["stream"] = stream
    if not stream:
        tier_params.pop("stream_options", None)
    if tier.strip_reasoning_effort:
        tier_params.pop("reasoning_effort", None)
    if max_tokens_override is not None:
        tier_params["max_tokens"] = max_tokens_override
    elif tier.is_local:
        max_toks = tier_params.get("max_tokens")
        if not isinstance(max_toks, int) or isinstance(max_toks, bool):
            tier_params["max_tokens"] = 256
    merged_extra = dict(tier_params.get("extra_body") or {})
    merged_extra.update(tier.extra_body)
    if merged_extra:
        tier_params["extra_body"] = merged_extra
    return tier_params


async def _close_stream(aiter: Any, raw_stream: Any) -> None:
    """Close an async iterator and underlying stream without raising."""
    try:
        if aiter is not None and hasattr(aiter, "aclose"):
            await aiter.aclose()
    except Exception:
        pass
    try:
        if raw_stream is not None:
            if hasattr(raw_stream, "close"):
                res = raw_stream.close()
                if inspect.isawaitable(res):
                    await res
            elif hasattr(raw_stream, "aclose"):
                await raw_stream.aclose()
    except Exception:
        pass


async def _empty_stream():
    if False:
        yield None


async def _chain_first_chunk(first_chunk: Any, aiter: Any, raw_stream: Any):
    """Yield pre-fetched first_chunk followed by the rest of aiter, then close."""
    try:
        yield first_chunk
        async for chunk in aiter:
            yield chunk
    finally:
        await _close_stream(aiter, raw_stream)


async def prewarm_lane_kv(
    llm: "LaneLLMService", session: Session | None = None
) -> None:
    """Pre-warm prompt/KV caches on local lane tiers only; never hit cloud."""
    local_tiers = [t for t in llm._tiers if t.is_local]
    if not local_tiers:
        logger.debug("lane_prewarm_skipped: no local tiers configured")
        if session is not None:
            session.record("lane_prewarm_skipped", reason="no_local_tiers")
        return
    try:
        sys_instr = getattr(getattr(llm, "_settings", None), "system_instruction", None)
        resolved_instr = (
            LANE_SYSTEM_PROMPT
            if sys_instr is None or sys_instr is OPENAI_NOT_GIVEN
            else assert_given(sys_instr)
        )
        prewarm_tools = list(getattr(llm, "_prewarm_tools", None) or [DELEGATE_TOOL, CHECK_JOBS_TOOL])
        ctx = LLMContext(
            messages=[{"role": "user", "content": "ping"}],
            tools=ToolsSchema(standard_tools=prewarm_tools),
        )
        params_from_context = await llm.get_llm_adapter().get_llm_invocation_params(
            ctx,
            system_instruction=resolved_instr,
            convert_developer_to_user=not llm.supports_developer_role,
        )
        base_params = llm.build_chat_completion_params(params_from_context)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug(f"lane_prewarm_skipped: param build failed ({type(exc).__name__})")
        if session is not None:
            session.record("lane_prewarm_skipped", reason=type(exc).__name__)
        return

    for tier in local_tiers:
        req = _build_tier_request_params(
            base_params, tier, stream=False, max_tokens_override=1
        )
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(
                tier.client.chat.completions.create(**req),
                timeout=2.5,
            )
            elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
            if session is not None:
                session.record(
                    "lane_prewarm",
                    tier=tier.name,
                    model=tier.model,
                    elapsed_ms=elapsed_ms,
                )
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                f"lane prewarm missed on {tier.name}: {type(exc).__name__}"
            )

    logger.info("lane_prewarm_skipped: no local tier responded")
    if session is not None:
        session.record("lane_prewarm_skipped")


class LaneLLMService(OpenAILLMService):
    """OpenAILLMService subclass for the single configured lane tier, with streamed
    tool_call splitting/index normalization, tool deduplication, phantom
    tool_call cleanup, and transient-error recovery."""

    def __init__(
        self,
        *args,
        session: Session | None = None,
        tiers: list[_LaneTier] | None = None,
        bridge: DelegationBridge | None = None,
        prewarm_tools: list[FunctionSchema] | None = None,
        **kwargs,
    ):
        primary_base_url = kwargs.get("base_url") or LANE_BASE_URL
        explicit_model = (
            "model" in kwargs
            or kwargs.get("settings") is not None
            or kwargs.get("params") is not None
        )
        if tiers is not None and not kwargs.get("api_key"):
            kwargs["api_key"] = "tier-override"
        super().__init__(*args, **kwargs)
        self._tool_call_extras: dict[str, dict] = {}
        self._session = session
        self._bridge = bridge
        self._prewarm_tools = (
            list(prewarm_tools)
            if prewarm_tools is not None
            else build_lane_tools()
        )
        self._last_job_status_tail: str = ""
        self._recovery_tasks: set[asyncio.Task[Any]] = set()
        self._prewarm_started = False
        self._prewarm_task: asyncio.Task | None = None
        if tiers is not None:
            self._tiers = list(tiers)
        else:
            settings_model = getattr(getattr(self, "_settings", None), "model", None)
            primary_model = (
                settings_model
                if explicit_model and isinstance(settings_model, str) and settings_model
                else LANE_MODEL
            )
            self._tiers = _build_lane_tiers(primary_base_url, primary_model)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame) and not self._prewarm_started:
            self._prewarm_started = True
            self._prewarm_task = asyncio.create_task(
                prewarm_lane_kv(self, self._session)
            )

    async def cleanup(self):
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        for task in list(self._recovery_tasks):
            if not task.done():
                task.cancel()
        self._recovery_tasks.clear()
        await super().cleanup()

    def _maybe_append_live_job_status(self, context: LLMContext) -> None:
        if self._bridge is None:
            return
        snap = self._bridge.live_status_snapshot()
        if not snap or snap == self._last_job_status_tail:
            return
        try:
            msgs = context.get_messages()
            # Never inject a system note between an assistant tool_call and its tool reply.
            if msgs and isinstance(msgs[-1], dict) and msgs[-1].get("tool_calls"):
                return
            context.add_message({"role": "system", "content": snap})
            self._last_job_status_tail = snap
        except Exception as exc:
            logger.warning(f"live job status tail update failed: {exc}")

    def _schedule_phantom_recovery(
        self, context: LLMContext | None, reply_text: str
    ) -> asyncio.Task[Any] | None:
        if self._bridge is None or not self._tiers:
            return None
        task = asyncio.create_task(self._run_phantom_recovery(context, reply_text))
        self._recovery_tasks.add(task)
        task.add_done_callback(self._recovery_tasks.discard)
        return task

    async def _run_phantom_recovery(
        self, context: LLMContext | None, reply_text: str
    ) -> dict[str, Any] | None:
        """Off-pipeline non-speaking recovery when a reply claims dispatch with zero tool call."""
        t0 = time.monotonic()
        recent_msgs: list[dict[str, Any]] = []
        if context is not None:
            try:
                for m in context.get_messages()[-6:]:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role")
                    content = m.get("content")
                    if role in ("user", "assistant", "system") and content:
                        recent_msgs.append({"role": role, "content": str(content)[:800]})
            except Exception:
                pass
        if not recent_msgs or recent_msgs[-1].get("content") != reply_text:
            recent_msgs.append({"role": "assistant", "content": reply_text[:800]})
        recent_msgs.append(
            {
                "role": "user",
                "content": (
                    "[Recovery check: your last spoken reply claimed a back-office handoff or lookup, "
                    "but zero tool calls were emitted. Call the matching read or delegation tool now.]"
                ),
            }
        )
        tools = _safe_recovery_tool_defs()
        tier = self._tiers[0]
        req = _build_tier_request_params(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Tool-recovery check only. Emit the single read or delegation tool call "
                            "matching the user's request. Never invent write or call tools."
                        ),
                    },
                    *recent_msgs,
                ],
                "tools": tools,
                "tool_choice": "required",
            },
            tier,
            stream=False,
            max_tokens_override=160,
        )
        try:
            resp = await asyncio.wait_for(
                tier.client.chat.completions.create(**req),
                timeout=PHANTOM_RECOVERY_TIMEOUT_SECS,
            )
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            logger.warning(f"phantom-promise recovery failed ({elapsed_ms} ms): {exc}")
            if self._session is not None:
                self._session.record(
                    "phantom_promise_recovery_failed",
                    elapsed_ms=elapsed_ms,
                    error=f"{type(exc).__name__}: {str(exc)[:160]}",
                )
            return None

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        choices = getattr(resp, "choices", None) or []
        msg = choices[0].message if choices else None
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            if self._session is not None:
                self._session.record(
                    "phantom_promise_recovery_failed",
                    elapsed_ms=elapsed_ms,
                    error="no_tool_call_returned",
                )
            return None

        tc = tool_calls[0]
        fn = getattr(tc, "function", None)
        fn_name = str(getattr(fn, "name", "") or "").strip()
        raw_args = getattr(fn, "arguments", "{}") or "{}"
        if fn_name not in PHANTOM_RECOVERY_ALLOWED_TOOLS:
            logger.warning(f"phantom-promise recovery blocked disallowed tool: {fn_name!r}")
            if self._session is not None:
                self._session.record(
                    "phantom_promise_recovery_blocked",
                    tool=fn_name,
                    elapsed_ms=elapsed_ms,
                )
            return {"status": "blocked", "tool": fn_name, "elapsed_ms": elapsed_ms}

        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if not isinstance(args, dict):
                args = {}
        except Exception:
            args = {}

        outcome: dict[str, Any] = {"status": "recovered", "tool": fn_name, "elapsed_ms": elapsed_ms}
        if fn_name == "delegate_to_hermes" and self._bridge is not None:
            task_text = str(args.get("task") or "").strip()
            if task_text:
                info = await self._bridge.dispatch(task_text)
                outcome["job_id"] = info.get("job_id")
                outcome["task"] = task_text[:200]
        elif fn_name == "check_delegated_jobs" and self._bridge is not None:
            status_obj = self._bridge.status()
            outcome["jobs_count"] = len(status_obj.get("jobs") or [])
            snap = self._bridge.live_status_snapshot()
            if snap and context is not None:
                self._bridge._note_context(snap)
        if self._session is not None:
            self._session.record("phantom_promise_recovery", **outcome)
        logger.info(f"phantom-promise recovered off-pipeline via {fn_name} in {elapsed_ms} ms")
        return outcome

    async def push_error(self, *args, **kwargs):
        await super().push_error(*args, **kwargs)
        try:
            self.set_usable(True)
        except Exception:
            pass

    def build_chat_completion_params(self, params_from_context):
        params = super().build_chat_completion_params(params_from_context)
        if "messages" in params and isinstance(params["messages"], list):
            new_msgs = []
            for m in params["messages"]:
                if not isinstance(m, dict):
                    new_msgs.append(m)
                    continue
                if m.get("role") == "tool" and not m.get("tool_call_id"):
                    continue
                if m.get("tool_calls"):
                    m = dict(m)
                    new_tcs = []
                    for tc in m["tool_calls"]:
                        if isinstance(tc, dict):
                            tc_id = tc.get("id") or ""
                            fn_name = (tc.get("function") or {}).get("name") or ""
                            if not tc_id or not fn_name:
                                continue
                            extra = self._tool_call_extras.get(tc_id)
                            if extra:
                                tc = {**tc, **extra}
                            new_tcs.append(tc)
                    if not new_tcs and not m.get("content"):
                        continue
                    m["tool_calls"] = new_tcs
                new_msgs.append(m)
            params["messages"] = new_msgs
        return params

    async def get_chat_completions(self, context: LLMContext):
        if not self._tiers:
            raise RuntimeError("No lane tiers configured")
        self._maybe_append_live_job_status(context)
        adapter = self.get_llm_adapter()
        self._log_llm_response(context)
        sys_instr = self._settings.system_instruction
        resolved_instr = (
            None if sys_instr is OPENAI_NOT_GIVEN else assert_given(sys_instr)
        )
        params_from_context = await adapter.get_llm_invocation_params(
            context,
            system_instruction=resolved_instr,
            convert_developer_to_user=not self.supports_developer_role,
        )
        params = self.build_chat_completion_params(params_from_context)

        for idx, tier in enumerate(self._tiers):
            tier_params = _build_tier_request_params(params, tier, stream=True)
            raw_stream = None
            aiter = None
            try:
                raw_stream = await asyncio.wait_for(
                    tier.client.chat.completions.create(**tier_params),
                    timeout=tier.first_chunk_timeout,
                )
                aiter = raw_stream.__aiter__()
                first_chunk = await asyncio.wait_for(
                    aiter.__anext__(),
                    timeout=tier.first_chunk_timeout,
                )
            except asyncio.CancelledError:
                await _close_stream(aiter, raw_stream)
                raise
            except StopAsyncIteration:
                await _close_stream(aiter, raw_stream)
                return self._wrap_stream(_empty_stream())
            except Exception:
                await _close_stream(aiter, raw_stream)
                raise  # spoken by SpokenFailureAnnouncer; no silent fallback

            if self._session is not None and self._session.turn is not None:
                self._session.turn["lane_tier"] = tier.name
                self._session.turn["lane_model_used"] = tier.model
            return self._wrap_stream(
                _chain_first_chunk(first_chunk, aiter, raw_stream),
                context=context,
                turn_state={"tool_calls": 0, "text_parts": []},
            )

    async def _wrap_stream(
        self,
        stream,
        *,
        context: LLMContext | None = None,
        turn_state: dict[str, Any] | None = None,
    ):
        tc_id_to_idx: dict[str, int] = {}
        active_idx = 0
        last_tc_id = None
        completed_cleanly = False
        try:
            async for chunk in stream:
                emit_chunks = [chunk]
                try:
                    choices = getattr(chunk, "choices", None)
                    delta = choices[0].delta if choices else None
                    if turn_state is not None and delta is not None:
                        piece = getattr(delta, "content", None)
                        if piece:
                            turn_state["text_parts"].append(str(piece))
                    tool_calls = getattr(delta, "tool_calls", None) if delta else None
                    if tool_calls:
                        if turn_state is not None:
                            turn_state["tool_calls"] += len(tool_calls)
                        for tc in tool_calls:
                            tc_id = getattr(tc, "id", None)
                            if tc_id:
                                if tc_id not in tc_id_to_idx:
                                    tc_id_to_idx[tc_id] = len(tc_id_to_idx)
                                active_idx = tc_id_to_idx[tc_id]
                                last_tc_id = tc_id
                            tc.index = active_idx
                            extra = getattr(tc, "model_extra", None)
                            if extra and last_tc_id:
                                self._tool_call_extras[last_tc_id] = dict(extra)
                        if len(tool_calls) > 1:
                            emit_chunks = []
                            last_i = len(tool_calls) - 1
                            for i in range(len(tool_calls)):
                                sub = (
                                    chunk.model_copy(deep=True)
                                    if hasattr(chunk, "model_copy")
                                    else copy.deepcopy(chunk)
                                )
                                sub.choices[0].delta.tool_calls = [
                                    sub.choices[0].delta.tool_calls[i]
                                ]
                                if i < last_i and hasattr(sub, "usage"):
                                    sub.usage = None
                                emit_chunks.append(sub)
                except Exception:
                    pass
                for out_chunk in emit_chunks:
                    yield out_chunk
            completed_cleanly = True
        finally:
            await _close_stream(None, stream)
            if completed_cleanly and turn_state is not None and turn_state["tool_calls"] == 0:
                reply_text = "".join(turn_state["text_parts"]).strip()
                if reply_text and _claims_fresh_dispatch(reply_text):
                    self._schedule_phantom_recovery(context, reply_text)

    async def run_function_calls(self, function_calls):
        seen: set[tuple[str, str]] = set()
        deduped = []
        for fc in function_calls:
            key = (
                fc.function_name,
                json.dumps(fc.arguments, sort_keys=True, default=str),
            )
            if key not in seen:
                seen.add(key)
                deduped.append(fc)
        if any(fc.function_name == "delegate_to_hermes" for fc in deduped):
            deduped = [
                fc for fc in deduped if fc.function_name != "check_delegated_jobs"
            ]
        await super().run_function_calls(deduped)


def build_lane_llm(
    session: Session,
    bridge: DelegationBridge,
) -> OpenAILLMService:
    llm = LaneLLMService(
        base_url=LANE_BASE_URL,
        api_key=_resolve_lane_api_key(),
        settings=OpenAILLMService.Settings(
            model=LANE_MODEL,
            system_instruction=build_lane_system_prompt(),
        ),
        session=session,
        bridge=bridge,
        prewarm_tools=build_lane_tools(),
    )

    async def on_delegate(params):
        bridge.attach_worker(params.pipeline_worker)
        info = await bridge.dispatch(str(params.arguments.get("task", "")))
        await params.result_callback(info)

    async def on_check_jobs(params):
        await params.result_callback(bridge.status())

    llm.register_function("delegate_to_hermes", on_delegate)
    llm.register_function("check_delegated_jobs", on_check_jobs)
    return llm


def build_stt():
    """Local MLX Whisper only in v0.1.0 (no cloud STT route)."""
    return WhisperSTTServiceMLX(
        settings=WhisperSTTServiceMLX.Settings(
            model="mlx-community/whisper-small-mlx", language=Language.EN
        ),
    )


def build_tts():
    """Local Pocket TTS only in v0.1.0 (no cloud/sidecar TTS route)."""
    return PocketTTSService(
        temp=0.9,
        settings=PocketTTSService.Settings(voice=VOICE, language=Language.EN),
    )


def build_pipeline(transport_in, transport_out):
    """Assemble the desk pipeline around the given transport ends.
    Returns (pipeline, task, bridge)."""
    SESSION.start()
    context = LLMContext(messages=[], tools=build_lane_tools())
    bridge = DelegationBridge(SESSION, context)
    gate = WakeWordGate(SESSION, bridge)  # dormant in v0.1.0: always open
    bridge.attach_gate(gate)
    user_params = LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(
            sample_rate=16000, params=VADParams(stop_secs=VAD_STOP_SECS)
        )
        # Default turn strategies: VAD + transcription start,
        # TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3) stop.
    )
    aggregators = LLMContextAggregatorPair(context, user_params=user_params)
    pipeline = Pipeline(
        [
            transport_in,
            gate,
            build_stt(),
            TranscriptionTap(SESSION),
            aggregators.user(),
            TurnTap(SESSION),
            SpokenFailureAnnouncer(SESSION),
            build_lane_llm(SESSION, bridge),
            TextTap(SESSION),
            build_tts(),
            LeadingSilenceTrimmer(),
            TrailingSilenceTrimmer(),
            SoundTap(SESSION),
            transport_out,
            aggregators.assistant(),
            ContextTrimmer(context),
        ]
    )
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )
    bridge.attach_worker(task)
    return pipeline, task, bridge


async def main():
    # Fail fast with a plain remedy if the lane is not configured, rather
    # than opening the mic into a loop that cannot answer.
    _build_lane_tiers()
    if WORKER_BASE_URL or WORKER_MODEL:
        if not DELEGATION_ENABLED:
            raise SystemExit(
                "Delegation needs both HERMES_WORKER_URL and "
                "HERMES_WORKER_MODEL; set both or neither."
            )
        # Refuse cleartext non-loopback delegation before opening the mic.
        resolve_delegation_key(WORKER_BASE_URL, WORKER_BASE_URL)
    transport = LocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
        )
    )
    _, task, _bridge = build_pipeline(transport.input(), transport.output())
    runner = PipelineRunner()
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
