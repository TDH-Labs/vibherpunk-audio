"""ASR, LLM, TTS, shared memory, and control-plane processors for wearable_bridge."""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
import time
import wave
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language

from wearable_bridge.config import (
    ASR_LOCAL_URL,
    ASR_MIN_RMS,
    ASR_MIN_SEGMENT_SECS,
    ASR_PRESPEECH_SECS,
    HERMES_VOICE_DIR,
    PERF_BRIDGE_WARM_P95_S,
    PERF_HARD_MAX_S,
    TTS_LOCAL_URL,
    UPLINK_SAMPLE_RATE,
)
from wearable_bridge.held import HeldResultStore


def _ensure_hermes_voice_imported():
    hv_dir = str(HERMES_VOICE_DIR)
    if hv_dir not in sys.path:
        sys.path.insert(0, hv_dir)
    # Ensure SCR repo root is on sys.path for shared_memory
    scr_root = str(Path(__file__).resolve().parent.parent)
    if scr_root not in sys.path:
        sys.path.insert(0, scr_root)
    os.environ.setdefault("HERMES_SHARED_MEMORY_DIR", scr_root)
    import hermes_voice as hv

    return hv


def _speakable(text: str) -> str:
    """Strip markdown, links, and formatting so TTS reads clean spoken prose."""
    text = re.sub(r"https?://\S+", "a link", text)
    lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^(?:[-*•]|\d+[,.)])\s+", "", line)
        line = line.replace("**", "").replace("__", "").replace("`", "")
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        if line:
            lines.append(line)
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith((".", "!", "?", ":", ";")):
            out += " " + line
        else:
            out += ", " + line
    return re.sub(r"\s+", " ", out).strip()


def _pcm16_to_wav(pcm16_bytes: bytes, sample_rate: int = UPLINK_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


class WearableASRService(SegmentedSTTService):
    """Segmented STT wired to ai.vibehard.asr-local:18082 with 2.5s pre-speech retention
    and a short-word-safe VAD+RMS gate."""

    def __init__(
        self,
        *,
        base_url: str = ASR_LOCAL_URL,
        min_segment_secs: float = ASR_MIN_SEGMENT_SECS,
        min_rms: float = ASR_MIN_RMS,
        prespeech_secs: float = ASR_PRESPEECH_SECS,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault(
            "settings",
            STTSettings(model="whisper-small-mlx", language=None),
        )
        super().__init__(sample_rate=UPLINK_SAMPLE_RATE, **kwargs)
        self._base_url = base_url.rstrip("/")
        self._min_segment_secs = min_segment_secs
        self._min_rms = min_rms
        self._prespeech_secs = prespeech_secs
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0))
        self.last_wall_seconds: float | None = None
        self.last_audio_seconds: float | None = None
        self.last_rms: float = 0.0
        self.last_text: str = ""

    @property
    def wants_wav_segments(self) -> bool:
        return False

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        rate = self.sample_rate or UPLINK_SAMPLE_RATE
        # Retain 2.5 s of pre-speech audio so short or fast-onset utterances are not clipped.
        self._audio_buffer_size_1s = int(rate * 2 * self._prespeech_secs)

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _rms_of(pcm_bytes: bytes) -> float:
        if not pcm_bytes:
            return 0.0
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(arr**2))) if len(arr) else 0.0

    def should_transcribe(self, pcm_bytes: bytes, sample_rate: int = UPLINK_SAMPLE_RATE) -> tuple[bool, float, float]:
        """Short-word-safe gate: allow short real words (>= 0.16 s, RMS >= 0.002)."""
        if not pcm_bytes:
            return False, 0.0, 0.0
        dur = len(pcm_bytes) / (sample_rate * 2)
        rms = self._rms_of(pcm_bytes)
        if dur < self._min_segment_secs or rms < self._min_rms:
            return False, dur, rms
        return True, dur, rms

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        rate = self.sample_rate or UPLINK_SAMPLE_RATE
        ok, dur, rms = self.should_transcribe(audio, rate)
        self.last_audio_seconds = dur
        self.last_rms = rms
        if not ok:
            logger.debug(f"wearable-asr: skip segment dur={dur:.2f}s rms={rms:.4f}")
            return

        wav_bytes = _pcm16_to_wav(audio, rate)
        t0 = time.monotonic()
        try:
            resp = await self._client.post(
                f"{self._base_url}/transcribe",
                content=wav_bytes,
                headers={"Content-Type": "audio/wav"},
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error(f"wearable-asr: /transcribe failed: {exc}")
            await self.push_error(f"wearable-asr failed: {exc}", exception=exc)
            return

        self.last_wall_seconds = time.monotonic() - t0
        text = str(data.get("text") or "").strip()
        self.last_text = text
        logger.info(
            f"wearable-asr: {self.last_wall_seconds:.3f}s (audio {dur:.2f}s): {text[:80]!r}"
        )
        if text:
            yield TranscriptionFrame(
                text=text,
                user_id="",
                language=Language.EN,
                timestamp="",
            )


def build_wearable_tts(base_url: str = TTS_LOCAL_URL):
    """Build streaming WearableQwen3TTSService wrapping hv.Qwen3TTSService with _speakable()."""
    hv = _ensure_hermes_voice_imported()

    class WearableQwen3TTSService(hv.Qwen3TTSService):
        """Streaming Qwen3 TTS with markdown cleanup and zero face-server blocking."""

        def __init__(self, **kwargs: Any) -> None:
            # Pipecat >= 1.14 defaults push_stop_frames=False; enable it so
            # WearableControlTap receives TTSStoppedFrame and emits tts.stop.
            kwargs.setdefault("push_stop_frames", True)
            super().__init__(**kwargs)

        async def run_tts(self, text: str, context_id: str):
            cleaned = _speakable(text.strip())
            if not cleaned or not any(c.isalnum() for c in cleaned):
                return
            async for frame in super().run_tts(cleaned, context_id):
                yield frame

    return WearableQwen3TTSService(base_url=base_url)


def build_wearable_system_prompt(memory_store: Any, *, user_id: str) -> str:
    """Build immutable session-start system prompt matching KV-cache prefix + wearable guidance."""
    hv = _ensure_hermes_voice_imported()
    base = hv.build_lane_system_prompt(memory_store, user_id=user_id)
    wearable_addendum = (
        "\n\n[Wearable channel: the user is speaking from a watch or pocket puck. "
        "Keep spoken replies crisp, natural, and under 2 sentences unless asked for detail. "
        "For outbound phone calls, use stage_phone_call(to, recipient_label, purpose, context) "
        "or check_phone_calls(limit); never invent or call any confirm_phone_call tool.]"
    )
    return base + wearable_addendum


def create_wearable_bridge_and_llm(
    *,
    session_id: str,
    user_id: str,
    device_id: str,
    memory_store: Any,
    held_store: HeldResultStore,
    on_notify: Callable[[dict[str, Any]], None] | None = None,
    active_sessions_lookup: Callable[[str], Any] | None = None,
    phone_controller: Any | None = None,
):
    """Create LLMContext, WearableBridge (with disk-backed held.json), and LaneLLMService."""
    hv = _ensure_hermes_voice_imported()
    from pipecat.processors.aggregators.llm_context import LLMContext

    class WearableBridge(hv.DelegationBridge):
        """DelegationBridge with disk-backed held.json and cross-session forwarding."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.session_id = session_id
            self.user_id = user_id
            self.alive = True
            self.notify = on_notify
            self._held_store = held_store
            self._active_lookup = active_sessions_lookup

        def _push(self, msg: dict[str, Any]) -> None:
            if self.notify is not None:
                try:
                    self.notify(msg)
                except Exception as exc:
                    logger.warning(f"wearable notify failed: {exc}")

        async def dispatch(self, task_text: str) -> dict[str, Any]:
            info = await super().dispatch(task_text)
            self._push(
                {"type": "job", "status": "running", "job_id": info.get("job_id")}
            )
            return info

        async def _speak(self, text: str) -> None:
            if self.alive:
                self._push({"type": "job", "status": "result"})
                try:
                    await super()._speak(text)
                    return
                except Exception as exc:
                    logger.warning(f"wearable speak failed: {exc}")
                    self.alive = False

        async def _deliver(self, job: dict, summary: str, is_error: bool = False) -> bool:
            if self.alive:
                await self._speak(hv.WORKER_DOWN_MESSAGE if is_error else summary)
                if self.alive:
                    if is_error:
                        self._note_context(
                            f'[Update: background task "{job["task"][:80]}" FAILED — '
                            "The back office appears unreachable. The user has been told.]"
                        )
                    else:
                        self._log_memory_turn("worker", str(summary or ""))
                        self._note_context(
                            f'[Update: background task "{job["task"][:80]}" is DONE. '
                            f'Result announced: "{summary}"]'
                        )
                    return False

            # Disconnected: persist to disk-backed held.json or forward to active session for user_id.
            if self._active_lookup is not None:
                cur = self._active_lookup(self.user_id)
                if cur is not None and cur is not self and getattr(cur, "alive", False):
                    cur.jobs[job["id"]] = job
                    return await cur._deliver(job, summary, is_error=is_error)

            announce = (
                hv.WORKER_DOWN_MESSAGE
                if is_error
                else f"While you were away, Vibherpunk finished: {summary}"
            )
            self._held_store.add(
                item_id=str(job.get("id", f"job-{int(time.time())}")),
                user_id=self.user_id,
                announce=announce,
                summary=str(summary or ""),
                is_error=is_error,
                kind="worker",
            )
            return True

    from wearable_bridge.phone_handoff import CHECK_PHONE_CALLS_TOOL, STAGE_PHONE_CALL_TOOL

    tools = hv.build_lane_tools(memory_store)
    if phone_controller is not None:
        tools.extend([STAGE_PHONE_CALL_TOOL, CHECK_PHONE_CALLS_TOOL])
    context = LLMContext(messages=[], tools=tools)
    bridge = WearableBridge(
        hv.SESSION,
        context,
        memory_store=memory_store,
        session_id=session_id,
        device_id=device_id,
        memory_user_id=user_id,
    )
    prompt = build_wearable_system_prompt(memory_store, user_id=user_id)
    llm = hv.build_lane_llm(
        hv.SESSION,
        bridge,
        memory_store=memory_store,
        user_id=user_id,
        device_id=device_id,
        system_instruction=prompt,
    )
    if phone_controller is not None:
        llm._prewarm_tools = list(tools)

        async def on_stage_phone_call(params):
            args = params.arguments or {}
            res = await phone_controller.stage_call(
                to=str(args.get("to") or ""),
                recipient_label=str(args.get("recipient_label") or ""),
                purpose=str(args.get("purpose") or ""),
                context=args.get("context"),
            )
            await params.result_callback(res)

        async def on_check_phone_calls(params):
            args = params.arguments or {}
            res = await phone_controller.check_calls(limit=int(args.get("limit") or 5))
            await params.result_callback(res)

        llm.register_function("stage_phone_call", on_stage_phone_call)
        llm.register_function("check_phone_calls", on_check_phone_calls)

    return hv, context, bridge, llm


class WearableControlTap(FrameProcessor):
    """Emits JSON control-plane state, transcript, and latency telemetry over LockedWebSocket."""

    def __init__(
        self,
        *,
        emit_json: Callable[[dict[str, Any]], Any],
        serializer: Any = None,
        on_turn_latency: Callable[[float], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._emit_json = emit_json
        self._serializer = serializer
        self._on_turn_latency = on_turn_latency
        self._state = "idle"
        self._utterance_end_mono: float | None = None
        self._llm_buf: list[str] = []
        self._turn_measured = False

    def _emit_state(self, new_state: str) -> None:
        if new_state != self._state:
            self._state = new_state
            self._emit_json({"type": "state", "state": new_state})

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            self._utterance_end_mono = None
            self._turn_measured = False
            self._emit_state("listening")

        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            self._utterance_end_mono = time.monotonic()
            self._turn_measured = False
            self._emit_state("thinking")

        elif isinstance(frame, TranscriptionFrame):
            text = frame.text.strip()
            if text:
                if self._utterance_end_mono is None:
                    self._utterance_end_mono = time.monotonic()
                self._emit_json(
                    {
                        "type": "transcript",
                        "role": "user",
                        "text": text,
                        "final": True,
                    }
                )
                self._emit_state("thinking")

        elif isinstance(frame, LLMFullResponseStartFrame):
            self._llm_buf.clear()
            self._emit_state("thinking")

        elif isinstance(frame, (LLMTextFrame, TextFrame)):
            if frame.text:
                self._llm_buf.append(frame.text)

        elif isinstance(frame, LLMFullResponseEndFrame):
            reply = "".join(self._llm_buf).strip()
            self._llm_buf.clear()
            if reply:
                self._emit_json(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "text": reply,
                        "final": True,
                    }
                )

        elif isinstance(frame, TTSStartedFrame):
            if self._serializer is not None:
                await self._serializer.on_tts_started()
            self._emit_state("speaking")

        elif isinstance(frame, TTSAudioRawFrame):
            if self._utterance_end_mono is not None and not self._turn_measured:
                self._turn_measured = True
                elapsed_s = time.monotonic() - self._utterance_end_mono
                if self._on_turn_latency is not None:
                    self._on_turn_latency(elapsed_s)
                if elapsed_s > PERF_HARD_MAX_S:
                    logger.warning(
                        f"wearable-perf: turn exceeded {PERF_HARD_MAX_S:.1f}s hard max: {elapsed_s:.3f}s"
                    )
                elif elapsed_s > PERF_BRIDGE_WARM_P95_S:
                    logger.info(
                        f"wearable-perf: turn above {PERF_BRIDGE_WARM_P95_S:.1f}s warm p95 target: {elapsed_s:.3f}s"
                    )
                self._emit_json(
                    {
                        "type": "latency",
                        "bridge_ms": round(elapsed_s * 1000, 1),
                    }
                )

        elif isinstance(frame, TTSStoppedFrame):
            if self._serializer is not None:
                await self._serializer.on_tts_stopped()
            self._emit_state("idle")

        elif isinstance(frame, InterruptionFrame):
            self._llm_buf.clear()
            self._emit_state("listening")

        elif isinstance(frame, ErrorFrame):
            self._emit_json({"type": "error", "message": str(frame)[:200]})

        await self.push_frame(frame, direction)
