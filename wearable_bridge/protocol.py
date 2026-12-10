"""9-byte binary Opus framing, JSON control plane, and LockedWebSocket for wearable_bridge."""

from __future__ import annotations

import asyncio
import json
import struct
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import av
import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

from wearable_bridge.config import (
    AUDIO_CHANNELS,
    DEFAULT_FRAME_MS,
    DOWNLINK_SAMPLE_RATE,
    OPUS_BITRATE,
    SUPPORTED_FRAME_MS,
    UPLINK_SAMPLE_RATE,
)

# 9-byte binary header: [1B type][2B utterance_id_le][2B seq_le][4B ts_ms_le]
HEADER_STRUCT = struct.Struct("<BHHI")
HEADER_SIZE = HEADER_STRUCT.size  # 9 bytes

FRAME_TYPE_AUDIO_UP = 0x01
FRAME_TYPE_AUDIO_DOWN = 0x02


@dataclass(frozen=True)
class OpusPacketHeader:
    frame_type: int
    utterance_id: int
    seq: int
    ts_ms: int


def pack_audio_packet(
    *,
    frame_type: int,
    utterance_id: int,
    seq: int,
    ts_ms: int,
    opus_payload: bytes,
) -> bytes:
    """Pack a 9-byte little-endian header + raw Opus payload."""
    header = HEADER_STRUCT.pack(
        frame_type & 0xFF,
        utterance_id & 0xFFFF,
        seq & 0xFFFF,
        ts_ms & 0xFFFFFFFF,
    )
    return header + opus_payload


def unpack_audio_packet(data: bytes) -> tuple[OpusPacketHeader, bytes]:
    """Unpack a 9-byte little-endian header + raw Opus payload."""
    if len(data) < HEADER_SIZE:
        raise ValueError(f"audio packet too short: {len(data)} < {HEADER_SIZE}")
    frame_type, utterance_id, seq, ts_ms = HEADER_STRUCT.unpack_from(data, 0)
    return (
        OpusPacketHeader(
            frame_type=frame_type,
            utterance_id=utterance_id,
            seq=seq,
            ts_ms=ts_ms,
        ),
        data[HEADER_SIZE:],
    )


def negotiate_frame_ms(requested: Any) -> int:
    """Validate and negotiate frame_ms in {20, 40, 60}, falling back to DEFAULT_FRAME_MS."""
    try:
        val = int(requested)
    except (TypeError, ValueError):
        return DEFAULT_FRAME_MS
    if val in SUPPORTED_FRAME_MS:
        return val
    return DEFAULT_FRAME_MS


class LockedWebSocket:
    """WebSocket wrapper enforcing a per-connection asyncio.Lock across all sends/close."""

    def __init__(self, websocket: Any) -> None:
        self._ws = websocket
        self._write_lock = asyncio.Lock()
        self.closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ws, name)

    async def send_bytes(self, data: bytes) -> None:
        async with self._write_lock:
            if not self.closed:
                await self._ws.send_bytes(data)

    async def send_text(self, data: str) -> None:
        async with self._write_lock:
            if not self.closed:
                await self._ws.send_text(data)

    async def send_json(self, payload: dict[str, Any]) -> None:
        await self.send_text(json.dumps(payload, separators=(",", ":")))

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        async with self._write_lock:
            if self.closed:
                return
            self.closed = True
            try:
                if reason is not None:
                    await self._ws.close(code=code, reason=reason)
                else:
                    await self._ws.close(code=code)
            except Exception:
                pass


class WearableOpusFrameSerializer(FrameSerializer):
    """Pipecat FrameSerializer for 9-byte header Opus audio + JSON control plane."""

    def __init__(
        self,
        *,
        frame_ms: int = DEFAULT_FRAME_MS,
        locked_ws: LockedWebSocket | None = None,
        on_control_message: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        params: FrameSerializer.InputParams | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(params=params, **kwargs)
        self.frame_ms = negotiate_frame_ms(frame_ms)
        self._locked_ws = locked_ws
        self._on_control_message = on_control_message

        self._t0_mono = time.monotonic()
        self._utterance_id = 1
        self._active_tts_utterance_id: int | None = None
        self._cleared_since_last_start = False
        self._barge_in_already_cleared = False
        self._downlink_seq = 0
        self._pcm_out_buf = bytearray()
        self._downlink_bytes_per_frame = (
            DOWNLINK_SAMPLE_RATE * 2 * AUDIO_CHANNELS * self.frame_ms
        ) // 1000

        self._decoder: av.CodecContext | None = None
        self._resampler: av.AudioResampler | None = None
        self._encoder: av.CodecContext | None = None
        self._init_uplink_codec()
        self._init_downlink_codec()

    def _ts_ms(self) -> int:
        return int((time.monotonic() - self._t0_mono) * 1000) & 0xFFFFFFFF

    def _init_uplink_codec(self) -> None:
        dec = av.CodecContext.create("libopus", "r")
        dec.layout = "mono"
        dec.open()
        self._decoder = dec
        self._resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=UPLINK_SAMPLE_RATE,
        )

    def _init_downlink_codec(self) -> None:
        enc = av.CodecContext.create("libopus", "w")
        enc.sample_rate = DOWNLINK_SAMPLE_RATE
        enc.layout = "mono"
        enc.format = "s16"
        enc.bit_rate = OPUS_BITRATE
        enc.options = {
            "application": "voip",
            "frame_duration": str(self.frame_ms),
        }
        enc.open()
        self._encoder = enc

    def reset_codecs(self, *, reset_uplink: bool = False) -> None:
        """Reset persistent PyAV libopus state and drop buffered downlink PCM."""
        self._pcm_out_buf.clear()
        self._init_downlink_codec()
        if reset_uplink:
            self._init_uplink_codec()

    async def on_tts_started(self) -> dict[str, Any]:
        """Handle TTSStartedFrame (called by pipeline tap since output transport skips it)."""
        utt_id = self._next_utterance_id()
        self._active_tts_utterance_id = utt_id
        self._cleared_since_last_start = False
        self._barge_in_already_cleared = False
        self._downlink_seq = 0
        self._pcm_out_buf.clear()
        msg = {
            "type": "tts.start",
            "utterance_id": utt_id,
            "frame_ms": self.frame_ms,
            "sample_rate": DOWNLINK_SAMPLE_RATE,
            "ts_ms": self._ts_ms(),
        }
        if self._locked_ws is not None:
            await self._locked_ws.send_json(msg)
        return msg

    async def on_tts_stopped(self) -> dict[str, Any]:
        """Flush trailing PCM and emit tts.stop (called by pipeline tap)."""
        utt_id = (
            self._active_tts_utterance_id
            if self._active_tts_utterance_id is not None
            else self._utterance_id
        )
        if self._pcm_out_buf and self._locked_ws is not None and not self._cleared_since_last_start:
            rem = len(self._pcm_out_buf)
            if rem < self._downlink_bytes_per_frame:
                self._pcm_out_buf.extend(
                    b"\x00" * (self._downlink_bytes_per_frame - rem)
                )
            chunk = bytes(self._pcm_out_buf[: self._downlink_bytes_per_frame])
            del self._pcm_out_buf[: self._downlink_bytes_per_frame]
            for pkt in self._encode_pcm_chunk(chunk):
                await self._locked_ws.send_bytes(pkt)
        else:
            self._pcm_out_buf.clear()
        self._active_tts_utterance_id = None
        msg = {
            "type": "tts.stop",
            "utterance_id": utt_id,
            "ts_ms": self._ts_ms(),
        }
        if self._locked_ws is not None:
            await self._locked_ws.send_json(msg)
        return msg

    def _next_utterance_id(self) -> int:
        self._utterance_id = (self._utterance_id % 65535) + 1
        return self._utterance_id

    def _clear_active_utterance(self) -> int:
        """Clear active TTS state, advance utterance_id, and reset downlink Opus codec."""
        cleared_id = (
            self._active_tts_utterance_id
            if self._active_tts_utterance_id is not None
            else self._utterance_id
        )
        self._active_tts_utterance_id = None
        self._cleared_since_last_start = True
        self._next_utterance_id()
        self._downlink_seq = 0
        self.reset_codecs(reset_uplink=False)
        return cleared_id

    @property
    def current_utterance_id(self) -> int:
        return self._utterance_id

    def _encode_pcm_chunk(self, pcm_bytes: bytes) -> list[bytes]:
        if self._encoder is None:
            self._init_downlink_codec()
        assert self._encoder is not None
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = DOWNLINK_SAMPLE_RATE
        packets = self._encoder.encode(frame)
        out: list[bytes] = []
        utt_id = (
            self._active_tts_utterance_id
            if self._active_tts_utterance_id is not None
            else self._utterance_id
        )
        for pkt in packets:
            payload = bytes(pkt)
            if not payload:
                continue
            wrapped = pack_audio_packet(
                frame_type=FRAME_TYPE_AUDIO_DOWN,
                utterance_id=utt_id,
                seq=self._downlink_seq,
                ts_ms=self._ts_ms(),
                opus_payload=payload,
            )
            self._downlink_seq = (self._downlink_seq + 1) & 0xFFFF
            out.append(wrapped)
        return out

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if self.should_ignore_frame(frame):
            return None

        if isinstance(frame, InterruptionFrame):
            if self._barge_in_already_cleared:
                self._barge_in_already_cleared = False
                return None
            cleared_id = self._clear_active_utterance()
            return json.dumps(
                {
                    "type": "tts.clear",
                    "utterance_id": cleared_id,
                    "ts_ms": self._ts_ms(),
                },
                separators=(",", ":"),
            )

        if isinstance(frame, (TTSAudioRawFrame, OutputAudioRawFrame)):
            # Drop stale frames emitted after a clear until the next TTSStartedFrame.
            if self._active_tts_utterance_id is None and self._cleared_since_last_start:
                return None
            if self._active_tts_utterance_id is None:
                self._active_tts_utterance_id = self._utterance_id

            pcm = frame.audio
            if not pcm:
                return None
            self._pcm_out_buf.extend(pcm)
            emitted: list[bytes] = []
            while len(self._pcm_out_buf) >= self._downlink_bytes_per_frame:
                chunk = bytes(self._pcm_out_buf[: self._downlink_bytes_per_frame])
                del self._pcm_out_buf[: self._downlink_bytes_per_frame]
                emitted.extend(self._encode_pcm_chunk(chunk))

            if not emitted:
                return None
            if len(emitted) > 1 and self._locked_ws is not None:
                for extra in emitted[:-1]:
                    await self._locked_ws.send_bytes(extra)
                return emitted[-1]
            return emitted[0]

        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            try:
                hdr, opus_payload = unpack_audio_packet(data)
            except ValueError as exc:
                logger.warning(f"wearable: invalid binary packet: {exc}")
                return None
            if hdr.frame_type != FRAME_TYPE_AUDIO_UP or not opus_payload:
                return None
            if self._decoder is None or self._resampler is None:
                self._init_uplink_codec()
            assert self._decoder is not None and self._resampler is not None
            try:
                decoded = self._decoder.decode(av.Packet(opus_payload))
                pcm_chunks: list[bytes] = []
                for df in decoded:
                    for rf in self._resampler.resample(df):
                        pcm_chunks.append(rf.to_ndarray().astype(np.int16).tobytes())
                if not pcm_chunks:
                    return None
                return InputAudioRawFrame(
                    audio=b"".join(pcm_chunks),
                    sample_rate=UPLINK_SAMPLE_RATE,
                    num_channels=AUDIO_CHANNELS,
                )
            except av.AVError as exc:
                logger.warning(f"wearable: opus decode error: {exc}")
                return None

        if isinstance(data, str):
            try:
                msg = json.loads(data)
            except json.JSONDecodeError:
                logger.warning("wearable: invalid JSON control message")
                return None
            if not isinstance(msg, dict):
                return None
            msg_type = str(msg.get("type", "")).strip()

            if msg_type == "barge_in":
                if self._locked_ws is not None:
                    cleared_id = self._clear_active_utterance()
                    self._barge_in_already_cleared = True
                    await self._locked_ws.send_json(
                        {
                            "type": "tts.clear",
                            "utterance_id": cleared_id,
                            "reason": "barge_in",
                            "ts_ms": self._ts_ms(),
                        }
                    )
                return InterruptionFrame()

            if msg_type in ("ptt.start", "ptt") and msg.get("active", True):
                return UserStartedSpeakingFrame()

            if msg_type == "ptt.end" or (msg_type == "ptt" and not msg.get("active", True)):
                return UserStoppedSpeakingFrame()

            if msg_type == "ping" and self._locked_ws is not None:
                await self._locked_ws.send_json(
                    {"type": "pong", "ts_ms": self._ts_ms()}
                )
                return None

            if self._on_control_message is not None:
                await self._on_control_message(msg)
            return None

        return None
