"""CLI real-Opus client for testing and proving wearable_bridge over tailnet WSS."""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import sys
import time
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np
import websockets

from wearable_bridge.auth import TokenStore
from wearable_bridge.config import (
    DEFAULT_FRAME_MS,
    DOWNLINK_SAMPLE_RATE,
    TOKENS_FILE,
    UPLINK_SAMPLE_RATE,
)
from wearable_bridge.protocol import (
    FRAME_TYPE_AUDIO_DOWN,
    FRAME_TYPE_AUDIO_UP,
    pack_audio_packet,
    unpack_audio_packet,
)


def encode_wav_to_opus_packets(wav_path: Path, frame_ms: int = 20) -> list[bytes]:
    """Read a WAV file, resample to 16 kHz mono s16, and encode as 20/40/60ms Opus packets."""
    with wave.open(str(wav_path), "rb") as wf:
        src_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")
    pcm = np.frombuffer(raw, dtype=np.int16)
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels)[:, 0]

    src_frame = av.AudioFrame.from_ndarray(
        pcm.reshape(1, -1), format="s16", layout="mono"
    )
    src_frame.sample_rate = src_rate

    resampler = av.AudioResampler(
        format="s16", layout="mono", rate=UPLINK_SAMPLE_RATE
    )
    resampled_chunks = [
        rf.to_ndarray().astype(np.int16).ravel() for rf in resampler.resample(src_frame)
    ]
    pcm16 = np.concatenate(resampled_chunks) if resampled_chunks else np.zeros(0, dtype=np.int16)

    samples_per_frame = (UPLINK_SAMPLE_RATE * frame_ms) // 1000
    enc = av.CodecContext.create("libopus", "w")
    enc.sample_rate = UPLINK_SAMPLE_RATE
    enc.layout = "mono"
    enc.format = "s16"
    enc.bit_rate = 24000
    enc.options = {"application": "voip", "frame_duration": str(frame_ms)}
    enc.open()

    packets: list[bytes] = []
    for start in range(0, len(pcm16), samples_per_frame):
        chunk = pcm16[start : start + samples_per_frame]
        if len(chunk) < samples_per_frame:
            chunk = np.pad(chunk, (0, samples_per_frame - len(chunk)))
        af = av.AudioFrame.from_ndarray(
            chunk.reshape(1, -1), format="s16", layout="mono"
        )
        af.sample_rate = UPLINK_SAMPLE_RATE
        for pkt in enc.encode(af):
            packets.append(bytes(pkt))
    return packets


def encode_silence_opus_packets(duration_ms: int = 1200, frame_ms: int = 20) -> list[bytes]:
    """Encode trailing silence Opus packets so Silero VAD + SmartTurn detect end-of-speech."""
    samples_per_frame = (UPLINK_SAMPLE_RATE * frame_ms) // 1000
    n_frames = max(1, duration_ms // frame_ms)
    enc = av.CodecContext.create("libopus", "w")
    enc.sample_rate = UPLINK_SAMPLE_RATE
    enc.layout = "mono"
    enc.format = "s16"
    enc.bit_rate = 24000
    enc.options = {"application": "voip", "frame_duration": str(frame_ms)}
    enc.open()

    zeros = np.zeros((1, samples_per_frame), dtype=np.int16)
    packets: list[bytes] = []
    for _ in range(n_frames):
        af = av.AudioFrame.from_ndarray(zeros, format="s16", layout="mono")
        af.sample_rate = UPLINK_SAMPLE_RATE
        for pkt in enc.encode(af):
            packets.append(bytes(pkt))
    return packets


async def check_auth_rejection(url: str, valid_token: str, valid_device: str) -> dict[str, Any]:
    """Verify missing, invalid, and mismatched X-Device-Id all return HTTP 403."""
    cases = [
        ("missing_headers", {}),
        ("bad_token", {"Authorization": "Bearer wrong-token", "X-Device-Id": valid_device}),
        ("wrong_device", {"Authorization": f"Bearer {valid_token}", "X-Device-Id": "wrong-device"}),
    ]
    results: dict[str, Any] = {}
    ssl_ctx = ssl.create_default_context() if url.startswith("wss://") else None
    for name, headers in cases:
        try:
            async with websockets.connect(url, additional_headers=headers, ssl=ssl_ctx):
                results[name] = {"rejected": False, "status": 101}
        except websockets.exceptions.InvalidStatus as exc:
            status = getattr(exc.response, "status_code", None)
            results[name] = {"rejected": status == 403, "status": status}
        except Exception as exc:
            results[name] = {"rejected": "403" in str(exc), "error": str(exc)}
    return results


async def run_opus_turn(
    *,
    url: str,
    token: str,
    device_id: str,
    wav_path: Path,
    frame_ms: int = DEFAULT_FRAME_MS,
    resume_session_id: str | None = None,
    barge_in: bool = False,
) -> dict[str, Any]:
    """Connect over WSS, negotiate session.start, stream real Opus, and collect turn metrics."""
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Device-Id": device_id,
    }
    ssl_ctx = ssl.create_default_context() if url.startswith("wss://") else None
    speech_pkts = encode_wav_to_opus_packets(wav_path, frame_ms=frame_ms)
    silence_pkts = encode_silence_opus_packets(duration_ms=1100, frame_ms=frame_ms)

    dec = av.CodecContext.create("libopus", "r")
    dec.layout = "mono"
    dec.open()

    events: list[dict[str, Any]] = []
    downlink_utterance_ids: list[int] = []
    decoded_samples = 0
    tts_start_utt_id: int | None = None
    tts_clear_utt_id: int | None = None
    stale_after_clear = 0
    barge_in_sent = False
    barge_in_sent_mono: float | None = None

    async with websockets.connect(url, additional_headers=headers, ssl=ssl_ctx) as ws:
        start_msg: dict[str, Any] = {"type": "session.start", "frame_ms": frame_ms}
        if resume_session_id:
            start_msg["resume_session_id"] = resume_session_id
        await ws.send(json.dumps(start_msg))

        ready_raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
        ready = json.loads(ready_raw)
        events.append(ready)

        seq = 0
        t0 = time.monotonic()
        for pkt in speech_pkts + silence_pkts:
            ts_ms = int((time.monotonic() - t0) * 1000)
            await ws.send(
                pack_audio_packet(
                    frame_type=FRAME_TYPE_AUDIO_UP,
                    utterance_id=1,
                    seq=seq,
                    ts_ms=ts_ms,
                    opus_payload=pkt,
                )
            )
            seq += 1
            await asyncio.sleep(frame_ms / 1000.0)

        utterance_end_mono = time.monotonic()
        first_audio_mono: float | None = None
        deadline = time.monotonic() + 15.0

        while time.monotonic() < deadline:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.5)
            except asyncio.TimeoutError:
                if first_audio_mono is not None:
                    break
                continue

            if isinstance(msg, bytes):
                hdr, opus_payload = unpack_audio_packet(msg)
                if hdr.frame_type != FRAME_TYPE_AUDIO_DOWN:
                    continue
                if first_audio_mono is None:
                    first_audio_mono = time.monotonic()
                downlink_utterance_ids.append(hdr.utterance_id)
                if (
                    barge_in_sent
                    and tts_clear_utt_id is not None
                    and hdr.utterance_id <= tts_clear_utt_id
                ):
                    stale_after_clear += 1
                for df in dec.decode(av.Packet(opus_payload)):
                    decoded_samples += df.samples

                if barge_in and not barge_in_sent and tts_start_utt_id is not None:
                    barge_in_sent = True
                    barge_in_sent_mono = time.monotonic()
                    await ws.send(json.dumps({"type": "barge_in"}))
            else:
                ev = json.loads(msg)
                events.append(ev)
                etype = ev.get("type")
                if etype == "tts.start":
                    tts_start_utt_id = ev.get("utterance_id")
                elif etype == "tts.clear":
                    tts_clear_utt_id = ev.get("utterance_id")
                    if barge_in_sent:
                        # Drain briefly to ensure zero stale frames leak after tts.clear.
                        deadline = min(deadline, time.monotonic() + 0.6)
                elif etype == "tts.stop" and not barge_in:
                    break

    latency_s = (
        round(first_audio_mono - utterance_end_mono, 3)
        if first_audio_mono is not None
        else None
    )
    return {
        "session_id": ready.get("session_id"),
        "negotiated_frame_ms": ready.get("frame_ms"),
        "latency_s": latency_s,
        "downlink_packets": len(downlink_utterance_ids),
        "decoded_samples_48k": decoded_samples,
        "tts_start_utt_id": tts_start_utt_id,
        "tts_clear_utt_id": tts_clear_utt_id,
        "stale_after_clear": stale_after_clear,
        "barge_in_ms": (
            round((time.monotonic() - barge_in_sent_mono) * 1000, 1)
            if barge_in_sent_mono is not None
            else None
        ),
        "transcripts": [e for e in events if e.get("type") == "transcript"],
        "states": [e.get("state") for e in events if e.get("type") == "state"],
    }


async def _main_async(args: argparse.Namespace) -> int:
    store = TokenStore(Path(args.tokens_file))
    token = store.ensure_device_token(args.user_id, args.device_id)

    if args.check_403:
        res = await check_auth_rejection(args.url, token, args.device_id)
        print(json.dumps({"auth_403": res}, indent=2))
        if not all(v.get("rejected") for v in res.values()):
            return 1

    if args.wav:
        res = await run_opus_turn(
            url=args.url,
            token=token,
            device_id=args.device_id,
            wav_path=Path(args.wav),
            frame_ms=args.frame_ms,
            resume_session_id=args.resume_session_id,
            barge_in=args.barge_in,
        )
        print(json.dumps(res, indent=2))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Vibherpunk wearable_bridge real-Opus CLI client")
    parser.add_argument("--url", required=True, help="WSS URL (e.g. wss://...:8449/ws)")
    parser.add_argument("--user-id", default="default")
    parser.add_argument("--device-id", default="wearable-cli")
    parser.add_argument("--tokens-file", default=str(TOKENS_FILE))
    parser.add_argument("--frame-ms", type=int, default=20, choices=(20, 40, 60))
    parser.add_argument("--wav", help="Path to 16kHz/any PCM16 WAV file to stream as Opus")
    parser.add_argument("--resume-session-id", default=None)
    parser.add_argument("--check-403", action="store_true")
    parser.add_argument("--barge-in", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_main_async(args)))


if __name__ == "__main__":
    main()
