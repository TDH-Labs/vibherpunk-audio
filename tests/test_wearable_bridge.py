"""Focused unit tests for wearable_bridge."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    StartFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

from wearable_bridge.auth import TokenStore
from wearable_bridge.held import HeldResultStore
from wearable_bridge.install_launchd import DEFAULT_WORKSPACE, LABEL, build_plist_dict, install_plist
from wearable_bridge.protocol import (
    FRAME_TYPE_AUDIO_DOWN,
    FRAME_TYPE_AUDIO_UP,
    HEADER_SIZE,
    LockedWebSocket,
    WearableOpusFrameSerializer,
    negotiate_frame_ms,
    pack_audio_packet,
    unpack_audio_packet,
)
from wearable_bridge.server import create_app
from wearable_bridge.services import WearableASRService, _speakable


def _make_opus_packet(sample_rate: int = 16000, frame_ms: int = 20, freq_hz: float = 440.0) -> bytes:
    n_samples = (sample_rate * frame_ms) // 1000
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    pcm = (np.sin(2 * np.pi * freq_hz * t) * 8000).astype(np.int16)
    enc = av.CodecContext.create("libopus", "w")
    enc.sample_rate = sample_rate
    enc.layout = "mono"
    enc.format = "s16"
    enc.bit_rate = 24000
    enc.options = {"application": "voip", "frame_duration": str(frame_ms)}
    enc.open()
    frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = sample_rate
    pkts = enc.encode(frame)
    assert pkts
    return bytes(pkts[0])


def test_binary_header_roundtrip_and_short_reject():
    payload = b"\xaa\xbb\xcc\xdd"
    pkt = pack_audio_packet(
        frame_type=FRAME_TYPE_AUDIO_UP,
        utterance_id=42,
        seq=7,
        ts_ms=123456,
        opus_payload=payload,
    )
    assert len(pkt) == HEADER_SIZE + len(payload)
    assert HEADER_SIZE == 9
    hdr, out = unpack_audio_packet(pkt)
    assert hdr.frame_type == FRAME_TYPE_AUDIO_UP
    assert hdr.utterance_id == 42
    assert hdr.seq == 7
    assert hdr.ts_ms == 123456
    assert out == payload

    with pytest.raises(ValueError):
        unpack_audio_packet(b"\x01\x02\x03")


def test_negotiate_frame_ms():
    assert negotiate_frame_ms(20) == 20
    assert negotiate_frame_ms(40) == 40
    assert negotiate_frame_ms(60) == 60
    assert negotiate_frame_ms("40") == 40
    assert negotiate_frame_ms(15) == 20
    assert negotiate_frame_ms(None) == 20


@pytest.mark.parametrize("frame_ms", [20, 40, 60])
def test_serializer_uplink_downlink_and_barge_in(frame_ms: int):
    async def _run():
        sent_texts: list[str] = []
        sent_bytes: list[bytes] = []

        class FakeWS:
            async def send_text(self, data: str) -> None:
                sent_texts.append(data)

            async def send_bytes(self, data: bytes) -> None:
                sent_bytes.append(data)

            async def close(self, code: int = 1000, reason: str | None = None) -> None:
                pass

        locked = LockedWebSocket(FakeWS())
        ser = WearableOpusFrameSerializer(frame_ms=frame_ms, locked_ws=locked)

        # Uplink Opus decode -> 16 kHz mono InputAudioRawFrame
        up_opus = _make_opus_packet(sample_rate=16000, frame_ms=20)
        up_pkt = pack_audio_packet(
            frame_type=FRAME_TYPE_AUDIO_UP,
            utterance_id=1,
            seq=0,
            ts_ms=10,
            opus_payload=up_opus,
        )
        in_frame = await ser.deserialize(up_pkt)
        assert isinstance(in_frame, InputAudioRawFrame)
        assert in_frame.sample_rate == 16000
        assert in_frame.num_channels == 1
        assert len(in_frame.audio) > 0

        # PTT controls
        assert isinstance(await ser.deserialize(json.dumps({"type": "ptt.start"})), UserStartedSpeakingFrame)
        assert isinstance(await ser.deserialize(json.dumps({"type": "ptt.end"})), UserStoppedSpeakingFrame)

        # Downlink TTS start + audio + barge_in clear
        start_msg = await ser.on_tts_started()
        assert start_msg["type"] == "tts.start"
        utt_id = start_msg["utterance_id"]

        n_samples = (24000 * frame_ms) // 1000
        pcm24 = (np.ones(n_samples, dtype=np.int16) * 500).tobytes()
        down_pkt = await ser.serialize(TTSAudioRawFrame(audio=pcm24, sample_rate=24000, num_channels=1))
        assert isinstance(down_pkt, bytes)
        hdr, opus_out = unpack_audio_packet(down_pkt)
        assert hdr.frame_type == FRAME_TYPE_AUDIO_DOWN
        assert hdr.utterance_id == utt_id
        assert len(opus_out) > 0

        # Barge-in resets codec and emits tts.clear echoing utt_id once
        barge_frame = await ser.deserialize(json.dumps({"type": "barge_in"}))
        assert isinstance(barge_frame, InterruptionFrame)
        # Propagated InterruptionFrame must NOT emit a second tts.clear
        assert await ser.serialize(barge_frame) is None
        cleared = [json.loads(t) for t in sent_texts if "tts.clear" in t]
        assert len(cleared) == 1
        assert cleared[0]["utterance_id"] == utt_id

        # Stale TTSAudioRawFrame arriving after barge_in must be dropped
        stale_pkt = await ser.serialize(TTSAudioRawFrame(audio=pcm24, sample_rate=24000, num_channels=1))
        assert stale_pkt is None

        # Subsequent TTS utterance gets a strictly newer utterance_id
        start_msg2 = await ser.on_tts_started()
        assert start_msg2["utterance_id"] == utt_id + 2
        stop_msg2 = await ser.on_tts_stopped()
        assert stop_msg2["type"] == "tts.stop"
        assert stop_msg2["utterance_id"] == start_msg2["utterance_id"]

        # VAD-driven InterruptionFrame (no prior deserialize barge_in) emits tts.clear once and drops stale audio
        start_msg3 = await ser.on_tts_started()
        vad_clear = json.loads(await ser.serialize(InterruptionFrame()))
        assert vad_clear["type"] == "tts.clear"
        assert vad_clear["utterance_id"] == start_msg3["utterance_id"]
        assert await ser.serialize(TTSAudioRawFrame(audio=pcm24, sample_rate=24000, num_channels=1)) is None

    asyncio.run(_run())


def test_locked_websocket_serializes_concurrent_writes():
    async def _run():
        in_flight = 0
        overlap_detected = False

        class SlowWS:
            async def send_bytes(self, _data: bytes) -> None:
                nonlocal in_flight, overlap_detected
                in_flight += 1
                if in_flight > 1:
                    overlap_detected = True
                await asyncio.sleep(0.01)
                in_flight -= 1

            async def send_text(self, _data: str) -> None:
                nonlocal in_flight, overlap_detected
                in_flight += 1
                if in_flight > 1:
                    overlap_detected = True
                await asyncio.sleep(0.01)
                in_flight -= 1

            async def close(self, code: int = 1000, reason: str | None = None) -> None:
                pass

        lws = LockedWebSocket(SlowWS())
        await asyncio.gather(
            lws.send_bytes(b"123"),
            lws.send_json({"type": "state", "state": "speaking"}),
            lws.send_bytes(b"456"),
        )
        assert not overlap_detected

    asyncio.run(_run())


def test_token_store_0600_and_device_binding(tmp_path: Path):
    tok_file = tmp_path / "tokens.json"
    store = TokenStore(tok_file)
    tok = store.ensure_device_token("test-user", "watch-1")
    mode = stat.S_IMODE(tok_file.stat().st_mode)
    assert mode == 0o600

    auth = store.authenticate(f"Bearer {tok}", "watch-1")
    assert auth is not None
    assert auth.user_id == "test-user"
    assert auth.device_id == "watch-1"

    assert store.authenticate(f"Bearer {tok}", "wrong-device") is None
    assert store.authenticate("Bearer wrong-token", "watch-1") is None
    assert store.authenticate(None, "watch-1") is None


def test_held_store_persists_across_instances(tmp_path: Path):
    held_file = tmp_path / "held.json"
    s1 = HeldResultStore(held_file)
    s1.add(
        item_id="job-1",
        user_id="test-user",
        announce="Job 1 finished.",
        summary="Job 1 summary",
    )
    assert stat.S_IMODE(held_file.stat().st_mode) == 0o600

    # Simulate process restart with a fresh HeldResultStore
    s2 = HeldResultStore(held_file)
    listed = s2.list_for_user("test-user")
    assert len(listed) == 1
    assert listed[0]["summary"] == "Job 1 summary"

    popped = s2.pop_for_user("test-user")
    assert len(popped) == 1
    assert s2.list_for_user("test-user") == []

    # Corrupt held.json must raise rather than silently overwriting existing data
    held_file.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        s2.add(item_id="job-2", user_id="test-user", announce="x", summary="y")
    assert held_file.read_text(encoding="utf-8") == "{corrupt json"


def test_asr_prespeech_buffer_and_short_word_gate():
    from pipecat.clocks.system_clock import SystemClock
    from pipecat.frames.frames import EndFrame
    from pipecat.processors.frame_processor import FrameProcessorSetup
    from pipecat.utils.asyncio.task_manager import TaskManager

    async def _run():
        tm = TaskManager(loop=asyncio.get_running_loop())
        asr = WearableASRService()
        await asr.setup(
            FrameProcessorSetup(clock=SystemClock(), task_manager=tm, pipeline_worker=None)
        )
        await asr.start(StartFrame())
        assert asr._audio_buffer_size_1s == 80000  # 2.5s @ 16kHz s16 mono
        await asr.stop(EndFrame())
        await asr.cleanup()
        await asr.close()

    asyncio.run(_run())

    asr = WearableASRService()
    # 0.18 s voiced audio -> allowed (short word like "yes")
    voiced = (np.ones(int(16000 * 0.18), dtype=np.int16) * 1200).tobytes()
    ok, dur, rms = asr.should_transcribe(voiced)
    assert ok and dur >= 0.16 and rms >= 0.002

    # 0.05 s click -> rejected
    click = (np.ones(int(16000 * 0.05), dtype=np.int16) * 2000).tobytes()
    assert not asr.should_transcribe(click)[0]

    # 0.5 s near-silence -> rejected
    quiet = np.zeros(int(16000 * 0.5), dtype=np.int16).tobytes()
    assert not asr.should_transcribe(quiet)[0]


def test_speakable_cleans_markdown_and_urls():
    raw = "## Status\n- **Done**: see https://example.com/a/b\n- `ok`"
    assert _speakable(raw) == "Status, Done: see a link, ok"


def test_app_health_and_ws_403_rejection(tmp_path: Path):
    tok_file = tmp_path / "tokens.json"
    held_file = tmp_path / "held.json"
    store = TokenStore(tok_file)
    tok = store.ensure_device_token("test-user", "watch-1")

    app = create_app(tokens_path=tok_file, held_path=held_file)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["perf_bar"] == "local_balanced"

    with pytest.raises(Exception):
        with client.websocket_connect("/ws"):
            pass

    with pytest.raises(Exception):
        with client.websocket_connect(
            "/ws",
            headers={"Authorization": f"Bearer {tok}", "X-Device-Id": "wrong"},
        ):
            pass


def test_install_launchd_plist(tmp_path: Path):
    plist_path = tmp_path / f"{LABEL}.plist"
    out = install_plist(plist_path=plist_path, log_dir=tmp_path / "logs")
    assert out == plist_path
    data = build_plist_dict(log_dir=tmp_path / "logs")
    assert data["Label"] == LABEL
    assert data["KeepAlive"] is True
    assert data["RunAtLoad"] is True
    assert data["WorkingDirectory"] == DEFAULT_WORKSPACE
    assert data["ProgramArguments"][1].startswith(DEFAULT_WORKSPACE)


def test_wearable_tts_enables_push_stop_frames():
    """WearableQwen3TTSService enables push_stop_frames so WearableControlTap emits tts.stop."""
    from wearable_bridge.services import build_wearable_tts

    tts = build_wearable_tts(base_url="http://127.0.0.1:18083")
    assert tts._push_stop_frames is True


def test_ws_disables_idle_timeout_and_replies_session_ready_with_utterance_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Persistent relay sessions disable Pipecat's 300 s idle cancel and echo utterance_id on mid-session session.start."""
    import wearable_bridge.server as server_mod

    tok_file = tmp_path / "tokens.json"
    held_file = tmp_path / "held.json"
    cb_file = tmp_path / "callback-secret"
    store = TokenStore(tok_file)
    tok = store.ensure_device_token("test-user", "watch-1")

    captured_tasks: list[object] = []
    real_pipeline_task = server_mod.PipelineTask

    def spy_pipeline_task(*args, **kwargs):
        task = real_pipeline_task(*args, **kwargs)
        captured_tasks.append(task)
        return task

    monkeypatch.setattr(server_mod, "PipelineTask", spy_pipeline_task)

    app = create_app(
        tokens_path=tok_file,
        held_path=held_file,
        callback_secret_path=cb_file,
    )
    client = TestClient(app)

    with client.websocket_connect(
        "/ws",
        headers={"Authorization": f"Bearer {tok}", "X-Device-Id": "watch-1"},
    ) as ws:
        ws.send_text(json.dumps({"type": "session.start", "frame_ms": 20}))
        initial_ready = json.loads(ws.receive_text())
        assert initial_ready["type"] == "session.ready"
        assert initial_ready["utterance_id"] == 1

        ws.send_text(json.dumps({"type": "session.start", "frame_ms": 20}))
        second_ready = json.loads(ws.receive_text())
        assert second_ready["type"] == "session.ready"
        assert second_ready["session_id"] == initial_ready["session_id"]
        assert second_ready["utterance_id"] == initial_ready["utterance_id"]

    assert len(captured_tasks) == 1
    assert captured_tasks[0]._idle_timeout_secs is None
