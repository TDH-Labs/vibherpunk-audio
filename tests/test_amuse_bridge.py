"""Unit tests for the /ws/amuse wearable_bridge target and AmuseVoiceWs adapter."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from wearable_bridge.amuse_voice import (
    AmuseBridgeState,
    AmuseVoiceWsClient,
    AmuseVoiceWsLLM,
)
from wearable_bridge.auth import TokenStore
from wearable_bridge.held import HeldResultStore
from wearable_bridge.protocol import LockedWebSocket, WearableOpusFrameSerializer
from wearable_bridge.server import create_app


class _FakeAmuseWS:
    """In-memory mock of Amuse /api/voice/ws supporting noTts: true and barge_in."""

    def __init__(self, script: list[dict[str, Any]] | None = None, *, delay_s: float = 0.0) -> None:
        self.sent: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[str] = asyncio.Queue()
        self._script = script or []
        self._delay_s = delay_s
        self.closed = False

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent.append(msg)
        mtype = msg.get("type")
        if mtype == "start":
            await self._incoming.put(
                json.dumps(
                    {
                        "type": "ready",
                        "sessionId": "amuse-sess-1",
                        "sampleRate": 24000,
                        "heldResults": [],
                    }
                )
            )
        elif mtype == "text_turn":
            asyncio.create_task(self._emit_script())
        elif mtype == "barge_in":
            await self._incoming.put(json.dumps({"type": "barge_in_ack", "turnId": 1}))

    async def _emit_script(self) -> None:
        for ev in self._script:
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            if self.closed:
                break
            await self._incoming.put(json.dumps(ev))

    async def recv(self) -> str:
        return await self._incoming.get()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self.closed and self._incoming.empty():
            raise StopAsyncIteration
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True


class _FrameCollector(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.frames: list[Any] = []

    async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)


def test_ws_amuse_403_auth_and_untouched_ws(tmp_path: Path):
    """Intent: AMUS-12 /ws/amuse enforces 0600 TokenStore + X-Device-Id auth and leaves /ws untouched."""
    tok_file = tmp_path / "tokens.json"
    held_file = tmp_path / "held.json"
    store = TokenStore(tok_file)
    tok = store.ensure_device_token("test-user", "watch-1")

    app = create_app(
        tokens_path=tok_file,
        held_path=held_file,
        amuse_ws_url="ws://127.0.0.1:59999/api/voice/ws",
    )
    client = TestClient(app)

    # /ws/amuse rejects missing headers, bad token, and wrong X-Device-Id with 403
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/amuse"):
            pass
    with pytest.raises(Exception):
        with client.websocket_connect(
            "/ws/amuse",
            headers={"Authorization": "Bearer wrong", "X-Device-Id": "watch-1"},
        ):
            pass
    with pytest.raises(Exception):
        with client.websocket_connect(
            "/ws/amuse",
            headers={"Authorization": f"Bearer {tok}", "X-Device-Id": "wrong-device"},
        ):
            pass

    # Valid /ws/amuse connection negotiates session.ready with target=amuse
    with client.websocket_connect(
        "/ws/amuse",
        headers={"Authorization": f"Bearer {tok}", "X-Device-Id": "watch-1"},
    ) as ws:
        ws.send_text(json.dumps({"type": "session.start", "frame_ms": 20}))
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "session.ready"
        assert ready["target"] == "amuse"
        assert ready["frame_ms"] == 20

    # Existing /ws remains untouched (still rejects bad auth and has no target=amuse)
    with pytest.raises(Exception):
        with client.websocket_connect("/ws"):
            pass
    with client.websocket_connect(
        "/ws",
        headers={"Authorization": f"Bearer {tok}", "X-Device-Id": "watch-1"},
    ) as ws:
        ws.send_text(json.dumps({"type": "session.start", "frame_ms": 20}))
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "session.ready"
        assert "target" not in ready


def test_amuse_voice_ws_nottss_streams_text_deltas():
    """Intent: AMUS-12 amuse-voice-ws mode sends noTts: true and streams text_delta to TTS."""
    fake_ws = _FakeAmuseWS(
        script=[
            {"type": "text_delta", "turnId": 1, "delta": "Hello "},
            {"type": "text_delta", "turnId": 1, "delta": "from Amuse."},
            {
                "type": "turn_done",
                "turnId": 1,
                "text": "Hello from Amuse.",
                "dispatchedRunId": "run-42",
            },
        ]
    )
    notified: list[dict[str, Any]] = []

    async def _connect(_url: str):
        return fake_ws

    async def _run():
        from pipecat.clocks.system_clock import SystemClock
        from pipecat.processors.frame_processor import FrameProcessorSetup
        from pipecat.utils.asyncio.task_manager import TaskManager

        tm = TaskManager(loop=asyncio.get_running_loop())
        setup = FrameProcessorSetup(clock=SystemClock(), task_manager=tm, pipeline_worker=None)

        client = AmuseVoiceWsClient(ws_connect=_connect)
        llm = AmuseVoiceWsLLM(client=client, on_notify=notified.append)
        collector = _FrameCollector()
        llm.link(collector)
        await llm.setup(setup)
        await collector.setup(setup)

        await llm.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.05)

        ctx = LLMContext(messages=[{"role": "user", "content": "What is my schedule?"}])
        await llm.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.1)
        await llm.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        await llm.cleanup()
        await collector.cleanup()
        return collector.frames

    frames = asyncio.run(_run())
    assert fake_ws.sent[0]["type"] == "start"
    assert fake_ws.sent[0]["noTts"] is True
    assert fake_ws.sent[1]["type"] == "text_turn"
    assert fake_ws.sent[1]["noTts"] is True
    assert fake_ws.sent[1]["text"] == "What is my schedule?"

    text_frames = [f.text for f in frames if isinstance(f, LLMTextFrame)]
    assert text_frames == ["Hello ", "from Amuse."]
    assert any(isinstance(f, LLMFullResponseStartFrame) for f in frames)
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in frames)
    assert {"type": "job", "status": "running", "job_id": "run-42"} in notified


def test_amuse_barge_in_forwards_and_drops_stale_frames():
    """Intent: AMUS-12 barge-in forwards barge_in to Amuse, emits tts.clear, and drops 0 stale frames."""
    fake_ws = _FakeAmuseWS(
        script=[
            {"type": "text_delta", "turnId": 1, "delta": "First clause. "},
            {"type": "text_delta", "turnId": 1, "delta": "Stale second clause."},
            {"type": "turn_done", "turnId": 1, "text": "First clause. Stale second clause."},
        ],
        delay_s=0.05,
    )

    async def _connect(_url: str):
        return fake_ws

    async def _run():
        from pipecat.clocks.system_clock import SystemClock
        from pipecat.processors.frame_processor import FrameProcessorSetup
        from pipecat.utils.asyncio.task_manager import TaskManager

        tm = TaskManager(loop=asyncio.get_running_loop())
        setup = FrameProcessorSetup(clock=SystemClock(), task_manager=tm, pipeline_worker=None)

        client = AmuseVoiceWsClient(ws_connect=_connect)
        llm = AmuseVoiceWsLLM(client=client)
        collector = _FrameCollector()
        llm.link(collector)
        await llm.setup(setup)
        await collector.setup(setup)

        await llm.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.03)

        ctx = LLMContext(messages=[{"role": "user", "content": "Tell me a long story"}])
        await llm.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.07)

        # Barge in mid-stream
        await llm.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.12)
        await llm.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        await llm.cleanup()
        await collector.cleanup()

        # Also verify serializer drops stale TTSAudioRawFrame with 0 stale frames after tts.clear
        sent_texts: list[str] = []

        class FakeLockedTarget:
            async def send_text(self, data: str) -> None:
                sent_texts.append(data)

            async def send_bytes(self, _data: bytes) -> None:
                pass

            async def close(self, code: int = 1000, reason: str | None = None) -> None:
                pass

        ser = WearableOpusFrameSerializer(frame_ms=20, locked_ws=LockedWebSocket(FakeLockedTarget()))
        start_msg = await ser.on_tts_started()
        await ser.deserialize(json.dumps({"type": "barge_in"}))
        pcm24 = (np.ones(480, dtype=np.int16) * 400).tobytes()
        stale_out = await ser.serialize(TTSAudioRawFrame(audio=pcm24, sample_rate=24000, num_channels=1))
        return collector.frames, sent_texts, start_msg["utterance_id"], stale_out

    frames, sent_texts, utt_id, stale_out = asyncio.run(_run())
    assert any(m.get("type") == "barge_in" for m in fake_ws.sent)
    assert any(isinstance(f, InterruptionFrame) for f in frames)
    emitted_text = "".join(f.text for f in frames if isinstance(f, LLMTextFrame))
    assert "Stale second clause." not in emitted_text

    clears = [json.loads(t) for t in sent_texts if "tts.clear" in t]
    assert len(clears) == 1
    assert clears[0]["utterance_id"] == utt_id
    assert stale_out is None


def test_amuse_held_json_recovery_across_disconnect(tmp_path: Path):
    """Intent: AMUS-12 background_result persists to atomic 0600 held.json on disconnect and recovers."""
    held_file = tmp_path / "held.json"
    store1 = HeldResultStore(held_file)
    spoken: list[str] = []

    async def _queue_tts(text: str) -> None:
        spoken.append(text)

    state = AmuseBridgeState(
        user_id="test-user",
        held_store=store1,
        queue_tts=_queue_tts,
    )

    # While alive: speaks directly, nothing persisted to held.json
    persisted_live = asyncio.run(state.handle_background_result("run-1", "Done live"))
    assert persisted_live is False
    assert spoken == ["Done live"]
    assert store1.list_for_user("test-user") == []

    # After disconnect: persists atomically to 0600 held.json
    state.alive = False
    persisted_offline = asyncio.run(state.handle_background_result("run-2", "Report ready"))
    assert persisted_offline is True
    assert stat.S_IMODE(held_file.stat().st_mode) == 0o600

    # Fresh HeldResultStore instance recovers and drains it
    store2 = HeldResultStore(held_file)
    popped = store2.pop_for_user("test-user")
    assert len(popped) == 1
    assert popped[0]["id"] == "amuse-run-2"
    assert popped[0]["kind"] == "amuse"
    assert "Report ready" in popped[0]["announce"]
    assert store2.list_for_user("test-user") == []


def test_ws_amuse_disables_idle_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Intent: SCR-938 /ws/amuse disables Pipecat's 300 s idle timeout so idle Amuse sessions do not reconnect every 5 minutes."""
    from pipecat.pipeline.worker import IdleFrameObserver
    import wearable_bridge.server as server_mod

    tok_file = tmp_path / "tokens.json"
    held_file = tmp_path / "held.json"
    cb_file = tmp_path / "callback-secret"
    store = TokenStore(tok_file)
    tok = store.ensure_device_token("test-user", "watch-1")

    captured_tasks: list[Any] = []
    real_pipeline_task = server_mod.PipelineTask

    def spy_pipeline_task(*args: Any, **kwargs: Any) -> Any:
        task = real_pipeline_task(*args, **kwargs)
        captured_tasks.append(task)
        return task

    monkeypatch.setattr(server_mod, "PipelineTask", spy_pipeline_task)

    app = create_app(
        tokens_path=tok_file,
        held_path=held_file,
        callback_secret_path=cb_file,
        amuse_ws_url="ws://127.0.0.1:59999/api/voice/ws",
    )
    client = TestClient(app)

    with client.websocket_connect(
        "/ws/amuse",
        headers={"Authorization": f"Bearer {tok}", "X-Device-Id": "watch-1"},
    ) as ws:
        ws.send_text(json.dumps({"type": "session.start", "frame_ms": 20}))
        initial_ready = json.loads(ws.receive_text())
        assert initial_ready["type"] == "session.ready"
        assert initial_ready["target"] == "amuse"

        ws.send_text(json.dumps({"type": "session.start", "frame_ms": 20}))
        second_ready = json.loads(ws.receive_text())
        assert second_ready["type"] == "session.ready"
        assert second_ready["target"] == "amuse"
        assert second_ready["session_id"] == initial_ready["session_id"]

        assert len(captured_tasks) == 1
        task = captured_tasks[0]
        assert task._idle_timeout_secs is None
        assert task._idle_monitor_task is None
        assert not any(
            isinstance(obs, IdleFrameObserver) for obs in task._observer._observers
        )

    assert len(captured_tasks) == 1
