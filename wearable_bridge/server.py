"""FastAPI + Pipecat FastAPIWebsocketTransport server for Vibherpunk Audio wearable bridge."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from wearable_bridge.amuse_voice import (
    AmuseBridgeState,
    AmuseVoiceWsClient,
    AmuseVoiceWsLLM,
)
from wearable_bridge.auth import AuthenticatedDevice, TokenStore, load_token_store
from wearable_bridge.config import (
    AMUSE_VOICE_WS_URL,
    BIND_HOST,
    BIND_PORT,
    DEFAULT_FRAME_MS,
    DISCONNECT_DRAIN_TIMEOUT_S,
    DOWNLINK_SAMPLE_RATE,
    HELD_FILE,
    OUTBOUND_CALLBACK_TOKEN_FILE,
    PERF_BAR,
    PERF_BRIDGE_WARM_P95_S,
    PERF_HARD_MAX_S,
    SESSION_START_NEGOTIATION_TIMEOUT_S,
    TOKENS_FILE,
    UPLINK_SAMPLE_RATE,
)
from wearable_bridge.held import HeldResultStore
from wearable_bridge.phone_handoff import (
    CallOutcomeCoordinator,
    PhoneHandoffController,
    PhoneHandoffGate,
    ensure_callback_secret,
    verify_callback_bearer,
)
from wearable_bridge.protocol import (
    LockedWebSocket,
    WearableOpusFrameSerializer,
    negotiate_frame_ms,
)
from wearable_bridge.services import (
    WearableASRService,
    WearableControlTap,
    _ensure_hermes_voice_imported,
    build_wearable_tts,
    create_wearable_bridge_and_llm,
)


def _compute_p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(0.95 * len(ordered) + 0.999999) - 1))
    return ordered[idx]


class WearableSessionRegistry:
    """Tracks active wearable sessions and warm latency telemetry."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.by_user: dict[str, Any] = {}
        self.warm_latencies_s: deque[float] = deque(maxlen=200)

    def register(self, session_id: str, user_id: str, bridge: Any) -> None:
        self.sessions[session_id] = {
            "session_id": session_id,
            "user_id": user_id,
            "started_at": time.time(),
        }
        self.by_user[user_id] = bridge

    def unregister(self, session_id: str, user_id: str, bridge: Any) -> None:
        self.sessions.pop(session_id, None)
        if self.by_user.get(user_id) is bridge:
            self.by_user.pop(user_id, None)

    def lookup_bridge(self, user_id: str) -> Any | None:
        return self.by_user.get(user_id)

    def record_latency(self, seconds: float) -> None:
        self.warm_latencies_s.append(seconds)

    def metrics_snapshot(self) -> dict[str, Any]:
        vals = list(self.warm_latencies_s)
        return {
            "count": len(vals),
            "p95_s": round(_compute_p95(vals), 3) if vals else None,
            "max_s": round(max(vals), 3) if vals else None,
            "target_warm_p95_s": PERF_BRIDGE_WARM_P95_S,
            "hard_max_s": PERF_HARD_MAX_S,
        }


async def _negotiate_session_start(
    websocket: WebSocket,
) -> tuple[int, str | None]:
    """Wait briefly for initial session.start JSON message to negotiate frame_ms and resume_session_id."""
    try:
        raw = await asyncio.wait_for(
            websocket.receive(),
            timeout=SESSION_START_NEGOTIATION_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        return DEFAULT_FRAME_MS, None
    except Exception:
        return DEFAULT_FRAME_MS, None

    text = raw.get("text")
    if not text:
        return DEFAULT_FRAME_MS, None
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        return DEFAULT_FRAME_MS, None
    if not isinstance(msg, dict) or msg.get("type") != "session.start":
        return DEFAULT_FRAME_MS, None

    frame_ms = negotiate_frame_ms(msg.get("frame_ms"))
    resume_id = msg.get("resume_session_id")
    if resume_id is not None:
        resume_id = str(resume_id).strip() or None
    return frame_ms, resume_id


def create_app(
    *,
    tokens_path: Path | None = None,
    held_path: Path | None = None,
    callback_secret_path: Path | None = None,
    amuse_ws_url: str | None = None,
) -> FastAPI:
    """Build the FastAPI application for the Vibherpunk Audio wearable bridge."""
    token_store: TokenStore = load_token_store(tokens_path or TOKENS_FILE)
    held_store = HeldResultStore(held_path or HELD_FILE)
    registry = WearableSessionRegistry()
    secret_file = callback_secret_path or OUTBOUND_CALLBACK_TOKEN_FILE
    call_coordinator = CallOutcomeCoordinator(
        held_store=held_store,
        callback_secret_fn=lambda: ensure_callback_secret(secret_file),
    )
    # Ensure callback-secret exists at boot so voice-live accepts completionCallbackUrl.
    call_coordinator.callback_secret()
    call_coordinator.set_memory_store_factory(
        lambda: _ensure_hermes_voice_imported().build_memory_store()
    )
    # Pre-warm hermes_voice imports so the first WS handshake negotiates immediately.
    _ensure_hermes_voice_imported()

    app = FastAPI(title="Vibherpunk Audio Wearable Bridge")
    app.state.call_coordinator = call_coordinator

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "wearable_bridge",
            "perf_bar": PERF_BAR,
            "active_sessions": len(registry.sessions),
            "latency": registry.metrics_snapshot(),
        }

    @app.post("/internal/call-complete")
    async def internal_call_complete(request: Request) -> dict[str, Any]:
        if not verify_callback_bearer(
            request.headers.get("authorization"),
            call_coordinator.callback_secret(),
        ):
            raise HTTPException(status_code=403, detail="Forbidden")
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON")
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        return await call_coordinator.handle_callback(payload)

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        auth_header = websocket.headers.get("authorization")
        device_header = websocket.headers.get("x-device-id")
        auth: AuthenticatedDevice | None = token_store.authenticate(
            auth_header, device_header
        )
        if auth is None:
            raise HTTPException(status_code=403, detail="Forbidden")

        await websocket.accept()
        locked_ws = LockedWebSocket(websocket)
        frame_ms, resume_session_id = await _negotiate_session_start(websocket)
        session_id = resume_session_id or f"wb-{uuid.uuid4().hex[:12]}"

        hv = _ensure_hermes_voice_imported()
        memory_store = hv.build_memory_store()
        digest_writer = hv.build_digest_writer(memory_store)

        bg_tasks: set[asyncio.Task[Any]] = set()
        runtime_refs: dict[str, Any] = {"task": None, "context": None}

        def emit_json(payload: dict[str, Any]) -> None:
            task = asyncio.create_task(locked_ws.send_json(payload))
            bg_tasks.add(task)
            task.add_done_callback(bg_tasks.discard)

        async def queue_tts(text: str) -> None:
            t = runtime_refs.get("task")
            if t is not None and text.strip():
                await t.queue_frame(TTSSpeakFrame(text=text))

        def inject_context(fenced_text: str) -> None:
            ctx = runtime_refs.get("context")
            if ctx is not None and fenced_text.strip():
                ctx.add_message({"role": "system", "content": fenced_text})

        phone_controller = PhoneHandoffController(
            session_id=session_id,
            user_id=auth.user_id,
            device_id=auth.device_id,
            emit_json=emit_json,
            queue_tts=queue_tts,
            inject_context=inject_context,
            coordinator=call_coordinator,
            memory_store=memory_store,
        )

        async def handle_control(msg: dict[str, Any]) -> None:
            msg_type = str(msg.get("type", ""))
            if msg_type in ("call.approve", "call.reject"):
                await phone_controller.handle_watch_decision(msg)
            elif msg_type.startswith("call."):
                logger.info(f"wearable: control event {msg_type} received")
            elif msg_type == "session.start":
                await locked_ws.send_json(
                    {
                        "type": "session.ready",
                        "session_id": session_id,
                        "user_id": auth.user_id,
                        "device_id": auth.device_id,
                        "frame_ms": frame_ms,
                        "sample_rate_in": UPLINK_SAMPLE_RATE,
                        "sample_rate_out": DOWNLINK_SAMPLE_RATE,
                        "utterance_id": serializer.current_utterance_id,
                        "perf_bar": PERF_BAR,
                    }
                )

        serializer = WearableOpusFrameSerializer(
            frame_ms=frame_ms,
            locked_ws=locked_ws,
            on_control_message=handle_control,
        )

        await locked_ws.send_json(
            {
                "type": "session.ready",
                "session_id": session_id,
                "user_id": auth.user_id,
                "device_id": auth.device_id,
                "frame_ms": frame_ms,
                "sample_rate_in": UPLINK_SAMPLE_RATE,
                "sample_rate_out": DOWNLINK_SAMPLE_RATE,
                "utterance_id": serializer.current_utterance_id,
                "perf_bar": PERF_BAR,
            }
        )

        _, context, bridge, llm = create_wearable_bridge_and_llm(
            session_id=session_id,
            user_id=auth.user_id,
            device_id=auth.device_id,
            memory_store=memory_store,
            held_store=held_store,
            on_notify=emit_json,
            active_sessions_lookup=registry.lookup_bridge,
            phone_controller=phone_controller,
        )
        runtime_refs["context"] = context
        registry.register(session_id, auth.user_id, bridge)

        asr = WearableASRService()
        phone_gate = PhoneHandoffGate(
            controller=phone_controller,
            rms_provider=lambda: asr.last_rms,
        )
        tts = build_wearable_tts()
        control_tap = WearableControlTap(
            emit_json=emit_json,
            serializer=serializer,
            on_turn_latency=registry.record_latency,
        )

        user_params = LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                sample_rate=UPLINK_SAMPLE_RATE,
                params=VADParams(stop_secs=hv.VAD_STOP_SECS),
            )
        )
        aggregators = LLMContextAggregatorPair(context, user_params=user_params)

        transport = FastAPIWebsocketTransport(
            websocket=locked_ws,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=UPLINK_SAMPLE_RATE,
                audio_out_sample_rate=DOWNLINK_SAMPLE_RATE,
                audio_out_10ms_chunks=frame_ms // 10,
                fixed_audio_packet_size=None,
                serializer=serializer,
            ),
        )

        tap_kw = {
            "memory_store": memory_store,
            "session_id": session_id,
            "device_id": auth.device_id,
            "memory_user_id": auth.user_id,
        }

        pipeline = Pipeline(
            [
                transport.input(),
                asr,
                hv.TranscriptionTap(hv.SESSION, **tap_kw),
                phone_gate,
                aggregators.user(),
                hv.TurnTap(hv.SESSION),
                hv.SpokenFailureAnnouncer(hv.SESSION),
                llm,
                hv.TextTap(hv.SESSION, **tap_kw),
                tts,
                hv.LeadingSilenceTrimmer(),
                hv.TrailingSilenceTrimmer(),
                control_tap,
                transport.output(),
                aggregators.assistant(),
                hv.ContextTrimmer(context),
            ]
        )

        # Phone relay holds a persistent WSS session across idle wrist periods;
        # disable Pipecat's 300 s idle cancel so OkHttp ping keepalives and
        # on_client_disconnected govern lifecycle instead of 5-minute reconnect churn.
        task = PipelineTask(
            pipeline,
            idle_timeout_secs=None,
            params=PipelineParams(
                audio_in_sample_rate=UPLINK_SAMPLE_RATE,
                audio_out_sample_rate=DOWNLINK_SAMPLE_RATE,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
        )
        runtime_refs["task"] = task
        bridge.attach_worker(task)
        runner = PipelineRunner(handle_sigint=False)
        runner_task = asyncio.create_task(runner.run(task))

        @transport.event_handler("on_client_connected")
        async def _on_connected(_transport: Any, _client: Any) -> None:
            held_items = held_store.pop_for_user(auth.user_id)
            for item in held_items:
                extra = item.get("extra") if isinstance(item.get("extra"), dict) else {}
                fenced = str(extra.get("fenced_context") or "").strip()
                if fenced:
                    inject_context(fenced)
                announce = str(item.get("announce") or "").strip()
                if announce:
                    await phone_controller.wait_for_vad_idle()
                    await task.queue_frame(TTSSpeakFrame(text=announce))

        @transport.event_handler("on_client_disconnected")
        async def _on_disconnected(_transport: Any, _client: Any) -> None:
            bridge.alive = False
            await task.queue_frame(EndFrame())
            try:
                await asyncio.wait_for(
                    asyncio.shield(runner_task),
                    timeout=DISCONNECT_DRAIN_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"wearable: drain timeout ({DISCONNECT_DRAIN_TIMEOUT_S}s) for {session_id}; force-canceling"
                )
                await task.cancel()

        try:
            await runner_task
        except WebSocketDisconnect:
            bridge.alive = False
            await task.queue_frame(EndFrame())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"wearable: pipeline error in {session_id}: {exc}")
        finally:
            bridge.alive = False
            await phone_controller.close()
            registry.unregister(session_id, auth.user_id, bridge)
            with suppress(Exception):
                await asr.close()
            if digest_writer is not None:
                with suppress(Exception):
                    await digest_writer.write_session_digest(
                        session_id=session_id,
                        user_id=auth.user_id,
                    )
            for t in list(bg_tasks):
                t.cancel()
            await locked_ws.close()

    @app.websocket("/ws/amuse")
    async def ws_amuse_endpoint(websocket: WebSocket) -> None:
        auth_header = websocket.headers.get("authorization")
        device_header = websocket.headers.get("x-device-id")
        auth: AuthenticatedDevice | None = token_store.authenticate(
            auth_header, device_header
        )
        if auth is None:
            raise HTTPException(status_code=403, detail="Forbidden")

        await websocket.accept()
        locked_ws = LockedWebSocket(websocket)
        frame_ms, resume_session_id = await _negotiate_session_start(websocket)
        session_id = resume_session_id or f"wb-amuse-{uuid.uuid4().hex[:12]}"

        hv = _ensure_hermes_voice_imported()
        bg_tasks: set[asyncio.Task[Any]] = set()
        runtime_refs: dict[str, Any] = {"task": None}

        def emit_json(payload: dict[str, Any]) -> None:
            task = asyncio.create_task(locked_ws.send_json(payload))
            bg_tasks.add(task)
            task.add_done_callback(bg_tasks.discard)

        async def queue_tts(text: str) -> None:
            t = runtime_refs.get("task")
            if t is not None and text.strip():
                await t.queue_frame(TTSSpeakFrame(text=text))

        async def handle_control(msg: dict[str, Any]) -> None:
            msg_type = str(msg.get("type", ""))
            if msg_type == "session.start":
                await locked_ws.send_json(
                    {
                        "type": "session.ready",
                        "target": "amuse",
                        "session_id": session_id,
                        "user_id": auth.user_id,
                        "device_id": auth.device_id,
                        "frame_ms": frame_ms,
                        "sample_rate_in": UPLINK_SAMPLE_RATE,
                        "sample_rate_out": DOWNLINK_SAMPLE_RATE,
                        "perf_bar": PERF_BAR,
                    }
                )

        serializer = WearableOpusFrameSerializer(
            frame_ms=frame_ms,
            locked_ws=locked_ws,
            on_control_message=handle_control,
        )

        await locked_ws.send_json(
            {
                "type": "session.ready",
                "target": "amuse",
                "session_id": session_id,
                "user_id": auth.user_id,
                "device_id": auth.device_id,
                "frame_ms": frame_ms,
                "sample_rate_in": UPLINK_SAMPLE_RATE,
                "sample_rate_out": DOWNLINK_SAMPLE_RATE,
                "utterance_id": serializer.current_utterance_id,
                "perf_bar": PERF_BAR,
            }
        )

        amuse_state = AmuseBridgeState(
            user_id=auth.user_id,
            held_store=held_store,
            queue_tts=queue_tts,
            on_notify=emit_json,
        )
        amuse_client = AmuseVoiceWsClient(
            url=amuse_ws_url or AMUSE_VOICE_WS_URL,
            on_held_results=amuse_state.handle_ready_held_results,
            on_background_result=amuse_state.handle_background_result,
        )
        amuse_llm = AmuseVoiceWsLLM(
            client=amuse_client,
            on_notify=emit_json,
        )
        registry.register(session_id, auth.user_id, amuse_state)

        asr = WearableASRService()
        tts = build_wearable_tts()
        control_tap = WearableControlTap(
            emit_json=emit_json,
            serializer=serializer,
            on_turn_latency=registry.record_latency,
        )

        context = LLMContext(messages=[])
        user_params = LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                sample_rate=UPLINK_SAMPLE_RATE,
                params=VADParams(stop_secs=hv.VAD_STOP_SECS),
            )
        )
        aggregators = LLMContextAggregatorPair(context, user_params=user_params)

        transport = FastAPIWebsocketTransport(
            websocket=locked_ws,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=UPLINK_SAMPLE_RATE,
                audio_out_sample_rate=DOWNLINK_SAMPLE_RATE,
                audio_out_10ms_chunks=frame_ms // 10,
                fixed_audio_packet_size=None,
                serializer=serializer,
            ),
        )

        pipeline = Pipeline(
            [
                transport.input(),
                asr,
                aggregators.user(),
                amuse_llm,
                tts,
                hv.LeadingSilenceTrimmer(),
                hv.TrailingSilenceTrimmer(),
                control_tap,
                transport.output(),
                aggregators.assistant(),
                hv.ContextTrimmer(context),
            ]
        )

        # Phone relay holds a persistent WSS session across idle wrist periods;
        # disable Pipecat's 300 s idle cancel so OkHttp ping keepalives and
        # on_client_disconnected govern lifecycle instead of 5-minute reconnect churn.
        task = PipelineTask(
            pipeline,
            idle_timeout_secs=None,
            params=PipelineParams(
                audio_in_sample_rate=UPLINK_SAMPLE_RATE,
                audio_out_sample_rate=DOWNLINK_SAMPLE_RATE,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
        )
        runtime_refs["task"] = task
        runner = PipelineRunner(handle_sigint=False)
        runner_task = asyncio.create_task(runner.run(task))

        @transport.event_handler("on_client_connected")
        async def _on_amuse_connected(_transport: Any, _client: Any) -> None:
            held_items = held_store.pop_for_user(auth.user_id)
            for item in held_items:
                announce = str(item.get("announce") or "").strip()
                if announce:
                    await task.queue_frame(TTSSpeakFrame(text=announce))

        @transport.event_handler("on_client_disconnected")
        async def _on_amuse_disconnected(_transport: Any, _client: Any) -> None:
            amuse_state.alive = False
            await task.queue_frame(EndFrame())
            try:
                await asyncio.wait_for(
                    asyncio.shield(runner_task),
                    timeout=DISCONNECT_DRAIN_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"wearable-amuse: drain timeout ({DISCONNECT_DRAIN_TIMEOUT_S}s) for {session_id}; force-canceling"
                )
                await task.cancel()

        try:
            await runner_task
        except WebSocketDisconnect:
            amuse_state.alive = False
            await task.queue_frame(EndFrame())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"wearable-amuse: pipeline error in {session_id}: {exc}")
        finally:
            amuse_state.alive = False
            registry.unregister(session_id, auth.user_id, amuse_state)
            with suppress(Exception):
                await asr.close()
            with suppress(Exception):
                await amuse_client.close()
            for t in list(bg_tasks):
                t.cancel()
            await locked_ws.close()

    return app


app = create_app()


def main() -> None:
    uvicorn.run(
        app,
        host=BIND_HOST,
        port=BIND_PORT,
        log_level=os.environ.get("WEARABLE_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
