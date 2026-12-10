"""Amuse /api/voice/ws (noTts: true) client and Pipecat processor for /ws/amuse."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

import websockets
from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from wearable_bridge.config import (
    AMUSE_CHAT_ID,
    AMUSE_VOICE_WS_CONNECT_TIMEOUT_S,
    AMUSE_VOICE_WS_URL,
)
from wearable_bridge.held import HeldResultStore


def _extract_last_user_text(context: Any) -> str:
    """Return the latest non-empty user message text from an LLMContext."""
    if context is None:
        return ""
    try:
        messages = context.get_messages()
    except Exception:
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(p.get("text") or "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            joined = " ".join(p.strip() for p in parts if p.strip()).strip()
            if joined:
                return joined
    return ""


class AmuseVoiceWsClient:
    """Loopback WebSocket client for Amuse /api/voice/ws in noTts: true mode."""

    def __init__(
        self,
        *,
        url: str = AMUSE_VOICE_WS_URL,
        chat_id: int = AMUSE_CHAT_ID,
        connect_timeout_s: float = AMUSE_VOICE_WS_CONNECT_TIMEOUT_S,
        on_held_results: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None,
        on_background_result: Callable[[str, str], Awaitable[None]] | None = None,
        ws_connect: Any = None,
    ) -> None:
        self._url = url
        self._chat_id = chat_id
        self._connect_timeout_s = connect_timeout_s
        self._on_held_results = on_held_results
        self._on_background_result = on_background_result
        self._ws_connect = ws_connect or websockets.connect

        self._ws: Any = None
        self._recv_task: asyncio.Task[None] | None = None
        self._connect_lock = asyncio.Lock()
        self._turn_queue: asyncio.Queue[dict[str, Any]] | None = None
        self._cancelled = False
        self._closed = False
        self.session_id: str | None = None

    async def connect(self) -> None:
        """Connect to Amuse /api/voice/ws and negotiate start with noTts: true."""
        async with self._connect_lock:
            if self._closed:
                raise RuntimeError("AmuseVoiceWsClient is closed")
            if self._ws is not None:
                return

            ws = await asyncio.wait_for(
                self._ws_connect(self._url),
                timeout=self._connect_timeout_s,
            )
            try:
                await ws.send(
                    json.dumps(
                        {
                            "type": "start",
                            "chatId": self._chat_id,
                            "noTts": True,
                        }
                    )
                )
                ready_raw = await asyncio.wait_for(
                    ws.recv(),
                    timeout=self._connect_timeout_s,
                )
                ready = json.loads(ready_raw)
                if not isinstance(ready, dict) or ready.get("type") != "ready":
                    raise RuntimeError(f"Unexpected Amuse ready frame: {ready!r}")
                self.session_id = str(ready.get("sessionId") or "") or None
                held = ready.get("heldResults")
                if isinstance(held, list) and held and self._on_held_results is not None:
                    await self._on_held_results(held)
            except Exception:
                with suppress(Exception):
                    await ws.close()
                raise

            self._ws = ws
            self._recv_task = asyncio.create_task(self._recv_loop(ws))

    async def _recv_loop(self, ws: Any) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                mtype = msg.get("type")
                if mtype in ("text_delta", "turn_done", "error"):
                    q = self._turn_queue
                    if q is not None and not self._cancelled:
                        await q.put(msg)
                elif mtype == "background_result":
                    run_id = str(msg.get("runId") or f"run-{int(time.time())}")
                    summary = str(msg.get("summary") or "").strip()
                    if summary and self._on_background_result is not None:
                        await self._on_background_result(run_id, summary)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"amuse-ws: recv loop ended: {exc}")
        finally:
            if self._ws is ws:
                self._ws = None
            q = self._turn_queue
            if q is not None and not self._cancelled:
                await q.put({"type": "error", "message": "Amuse connection closed"})

    async def stream_text_turn(self, text: str):
        """Send text_turn (noTts: true) and yield Amuse events until turn_done or error."""
        self._cancelled = False
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._turn_queue = q
        try:
            await self.connect()
            ws = self._ws
            if ws is None:
                raise RuntimeError("Amuse WebSocket not connected")
            await ws.send(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": text,
                        "noTts": True,
                    }
                )
            )
            while not self._cancelled:
                msg = await q.get()
                yield msg
                if msg.get("type") in ("turn_done", "error"):
                    break
        finally:
            if self._turn_queue is q:
                self._turn_queue = None

    async def send_barge_in(self) -> None:
        """Mark active turn cancelled and forward barge_in to Amuse."""
        self._cancelled = True
        q = self._turn_queue
        if q is not None:
            while not q.empty():
                with suppress(asyncio.QueueEmpty):
                    q.get_nowait()
        ws = self._ws
        if ws is not None:
            with suppress(Exception):
                await ws.send(json.dumps({"type": "barge_in"}))

    async def close(self) -> None:
        """Close the loopback Amuse WebSocket and receiver task."""
        self._closed = True
        self._cancelled = True
        if self._recv_task is not None and not self._recv_task.done():
            self._recv_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._recv_task
        self._recv_task = None
        if self._ws is not None:
            with suppress(Exception):
                await self._ws.close()
            self._ws = None


class AmuseBridgeState:
    """Tracks live vs disconnected state and held.json persistence for an Amuse session."""

    def __init__(
        self,
        *,
        user_id: str,
        held_store: HeldResultStore,
        queue_tts: Callable[[str], Awaitable[None]],
        on_notify: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.user_id = user_id
        self.held_store = held_store
        self._queue_tts = queue_tts
        self._on_notify = on_notify
        self.alive = True

    def notify(self, payload: dict[str, Any]) -> None:
        if self._on_notify is not None:
            with suppress(Exception):
                self._on_notify(payload)

    async def handle_background_result(self, run_id: str, summary: str) -> bool:
        """Speak background_result if connected, else persist atomically to 0600 held.json."""
        if self.alive:
            try:
                self.notify({"type": "job", "status": "result", "job_id": run_id})
                await self._queue_tts(summary)
                return False
            except Exception as exc:
                logger.warning(f"amuse-ws: live background_result speak failed: {exc}")
                self.alive = False

        self.held_store.add(
            item_id=f"amuse-{run_id}",
            user_id=self.user_id,
            announce=f"While you were away, Amuse finished: {summary}",
            summary=summary,
            is_error=False,
            kind="amuse",
        )
        return True

    async def handle_ready_held_results(self, items: list[dict[str, Any]]) -> None:
        """Surface Amuse Postgres heldResults on connect, or persist to held.json if disconnected."""
        for item in items:
            if not isinstance(item, dict):
                continue
            summary = str(item.get("summary") or "").strip()
            if not summary:
                continue
            run_id = str(item.get("runId") or item.get("id") or f"held-{int(time.time())}")
            await self.handle_background_result(run_id, summary)


class AmuseVoiceWsLLM(FrameProcessor):
    """Pipecat FrameProcessor bridging LLMContextFrame turns to Amuse /api/voice/ws."""

    def __init__(
        self,
        *,
        client: AmuseVoiceWsClient,
        on_notify: Callable[[dict[str, Any]], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = client
        self._on_notify = on_notify
        self._turn_task: asyncio.Task[None] | None = None

    async def _cancel_turn(self, *, send_barge_in: bool = False) -> None:
        has_active_turn = self._turn_task is not None and not self._turn_task.done()
        if send_barge_in or has_active_turn:
            await self._client.send_barge_in()
        if has_active_turn and self._turn_task is not None:
            self._turn_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._turn_task
        self._turn_task = None

    async def _run_turn(self, user_text: str) -> None:
        emitted_any_text = False
        await self.push_frame(LLMFullResponseStartFrame())
        try:
            async for msg in self._client.stream_text_turn(user_text):
                mtype = msg.get("type")
                if mtype == "text_delta":
                    delta = str(msg.get("delta") or "")
                    if delta:
                        emitted_any_text = True
                        await self.push_frame(LLMTextFrame(text=delta))
                elif mtype == "turn_done":
                    run_id = msg.get("dispatchedRunId")
                    if run_id and self._on_notify is not None:
                        with suppress(Exception):
                            self._on_notify(
                                {
                                    "type": "job",
                                    "status": "running",
                                    "job_id": str(run_id),
                                }
                            )
                    # Fallback if turn_done carried text without prior text_delta chunks.
                    if not emitted_any_text:
                        full_text = str(msg.get("text") or "").strip()
                        if full_text:
                            emitted_any_text = True
                            await self.push_frame(LLMTextFrame(text=full_text))
                elif mtype == "error":
                    if not emitted_any_text:
                        err_msg = str(msg.get("message") or "Amuse voice turn failed.").strip()
                        await self.push_frame(LLMTextFrame(text=err_msg))
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"amuse-ws: turn error: {exc}")
            if not emitted_any_text:
                await self.push_frame(
                    LLMTextFrame(text="Amuse is unreachable right now.")
                )
        finally:
            await self.push_frame(LLMFullResponseEndFrame())

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            # Pre-connect in background so the first utterance hits an open WS.
            asyncio.create_task(self._connect_best_effort())
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            await self._cancel_turn(send_barge_in=True)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, EndFrame):
            await self._cancel_turn(send_barge_in=False)
            await self._client.close()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMContextFrame):
            user_text = _extract_last_user_text(frame.context)
            if not user_text:
                return
            await self._cancel_turn(send_barge_in=False)
            self._turn_task = asyncio.create_task(self._run_turn(user_text))
            return

        await self.push_frame(frame, direction)

    async def _connect_best_effort(self) -> None:
        with suppress(Exception):
            await self._client.connect()
