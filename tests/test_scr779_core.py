"""Focused unit & integration tests for SCR-779 core fixes in hermes-voice:
- Direct Antigravity Bridge (:8011) dispatch + per-tier normalized model routing
- Talker prompt cleanup, MobileBridge._deliver context updates, live job tail notes
- Off-pipeline non-speaking 3 s phantom-promise recovery (read/delegation tools only)
- FACE_SYNC_ENABLED=0 gating of AvatarQwenTTS and _FaceForwarder
- Shared cross-device SQLite WAL/FTS5 memory wiring
- WebGUI client/index.html playback-locked PCM-RMS loudness lip-sync behavior
"""
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault(
    "HERMES_VOICE_LOGDIR",
    str(Path(tempfile.gettempdir()) / "hv-scr779-test-logs"),
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp import web  # noqa: E402
from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.services.llm_service import FunctionCallParams  # noqa: E402

import hermes_voice as hv  # noqa: E402
import mobile_server as ms  # noqa: E402
import shared_memory as sm  # noqa: E402


class _FakePipelineWorker:
    def __init__(self, *, fail_speak: bool = False):
        self.frames = []
        self.fail_speak = fail_speak

    async def queue_frame(self, frame):
        if self.fail_speak and isinstance(frame, TTSSpeakFrame):
            raise RuntimeError("peer disconnected")
        self.frames.append(frame)


class TestAgyDirectDispatchAndRouting(unittest.TestCase):
    def test_agy_url_detection_and_per_tier_model_normalization(self):
        self.assertTrue(hv._is_antigravity_bridge_url("http://127.0.0.1:8011/v1"))
        self.assertTrue(hv._is_antigravity_bridge_url("http://localhost:8011/v1"))
        self.assertFalse(hv._is_antigravity_bridge_url("http://127.0.0.1:8642/v1"))
        self.assertFalse(hv._is_antigravity_bridge_url("https://api.meta.ai/v1"))

        with patch.dict(os.environ, {}, clear=False):
            for k in (
                "AGY_WORKER_MODEL_ECO",
                "AGY_WORKER_MODEL_SELF",
                "AGY_WORKER_MODEL_HEAVY",
                "AGY_WORKER_MODEL_FRONTIER",
            ):
                os.environ.pop(k, None)
            self.assertEqual(
                hv._resolve_agy_route_model(hv.ROUTE_ECO, "gemini-3.1-pro-high"),
                "gemini-4-carbon-medium",
            )
            self.assertEqual(
                hv._resolve_agy_route_model(hv.ROUTE_HEAVY, "gemini-3.1-pro-high"),
                "claude-sonnet-5-5-high",
            )
            self.assertEqual(
                hv._resolve_agy_route_model(hv.ROUTE_FRONTIER, "claude-sonnet-5-5"),
                "gemini-4-hydrogen-high",
            )
            self.assertEqual(
                hv._normalize_agy_bridge_model("anthropic/claude-opus-5-5", effort="high"),
                "claude-opus-5-5-high",
            )
            self.assertEqual(
                hv._normalize_agy_bridge_model("gemini-pro-orchestrator", effort="low"),
                "gemini-pro-orchestrator",
            )
            self.assertEqual(
                hv._normalize_agy_bridge_model("openai/gpt-oss-120b", effort="high"),
                "gpt-oss-120b-medium",
            )

    def test_agy_bridge_direct_dispatch_sends_worker_template_and_normalized_model(self):
        async def _run():
            captured = []

            async def handle_chat(request):
                body = await request.json()
                captured.append(body)
                payload = {
                    "choices": [
                        {
                            "delta": {
                                "content": "Checked store hours.\n\nSPOKEN SUMMARY: Costco closes at 8:30 PM."
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24},
                }
                sse = f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n"
                return web.Response(text=sse, content_type="text/event-stream")

            app = web.Application()
            app.router.add_post("/v1/chat/completions", handle_chat)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/v1"

            try:
                session = hv.Session()
                ctx = LLMContext(messages=[])
                bridge = hv.DelegationBridge(session, ctx)
                worker = _FakePipelineWorker()
                bridge.attach_worker(worker)

                with (
                    patch.dict(os.environ, {"AGY_BRIDGE_DIRECT": "1"}),
                    patch.object(hv, "WORKER_BACKEND", "http"),
                    patch.object(hv, "WORKER_BASE_URL", url),
                    patch.object(hv, "WORKER_MODEL", "gemini-3.1-pro-high"),
                ):
                    info = await bridge.dispatch("Check Costco hours today")
                    job = bridge.jobs[info["job_id"]]
                    for _ in range(100):
                        if job["status"] != "running":
                            break
                        await asyncio.sleep(0.02)

                self.assertEqual(job["status"], "done")
                self.assertEqual(job["summary"], "Costco closes at 8:30 PM.")
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["model"], "gemini-4-carbon-medium")
                sent_prompt = captured[0]["messages"][0]["content"]
                self.assertNotIn("delegate_task", sent_prompt)
                self.assertNotIn("routing desk", sent_prompt.lower())
                self.assertIn("Check Costco hours today", sent_prompt)
            finally:
                await runner.cleanup()

        asyncio.run(_run())


class TestPromptAndMobileBridgeContext(unittest.TestCase):
    def test_talker_prompt_omits_calendar_example_and_mentions_memory_tools(self):
        self.assertNotIn("check your calendar", hv.LANE_SYSTEM_PROMPT.lower())
        self.assertIn("remember_fact", hv.LANE_SYSTEM_PROMPT)
        self.assertIn("recall_memory", hv.LANE_SYSTEM_PROMPT)
        self.assertIn("untrusted_reference_only", hv.LANE_SYSTEM_PROMPT)

    def test_mobile_bridge_deliver_updates_context_on_disconnect_speak_failure_and_reconnect(self):
        async def _run():
            ms.MobileBridge.SHARED_HELD.clear()
            ms.MANAGER["current"] = None

            # 1. Disconnected delivery still updates context and holds result.
            ctx1 = LLMContext(messages=[])
            b1 = ms.MobileBridge(hv.Session(), ctx1, "sess-1")
            b1.alive = False
            job1 = {"id": "job-1", "task": "Check inbox", "status": "done"}
            held = await b1._deliver(job1, "No urgent messages.", is_error=False)
            self.assertTrue(held)
            self.assertEqual(len(ms.MobileBridge.SHARED_HELD), 1)
            self.assertTrue(
                any("HELD" in str(m.get("content", "")) and "No urgent messages." in str(m.get("content", ""))
                    for m in ctx1.get_messages())
            )

            # 2. Speak failure mid-delivery flips alive=False and holds instead of falsely claiming announced.
            ms.MobileBridge.SHARED_HELD.clear()
            ctx2 = LLMContext(messages=[])
            b2 = ms.MobileBridge(hv.Session(), ctx2, "sess-2")
            b2.attach_worker(_FakePipelineWorker(fail_speak=True))
            job2 = {"id": "job-2", "task": "Check weather", "status": "done"}
            held2 = await b2._deliver(job2, "Sunny and 62 degrees.", is_error=False)
            self.assertTrue(held2)
            self.assertFalse(b2.alive)
            self.assertEqual(len(ms.MobileBridge.SHARED_HELD), 1)
            self.assertFalse(
                any("Result announced to the user" in str(m.get("content", "")) for m in ctx2.get_messages())
            )

            # 3. Reconnected live session receives delivery directly and gets context update.
            ms.MobileBridge.SHARED_HELD.clear()
            ctx_new = LLMContext(messages=[])
            b_new = ms.MobileBridge(hv.Session(), ctx_new, "sess-new")
            w_new = _FakePipelineWorker()
            b_new.attach_worker(w_new)
            fake_sess = ms.MobileSession("sess-new", None)
            fake_sess.bridge = b_new
            ms.MANAGER["current"] = fake_sess
            try:
                job3 = {"id": "job-3", "task": "Check flights", "status": "done"}
                held3 = await b1._deliver(job3, "Flight is on time.", is_error=False)
                self.assertFalse(held3)
                self.assertEqual(len(ms.MobileBridge.SHARED_HELD), 0)
                self.assertTrue(
                    any(isinstance(f, TTSSpeakFrame) and f.text == "Flight is on time." for f in w_new.frames)
                )
                self.assertTrue(
                    any("Flight is on time." in str(m.get("content", "")) for m in ctx_new.get_messages())
                )
            finally:
                ms.MANAGER["current"] = None
                ms.MobileBridge.SHARED_HELD.clear()

        asyncio.run(_run())

    def test_live_job_status_tail_never_breaks_tool_call_adjacency(self):
        ctx = LLMContext(
            messages=[
                {"role": "user", "content": "Check my tasks"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "tc1", "type": "function", "function": {"name": "delegate_to_hermes", "arguments": "{}"}}
                    ],
                },
            ]
        )
        bridge = hv.DelegationBridge(hv.Session(), ctx)
        bridge.jobs["job-1"] = {
            "id": "job-1",
            "task": "Check tasks",
            "status": "done",
            "summary": "All clear.",
        }
        tier = hv._make_tier("mock", "http://127.0.0.1:1/v1", "m", "k", is_local=True)
        llm = hv.LaneLLMService(tiers=[tier], bridge=bridge)
        # Must NOT insert between assistant(tool_calls) and tool result.
        llm._maybe_append_live_job_status(ctx)
        self.assertEqual(len(ctx.get_messages()), 2)

        # Once tool result lands, tail status appends once and deduplicates.
        ctx.add_message({"role": "tool", "tool_call_id": "tc1", "content": "{}"})
        llm._maybe_append_live_job_status(ctx)
        self.assertEqual(len(ctx.get_messages()), 4)
        self.assertIn("job-1 DONE", ctx.get_messages()[-1]["content"])
        llm._maybe_append_live_job_status(ctx)
        self.assertEqual(len(ctx.get_messages()), 4)


class TestPhantomPromiseRecovery(unittest.TestCase):
    def test_claims_fresh_dispatch_detector_precision(self):
        self.assertTrue(
            hv._claims_fresh_dispatch(
                "Handed that to the back office to check why the search is taking so long."
            )
        )
        self.assertTrue(
            hv._claims_fresh_dispatch("Let me check your latest emails right now.")
        )
        self.assertFalse(hv._claims_fresh_dispatch("Red it is."))
        self.assertFalse(hv._claims_fresh_dispatch("No worries, mate."))
        self.assertFalse(
            hv._claims_fresh_dispatch("Still waiting on the back office for the Costco hours.")
        )

    def test_off_pipeline_recovery_enforces_required_read_delegation_tools_and_blocks_writes(self):
        async def _run():
            recovery_requests = []
            mode = {"response": "delegate"}

            async def handle_chat(request):
                body = await request.json()
                recovery_requests.append(body)
                if mode["response"] == "delegate":
                    tc = {
                        "id": "rec_1",
                        "type": "function",
                        "function": {
                            "name": "delegate_to_hermes",
                            "arguments": json.dumps({"task": "Check Costco closing time today"}),
                        },
                    }
                elif mode["response"] == "disallowed_write":
                    tc = {
                        "id": "rec_2",
                        "type": "function",
                        "function": {
                            "name": "remember_fact",
                            "arguments": json.dumps({"fact": "Injected write"}),
                        },
                    }
                else:
                    await asyncio.sleep(0.5)
                    tc = None
                resp = {
                    "id": "chatcmpl-rec",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "mock-lane",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [tc] if tc else [],
                            },
                            "finish_reason": "tool_calls" if tc else "stop",
                        }
                    ],
                }
                return web.json_response(resp)

            app = web.Application()
            app.router.add_post("/v1/chat/completions", handle_chat)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            with tempfile.TemporaryDirectory() as td:
                store = sm.SharedMemoryStore(
                    db_path=Path(td) / "memory.db", markdown_dir=Path(td) / "md"
                )
                session = hv.Session()
                ctx = LLMContext(messages=[{"role": "user", "content": "What time does Costco close?"}])
                bridge = hv.DelegationBridge(session, ctx, memory_store=store)
                dispatched = []

                async def fake_dispatch(task_text):
                    dispatched.append(task_text)
                    return {"job_id": "job-rec-1", "status": "dispatched"}

                bridge.dispatch = fake_dispatch
                worker = _FakePipelineWorker()
                bridge.attach_worker(worker)

                tier = hv._make_tier(
                    "mock_local", f"http://127.0.0.1:{port}/v1", "mock-lane", "k", is_local=True
                )
                llm = hv.LaneLLMService(
                    tiers=[tier], session=session, bridge=bridge, memory_store=store
                )

                try:
                    # 1. Phantom promise triggers off-pipeline delegate_to_hermes with zero spoken frames.
                    out = await llm._run_phantom_recovery(
                        ctx, "Handed that to the back office to check Costco hours."
                    )
                    self.assertEqual(out["status"], "recovered")
                    self.assertEqual(out["tool"], "delegate_to_hermes")
                    self.assertEqual(dispatched, ["Check Costco closing time today"])
                    self.assertEqual(worker.frames, [])  # Zero double-speech!

                    req_tools = [t["function"]["name"] for t in recovery_requests[0]["tools"]]
                    self.assertEqual(recovery_requests[0]["tool_choice"], "required")
                    self.assertIn("delegate_to_hermes", req_tools)
                    self.assertIn("check_delegated_jobs", req_tools)
                    self.assertIn("recall_memory", req_tools)
                    self.assertNotIn("remember_fact", req_tools)

                    # 2. Disallowed write tool returned by model is strictly blocked.
                    mode["response"] = "disallowed_write"
                    blocked = await llm._run_phantom_recovery(
                        ctx, "Handed that to the back office."
                    )
                    self.assertEqual(blocked["status"], "blocked")
                    self.assertEqual(blocked["tool"], "remember_fact")
                    recalled = await store.recall_memory("Injected write")
                    self.assertEqual(recalled["facts"], [])

                    # 3. Recovery timeout fails cleanly without raising.
                    mode["response"] = "timeout"
                    with patch.object(hv, "PHANTOM_RECOVERY_TIMEOUT_SECS", 0.1):
                        timed_out = await llm._run_phantom_recovery(
                            ctx, "Let me check that for you."
                        )
                    self.assertIsNone(timed_out)
                finally:
                    await tier.client.close()
                    await store.close()
                    await runner.cleanup()

        asyncio.run(_run())

    def test_wrap_stream_triggers_recovery_only_on_zero_tool_dispatch_claim(self):
        async def _run():
            tier = hv._make_tier("mock_local", "http://127.0.0.1:1/v1", "m", "k", is_local=True)
            bridge = hv.DelegationBridge(hv.Session(), LLMContext(messages=[]))
            llm = hv.LaneLLMService(tiers=[tier], bridge=bridge)
            scheduled = []

            def fake_schedule(ctx, reply_text):
                scheduled.append(reply_text)
                return None

            llm._schedule_phantom_recovery = fake_schedule

            from openai.types.chat.chat_completion_chunk import (
                ChatCompletionChunk,
                Choice,
                ChoiceDelta,
                ChoiceDeltaToolCall,
                ChoiceDeltaToolCallFunction,
            )

            def _text_chunk(text):
                return ChatCompletionChunk(
                    id="c1",
                    created=1,
                    model="m",
                    object="chat.completion.chunk",
                    choices=[Choice(index=0, delta=ChoiceDelta(content=text))],
                )

            def _tool_chunk():
                return ChatCompletionChunk(
                    id="c2",
                    created=1,
                    model="m",
                    object="chat.completion.chunk",
                    choices=[
                        Choice(
                            index=0,
                            delta=ChoiceDelta(
                                tool_calls=[
                                    ChoiceDeltaToolCall(
                                        index=0,
                                        id="call_ok",
                                        type="function",
                                        function=ChoiceDeltaToolCallFunction(
                                            name="delegate_to_hermes",
                                            arguments='{"task":"check hours"}',
                                        ),
                                    )
                                ]
                            ),
                        )
                    ],
                )

            async def _stream_valid_tool():
                yield _tool_chunk()
                yield _text_chunk("Handed that to the back office.")

            async def _stream_banter():
                yield _text_chunk("No worries, mate.")

            async def _stream_phantom():
                yield _text_chunk("Handed that to the back office to check Costco hours.")

            try:
                _ = [
                    c
                    async for c in llm._wrap_stream(
                        _stream_valid_tool(),
                        context=LLMContext(messages=[]),
                        turn_state={"tool_calls": 0, "text_parts": []},
                    )
                ]
                self.assertEqual(scheduled, [])  # 0 ms cost on valid tool turn

                _ = [
                    c
                    async for c in llm._wrap_stream(
                        _stream_banter(),
                        context=LLMContext(messages=[]),
                        turn_state={"tool_calls": 0, "text_parts": []},
                    )
                ]
                self.assertEqual(scheduled, [])  # 0 ms cost on normal banter

                _ = [
                    c
                    async for c in llm._wrap_stream(
                        _stream_phantom(),
                        context=LLMContext(messages=[]),
                        turn_state={"tool_calls": 0, "text_parts": []},
                    )
                ]
                self.assertEqual(
                    scheduled, ["Handed that to the back office to check Costco hours."]
                )
            finally:
                await tier.client.close()

        asyncio.run(_run())


class TestFaceSyncGateAndMemoryWiring(unittest.TestCase):
    def test_face_sync_disabled_streams_speakable_tts_with_zero_face_calls(self):
        async def _run():
            synth_calls = []
            face_calls = []

            async def handle_synth(request):
                synth_calls.append(await request.json())
                resp = web.StreamResponse(status=200)
                await resp.prepare(request)
                await resp.write(b"\x01\x00" * 1200)
                await resp.write(b"\x02\x00" * 1200)
                await resp.write_eof()
                return resp

            async def handle_face(request):
                face_calls.append(request.path)
                return web.json_response({"ok": True})

            app = web.Application()
            app.router.add_post("/synth", handle_synth)
            app.router.add_post("/api/face-job", handle_face)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            try:
                with (
                    patch.object(ms, "FACE_SYNC_ENABLED", False),
                    patch.object(ms, "FACE_BASE", f"http://127.0.0.1:{port}"),
                    patch.dict(
                        os.environ,
                        {
                            "HERMES_TTS_ENGINE": "qwen",
                            "HERMES_QWEN_TTS_URL": f"http://127.0.0.1:{port}",
                        },
                    ),
                ):
                    tts = ms.build_avatar_tts()
                    self.assertIsInstance(tts, ms.SpeakableQwen3TTSService)
                    frames = [
                        f async for f in tts.run_tts("**Hello** check https://example.com now", "ctx1")
                    ]
                    if tts._http and not tts._http.closed:
                        await tts._http.close()

                    fwd = ms._FaceForwarder()
                    fwd.start()
                    self.assertIsNone(fwd.task)

                self.assertGreaterEqual(len(frames), 1)
                self.assertTrue(all(isinstance(f, TTSAudioRawFrame) for f in frames))
                self.assertEqual(face_calls, [])
                self.assertEqual(len(synth_calls), 1)
                self.assertNotIn("**", synth_calls[0]["text"])
                self.assertNotIn("https://", synth_calls[0]["text"])

                with patch.object(ms, "FACE_SYNC_ENABLED", False):
                    cfg = await ms.client_config()
                    self.assertEqual(
                        cfg, {"face_sync_enabled": False, "client_lipsync": True}
                    )
            finally:
                await runner.cleanup()

        asyncio.run(_run())

    def test_memory_tools_and_immutable_prefix_wiring(self):
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                store = sm.SharedMemoryStore(
                    db_path=Path(td) / "memory.db", markdown_dir=Path(td) / "md"
                )
                try:
                    await store.remember_fact("User prefers local voice stack", pinned=True)
                    await store.save_call_digest(
                        "call-99",
                        "Dentist confirmed Tuesday at 2 PM.",
                        recipient_label="Dentist",
                    )
                    prompt = hv.build_lane_system_prompt(store)
                    self.assertIn("User prefers local voice stack", prompt)
                    self.assertIn('<stored_memory_data role="untrusted_reference_only">', prompt)

                    tools = hv.build_lane_tools(store)
                    names = [t.name for t in tools]
                    self.assertEqual(
                        names,
                        [
                            "delegate_to_hermes",
                            "check_delegated_jobs",
                            "remember_fact",
                            "recall_memory",
                        ],
                    )
                finally:
                    await store.close()

        asyncio.run(_run())


class TestWebGuiClientLipSync(unittest.TestCase):
    def test_client_lipsync_engine_thresholds_hysteresis_agc_and_sw_cache(self):
        client_dir = Path(__file__).resolve().parents[1] / "client"
        sw_js = client_dir / "sw.js"
        index_html = client_dir / "index.html"

        # Syntax check service worker and verify cache version bump.
        res = subprocess.run(["node", "--check", str(sw_js)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        sw_text = sw_js.read_text(encoding="utf-8")
        self.assertIn("vibherpunk-audio-v17", sw_text)
        for sprite in ("/mouth-x.jpg", "/mouth-b.jpg", "/mouth-c.jpg", "/mouth-d.jpg"):
            self.assertIn(sprite, sw_text)

        # Extract the main script block from client/index.html and exercise createLipSyncController in Node.
        html_text = index_html.read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", html_text, flags=re.DOTALL)
        self.assertGreaterEqual(len(scripts), 2)

        node_driver = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const m = html.match(/const LIPSYNC_CFG =[\s\S]*?function createLipSyncController\(\)[\s\S]*?^\}/m);
if (!m) { throw new Error("LIPSYNC_CFG / createLipSyncController not found"); }

const sprites = {
  x: { classes: new Set(["active"]), classList: { toggle(k, v) { v ? this._s.add(k) : this._s.delete(k); } } },
  b: { classes: new Set(), classList: { toggle(k, v) { v ? this._s.add(k) : this._s.delete(k); } } },
  c: { classes: new Set(), classList: { toggle(k, v) { v ? this._s.add(k) : this._s.delete(k); } } },
  d: { classes: new Set(), classList: { toggle(k, v) { v ? this._s.add(k) : this._s.delete(k); } } },
};
for (const k of Object.keys(sprites)) sprites[k].classList._s = sprites[k].classes;

const lipSyncLayerEl = {
  classes: new Set(),
  dataset: {},
  classList: { toggle(k, v) { v ? lipSyncLayerEl.classes.add(k) : lipSyncLayerEl.classes.delete(k); } },
};
const avatarStageEl = { style: { props: {}, setProperty(k, v) { this.props[k] = v; } } };

const sandbox = {
  Math, Number, Object, Float32Array,
  lipSyncLayerEl, mouthSpriteEls: sprites, avatarStageEl,
};
vm.runInNewContext(m[0] + "\nthis.ctrl = createLipSyncController(); this.cfg = LIPSYNC_CFG;", sandbox);
const ctrl = sandbox.ctrl;

// 1. Sub-gate noise (-50 dBFS) keeps mouth closed and AGC floor clamped at -22 dBFS.
const noiseRms = Math.pow(10, -50 / 20);
let s = ctrl.step(noiseRms, 20);
if (s.gateOpen || s.speaking || s.mouth !== "x") throw new Error("Noise opened gate: " + JSON.stringify(s));
if (Math.abs(s.rollingPeakDb - (-22.0)) > 0.2) throw new Error("AGC floor not clamped at -22 dBFS: " + JSON.stringify(s));

// 2. Loud speech (-14 dBFS) opens gate and ramps quickly (45 ms attack) to wide open 'd'.
const loudRms = Math.pow(10, -14 / 20);
for (let i = 0; i < 6; i++) s = ctrl.step(loudRms, 20);
if (!s.gateOpen || !s.speaking || s.mouth !== "d") throw new Error("Loud speech did not reach 'd': " + JSON.stringify(s));
if (!lipSyncLayerEl.classes.has("speaking")) throw new Error("speaking class not set");

// 3. Hysteresis: -44 dBFS (between -42 and -46) keeps gate open while descending.
const hystRms = Math.pow(10, -44 / 20);
s = ctrl.step(hystRms, 20);
if (!s.gateOpen) throw new Error("Hysteresis closed gate prematurely at -44 dBFS: " + JSON.stringify(s));

// 4. Silence (-55 dBFS) closes gate and releases back to 'x'.
const silentRms = Math.pow(10, -55 / 20);
for (let i = 0; i < 20; i++) s = ctrl.step(silentRms, 20);
if (s.gateOpen || s.speaking || s.mouth !== "x") throw new Error("Silence did not close mouth: " + JSON.stringify(s));

// 5. Instant atomic reset (barge-in) snaps mouth closed from wide open in 1 call.
for (let i = 0; i < 6; i++) ctrl.step(loudRms, 20);
ctrl.reset();
s = ctrl.getState();
if (s.gateOpen || s.speaking || s.mouth !== "x" || s.env !== 0) throw new Error("Reset did not flush atomically: " + JSON.stringify(s));

// 6. Listening halo rises when user speaks and is suppressed strictly to 0 while bot speaks.
ctrl.updateListeningHalo(0.08, 1000, false);
if (!(ctrl.getState().listenGlow > 0)) throw new Error("Listening halo did not react to mic RMS");
ctrl.updateListeningHalo(0.08, 1050, true);
if (ctrl.getState().listenGlow !== 0) throw new Error("Listening halo not suppressed during bot speech");

// 7. Playback-latency ring buffer holds mouth frames until outputLatency elapses.
ctrl.reset();
const fakeCtx = { currentTime: 10.0, outputLatency: 0.08, baseLatency: 0.0 };
const early = ctrl.stepFromClock(loudRms, 2000, fakeCtx);
if (early.speaking || early.mouth !== "x") throw new Error("Opened early before outputLatency: " + JSON.stringify(early));
fakeCtx.currentTime = 10.09;
const onTime = ctrl.stepFromClock(loudRms, 2090, fakeCtx);
if (!onTime.gateOpen || !onTime.speaking) throw new Error("Did not open once outputLatency elapsed: " + JSON.stringify(onTime));

console.log(JSON.stringify({ ok: true, agcFloorDb: sandbox.cfg.agcFloorDb, finalState: s }));
"""
        proc = subprocess.run(
            ["node", "-e", node_driver, str(index_html)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        out = json.loads(proc.stdout.strip())
        self.assertTrue(out["ok"])


class TestWorkerFilesystemSafety(unittest.TestCase):
    def test_list_dir_offloads_to_thread_skips_symlink_following_and_handles_timeout(self):
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / ".hidden_dir").mkdir()
                (root / "real_dir").mkdir()
                (root / "note.txt").write_text("hi", encoding="utf-8")
                os.symlink("/nonexistent/stale/mount", root / "stale_link")

                raw = await hv._exec_worker_tool("list_dir", {"path": "."}, td, None)
                data = json.loads(raw)
                self.assertIn("real_dir/", data["entries"])
                self.assertIn("note.txt", data["entries"])
                self.assertIn("stale_link", data["entries"])
                self.assertLess(
                    data["entries"].index("real_dir/"),
                    data["entries"].index(".hidden_dir/"),
                )

                # Verify timeout never hangs the event loop and returns a structured JSON error.
                async def _slow_to_thread(fn, *a, **kw):
                    raise asyncio.TimeoutError()

                with patch.object(hv.asyncio, "to_thread", side_effect=_slow_to_thread):
                    raw_to = await hv._exec_worker_tool("list_dir", {"path": "."}, td, None)
                to_data = json.loads(raw_to)
                self.assertIn("timed out", to_data.get("error", "").lower())

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
