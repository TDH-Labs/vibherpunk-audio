"""Unit tests for Conversation Lane 3-tier failover, KV-cache ContextTrimmer,
streamed tool_call splitting, and tool-call deduplication."""
import asyncio
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault(
    "HERMES_VOICE_LOGDIR",
    str(Path(tempfile.gettempdir()) / "hv-lane-failover-logs"),
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp import web  # noqa: E402
from openai.types.chat.chat_completion_chunk import (  # noqa: E402
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from pipecat.frames.frames import (  # noqa: E402
    EndFrame,
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import PipelineRunner  # noqa: E402
from pipecat.pipeline.task import PipelineTask  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.services.llm_service import FunctionCallFromLLM  # noqa: E402

import hermes_voice as hv  # noqa: E402


def _dead_loopback_url() -> str:
    """Reserve and close an ephemeral loopback port so connect fails immediately."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


class _FrameCollector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.frames = []
        self.started = asyncio.Event()
        self.response_done = asyncio.Event()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append((frame, direction))
        if isinstance(frame, StartFrame):
            self.started.set()
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.response_done.set()
        await self.push_frame(frame, direction)


class TestContextTrimmer(unittest.TestCase):
    def test_preserves_at_high_water_and_compacts_cleanly(self):
        async def _run():
            # 44 messages under 16000 chars should remain untouched.
            msgs_44 = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
                for i in range(44)
            ]
            ctx = LLMContext(messages=list(msgs_44))
            trimmer = hv.ContextTrimmer(ctx)
            await trimmer.process_frame(
                LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM
            )
            self.assertEqual(len(ctx.get_messages()), 44)

            # Adding a 45th message compacts to <= 18 starting on "user".
            # Craft the tail so index -18 is "assistant" followed by "tool",
            # ensuring both orphaned roles are popped from the head.
            msgs_45 = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
                for i in range(27)
            ]
            # Tail of 18 elements: index 0 is assistant, index 1 is tool, index 2 is user.
            msgs_45.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "check_delegated_jobs", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
                ]
            )
            for j in range(16):
                msgs_45.append(
                    {"role": "user" if j % 2 == 0 else "assistant", "content": f"tail {j}"}
                )
            self.assertEqual(len(msgs_45), 45)
            ctx2 = LLMContext(messages=msgs_45)
            trimmer2 = hv.ContextTrimmer(ctx2)
            await trimmer2.process_frame(
                LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM
            )
            kept = ctx2.get_messages()
            self.assertLessEqual(len(kept), hv.ContextTrimmer.LOW_WATER_MESSAGES)
            self.assertGreater(len(kept), 0)
            self.assertEqual(kept[0]["role"], "user")
            self.assertNotIn(kept[0]["role"], ("tool", "assistant"))

            # High-water character threshold triggers compaction even when <= 44 msgs.
            msgs_big = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 1000}
                for i in range(20)
            ]
            ctx3 = LLMContext(messages=msgs_big)
            trimmer3 = hv.ContextTrimmer(ctx3)
            await trimmer3.process_frame(
                LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM
            )
            kept3 = ctx3.get_messages()
            self.assertLessEqual(len(kept3), hv.ContextTrimmer.LOW_WATER_MESSAGES)
            self.assertEqual(kept3[0]["role"], "user")

        asyncio.run(_run())


class TestLaneStreamAndTools(unittest.TestCase):
    def test_wrap_stream_splits_parallel_tool_calls(self):
        async def _run():
            tier = hv._make_tier(
                "mock", _dead_loopback_url(), "mock-model", "test-key", is_local=True
            )
            llm = hv.LaneLLMService(tiers=[tier])
            try:
                chunk = ChatCompletionChunk(
                    id="chunk-1",
                    created=1,
                    model="mock-model",
                    object="chat.completion.chunk",
                    choices=[
                        Choice(
                            index=0,
                            delta=ChoiceDelta(
                                tool_calls=[
                                    ChoiceDeltaToolCall(
                                        index=0,
                                        id="call_a",
                                        type="function",
                                        function=ChoiceDeltaToolCallFunction(
                                            name="delegate_to_hermes",
                                            arguments='{"task": "alpha"}',
                                        ),
                                    ),
                                    ChoiceDeltaToolCall(
                                        index=0,
                                        id="call_b",
                                        type="function",
                                        function=ChoiceDeltaToolCallFunction(
                                            name="check_delegated_jobs",
                                            arguments="{}",
                                        ),
                                    ),
                                ]
                            ),
                        )
                    ],
                )

                async def _src():
                    yield chunk

                out = [c async for c in llm._wrap_stream(_src())]
                self.assertEqual(len(out), 2)
                self.assertEqual(len(out[0].choices[0].delta.tool_calls), 1)
                self.assertEqual(len(out[1].choices[0].delta.tool_calls), 1)
                self.assertEqual(out[0].choices[0].delta.tool_calls[0].id, "call_a")
                self.assertEqual(out[0].choices[0].delta.tool_calls[0].index, 0)
                self.assertEqual(out[1].choices[0].delta.tool_calls[0].id, "call_b")
                self.assertEqual(out[1].choices[0].delta.tool_calls[0].index, 1)
            finally:
                await tier.client.close()

        asyncio.run(_run())

    def test_run_function_calls_dedups_and_suppresses_check_jobs(self):
        async def _run():
            tier = hv._make_tier(
                "mock", _dead_loopback_url(), "mock-model", "test-key", is_local=True
            )
            llm = hv.LaneLLMService(tiers=[tier])
            executed: list[tuple[str, dict]] = []
            delegate_ran = asyncio.Event()
            check_ran = asyncio.Event()

            async def _on_delegate(params):
                executed.append(("delegate_to_hermes", dict(params.arguments)))
                delegate_ran.set()
                await params.result_callback({"job_id": "1"})

            async def _on_check(params):
                executed.append(("check_delegated_jobs", dict(params.arguments)))
                check_ran.set()
                await params.result_callback({"jobs": []})

            llm.register_function("delegate_to_hermes", _on_delegate)
            llm.register_function("check_delegated_jobs", _on_check)
            collector = _FrameCollector()
            pipeline = Pipeline([llm, collector])
            task = PipelineTask(pipeline)
            runner_task = asyncio.create_task(PipelineRunner().run(task))
            ctx = LLMContext(messages=[])
            try:
                await asyncio.wait_for(collector.started.wait(), timeout=5.0)
                calls = [
                    FunctionCallFromLLM(
                        context=ctx,
                        tool_call_id="c1",
                        function_name="delegate_to_hermes",
                        arguments={"task": "check calendar", "n": 1},
                    ),
                    FunctionCallFromLLM(
                        context=ctx,
                        tool_call_id="c2",
                        function_name="delegate_to_hermes",
                        arguments={"n": 1, "task": "check calendar"},
                    ),
                    FunctionCallFromLLM(
                        context=ctx,
                        tool_call_id="c3",
                        function_name="check_delegated_jobs",
                        arguments={},
                    ),
                ]
                await llm.run_function_calls(calls)
                await asyncio.wait_for(delegate_ran.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                self.assertEqual(
                    executed,
                    [("delegate_to_hermes", {"task": "check calendar", "n": 1})],
                )

                executed.clear()
                check_ran.clear()
                check_only = [
                    FunctionCallFromLLM(
                        context=ctx,
                        tool_call_id="c4",
                        function_name="check_delegated_jobs",
                        arguments={},
                    ),
                    FunctionCallFromLLM(
                        context=ctx,
                        tool_call_id="c5",
                        function_name="check_delegated_jobs",
                        arguments={},
                    ),
                ]
                await llm.run_function_calls(check_only)
                await asyncio.wait_for(check_ran.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                self.assertEqual(executed, [("check_delegated_jobs", {})])
            finally:
                await task.queue_frame(EndFrame())
                await asyncio.wait_for(runner_task, timeout=5.0)
                await tier.client.close()

        asyncio.run(_run())


class TestLaneFailover(unittest.TestCase):
    def test_failover_streams_tokens_without_error_and_raises_when_all_dead(self):
        async def _run():
            received_payloads: list[dict] = []

            async def handle_chat(request: web.Request):
                body = await request.json()
                received_payloads.append(body)
                if not body.get("stream", True):
                    return web.json_response(
                        {
                            "id": "prewarm",
                            "object": "chat.completion",
                            "created": 1,
                            "model": body.get("model", "fallback"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                    )
                resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "text/event-stream"},
                )
                await resp.prepare(request)
                events = [
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "openai/gpt-oss-120b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "No "},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "openai/gpt-oss-120b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "worries."},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "openai/gpt-oss-120b",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    },
                ]
                for payload in events:
                    await resp.write(f"data: {json.dumps(payload)}\n\n".encode())
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            app = web.Application()
            app.router.add_post("/v1/chat/completions", handle_chat)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            session = hv.Session()
            session.open_turn()

            t1 = hv._make_tier(
                "mlx_local",
                _dead_loopback_url(),
                hv.LOCAL_GEMMA4_DIR,
                "mlx",
                connect_timeout=0.5,
                first_chunk_timeout=1.5,
                is_local=True,
            )
            t2 = hv._make_tier(
                "mtplx_local",
                _dead_loopback_url(),
                hv.MTPLX_GEMMA4_ID,
                "mtplx",
                connect_timeout=0.5,
                first_chunk_timeout=1.5,
                is_local=True,
            )
            t3 = hv._make_tier(
                "openrouter_cloud",
                f"http://127.0.0.1:{port}/v1",
                "openai/gpt-oss-120b",
                "test-or-key",
                extra_body={
                    "provider": {"order": ["groq", "cerebras"], "allow_fallbacks": False},
                    "reasoning": {"effort": "low"},
                },
                connect_timeout=2.0,
                first_chunk_timeout=4.0,
                max_retries=0,
                strip_reasoning_effort=True,
                is_local=False,
            )

            llm = hv.LaneLLMService(
                session=session,
                tiers=[t1, t2, t3],
                settings=hv.OpenAILLMService.Settings(
                    model=hv.LOCAL_GEMMA4_DIR,
                    system_instruction="Be concise.",
                ),
            )
            pushed_errors: list[tuple] = []

            async def _spy_push_error(*args, **kwargs):
                pushed_errors.append((args, kwargs))

            llm.push_error = _spy_push_error
            collector = _FrameCollector()

            try:
                # prewarm_lane_kv must NEVER hit non-local cloud tier t3.
                await hv.prewarm_lane_kv(llm, session)
                self.assertEqual(len(received_payloads), 0)
                self.assertTrue(
                    any(e["kind"] == "lane_prewarm_skipped" for e in session.events)
                )

                ctx = LLMContext(
                    messages=[{"role": "user", "content": "Say hi."}],
                )
                stream = await llm.get_chat_completions(ctx)
                tokens = []
                async for ch in stream:
                    if ch.choices and ch.choices[0].delta and ch.choices[0].delta.content:
                        tokens.append(ch.choices[0].delta.content)

                self.assertEqual("".join(tokens), "No worries.")
                self.assertEqual(pushed_errors, [])
                self.assertFalse(
                    any(isinstance(f, ErrorFrame) for f, _ in collector.frames)
                )
                misses = [e for e in session.events if e["kind"] == "lane_tier_miss"]
                fallbacks = [e for e in session.events if e["kind"] == "lane_fallback"]
                self.assertEqual(len(misses), 2)
                self.assertEqual(misses[0]["failed_tier"], "mlx_local")
                self.assertEqual(misses[0]["next_tier"], "mtplx_local")
                self.assertEqual(misses[1]["failed_tier"], "mtplx_local")
                self.assertEqual(misses[1]["next_tier"], "openrouter_cloud")
                self.assertEqual(len(fallbacks), 1)
                self.assertEqual(fallbacks[0]["from_tier"], "mtplx_local")
                self.assertEqual(fallbacks[0]["to_model"], "openai/gpt-oss-120b")
                self.assertEqual(session.turn["lane_tier"], "openrouter_cloud")
                self.assertEqual(
                    session.turn["lane_model_used"], "openai/gpt-oss-120b"
                )

                # Also verify full PipelineTask path emits LLMTextFrame without ErrorFrame.
                pipeline = Pipeline([llm, collector])
                task = PipelineTask(pipeline)
                runner_task = asyncio.create_task(PipelineRunner().run(task))
                await task.queue_frame(LLMContextFrame(ctx))
                await asyncio.wait_for(collector.response_done.wait(), timeout=5.0)
                await task.queue_frame(EndFrame())
                await asyncio.wait_for(runner_task, timeout=5.0)
                self.assertEqual(pushed_errors, [])
                text_out = "".join(
                    f.text
                    for f, _ in collector.frames
                    if isinstance(f, LLMTextFrame)
                )
                self.assertEqual(text_out, "No worries.")
                self.assertFalse(
                    any(isinstance(f, ErrorFrame) for f, _ in collector.frames)
                )

                # When every tier is dead, get_chat_completions raises.
                dead_only = hv.LaneLLMService(
                    session=session,
                    tiers=[t1, t2],
                    settings=hv.OpenAILLMService.Settings(
                        model=hv.LOCAL_GEMMA4_DIR,
                        system_instruction="Be concise.",
                    ),
                )
                with self.assertRaises(Exception):
                    await dead_only.get_chat_completions(ctx)
            finally:
                await t1.client.close()
                await t2.client.close()
                await t3.client.close()
                await runner.cleanup()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
