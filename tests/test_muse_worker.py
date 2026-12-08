"""Unit tests for the direct Muse API back-office worker backend in hermes_voice."""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault(
    "HERMES_VOICE_LOGDIR",
    str(Path(tempfile.gettempdir()) / "hv-muse-worker-test-logs"),
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp import web  # noqa: E402
from pipecat.frames.frames import TTSSpeakFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402

import hermes_voice as hv  # noqa: E402


class _FakePipelineWorker:
    def __init__(self):
        self.frames = []

    async def queue_frame(self, frame):
        self.frames.append(frame)


class TestMuseAPIWorkerHelpers(unittest.TestCase):
    def test_resolve_worker_backend_defaults_and_precedence(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(hv._resolve_worker_backend(), "muse-api")

        with patch.dict(
            os.environ,
            {
                "HERMES_WORKER_BACKEND": "muse-api",
                "HERMES_WORKER_URL": "http://127.0.0.1:8011/v1",
            },
            clear=True,
        ):
            self.assertEqual(hv._resolve_worker_backend(), "muse-api")

        with patch.dict(
            os.environ,
            {"HERMES_WORKER_URL": "http://127.0.0.1:19999/v1"},
            clear=True,
        ):
            self.assertEqual(hv._resolve_worker_backend(), "http")

        with patch.dict(
            os.environ,
            {"HERMES_WORKER_URL": "https://api.meta.ai/v1"},
            clear=True,
        ):
            self.assertEqual(hv._resolve_worker_backend(), "muse-api")

        with patch.dict(
            os.environ, {"HERMES_WORKER_BACKEND": "http"}, clear=True
        ):
            self.assertEqual(hv._resolve_worker_backend(), "http")

    def test_build_muse_api_payload_is_compact_and_handles_endpoints(self):
        msgs = [
            {"role": "system", "content": hv.MUSE_API_SYSTEM_PROMPT.format(workspace="/tmp", now="2026-12-07")},
            {"role": "user", "content": hv.WORKER_DISPATCH_TEMPLATE.format(task="Check disk space")},
        ]
        meta_payload = hv._build_muse_api_payload(
            "muse-spark-1.3-contributor",
            msgs,
            base_url="https://api.meta.ai/v1",
            effort="low",
        )
        self.assertEqual(meta_payload["model"], "muse-spark-1.3-contributor")
        self.assertEqual(meta_payload["reasoning_effort"], "low")
        self.assertNotIn("reasoning", meta_payload)
        self.assertEqual(meta_payload["tool_choice"], "auto")
        self.assertTrue(meta_payload["parallel_tool_calls"])
        tool_names = [t["function"]["name"] for t in meta_payload["tools"]]
        self.assertEqual(
            tool_names,
            ["run_shell", "read_file", "write_file", "edit_file", "list_dir", "web_search", "web_fetch"],
        )
        # Keep the full step-1 payload lean (under 6 KB, ~1k tokens, vs ~180 KB in Muse CLI).
        self.assertLess(len(json.dumps(meta_payload)), 6000)

        or_payload = hv._build_muse_api_payload(
            "meta/muse-spark-1.3-contributor",
            msgs,
            base_url="https://openrouter.ai/api/v1",
            effort="medium",
            include_tools=False,
        )
        self.assertEqual(or_payload["reasoning"], {"effort": "medium"})
        self.assertNotIn("reasoning_effort", or_payload)
        self.assertNotIn("tools", or_payload)


class TestDelegationBridgeMuseAPI(unittest.TestCase):
    def test_dispatch_runs_multi_step_tool_loop_and_delivers_summary(self):
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                out_file = td_path / "proof.txt"
                seen_requests: list[dict] = []
                seen_auth: list[str] = []

                async def handle_chat(request: web.Request):
                    seen_auth.append(request.headers.get("Authorization", ""))
                    body = await request.json()
                    seen_requests.append(body)
                    step = len(seen_requests)
                    if step == 1:
                        return web.json_response(
                            {
                                "id": "chatcmpl-step1",
                                "object": "chat.completion",
                                "model": "muse-spark-1.3-contributor",
                                "choices": [
                                    {
                                        "index": 0,
                                        "finish_reason": "tool_calls",
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": "call_shell",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "run_shell",
                                                        "arguments": json.dumps({"command": "echo api-ok"}),
                                                    },
                                                },
                                                {
                                                    "id": "call_write",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "write_file",
                                                        "arguments": json.dumps(
                                                            {"path": str(out_file), "content": "hello-muse-api"}
                                                        ),
                                                    },
                                                },
                                            ],
                                        },
                                    }
                                ],
                                "usage": {"prompt_tokens": 920, "completion_tokens": 42},
                            }
                        )
                    if step == 2:
                        return web.json_response(
                            {
                                "id": "chatcmpl-step2",
                                "object": "chat.completion",
                                "model": "muse-spark-1.3-contributor",
                                "choices": [
                                    {
                                        "index": 0,
                                        "finish_reason": "tool_calls",
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": "call_edit",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "edit_file",
                                                        "arguments": json.dumps(
                                                            {
                                                                "path": str(out_file),
                                                                "old_text": "hello",
                                                                "new_text": "verified",
                                                            }
                                                        ),
                                                    },
                                                },
                                                {
                                                    "id": "call_read",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "list_dir",
                                                        "arguments": json.dumps({"path": "."}),
                                                    },
                                                },
                                            ],
                                        },
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": 1100,
                                    "completion_tokens": 50,
                                    "prompt_tokens_details": {"cached_tokens": 850},
                                },
                            }
                        )
                    return web.json_response(
                        {
                            "id": "chatcmpl-step3",
                            "object": "chat.completion",
                            "model": "muse-spark-1.3-contributor",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": (
                                            "Ran shell echo and verified file edit.\n\n"
                                            "SPOKEN SUMMARY: Shell returned api-ok and the proof file is updated."
                                        ),
                                    },
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 1240,
                                "completion_tokens": 35,
                                "prompt_tokens_details": {"cached_tokens": 1020},
                            },
                        }
                    )

                app = web.Application()
                app.router.add_post("/v1/chat/completions", handle_chat)
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = site._server.sockets[0].getsockname()[1]

                session = hv.Session()
                ctx = LLMContext(messages=[])
                bridge = hv.DelegationBridge(session, ctx)
                worker = _FakePipelineWorker()
                bridge.attach_worker(worker)

                try:
                    with (
                        patch.dict(os.environ, {"META_API_KEY": "test-meta-key"}, clear=False),
                        patch.object(hv, "WORKER_BACKEND", "muse-api"),
                        patch.object(hv, "MUSE_API_BASE_URL", f"http://127.0.0.1:{port}/v1"),
                        patch.object(hv, "WORKER_MODEL", "muse-spark-1.3-contributor"),
                        patch.object(hv, "WORKER_WORKSPACE", str(td_path)),
                        patch.object(hv, "MUSE_API_REASONING_EFFORT", ""),
                    ):
                        info = await bridge.dispatch("Run a shell check and write proof.txt")
                        job = bridge.jobs[info["job_id"]]
                        for _ in range(100):
                            if job["status"] != "running":
                                break
                            await asyncio.sleep(0.02)
                finally:
                    await runner.cleanup()

                self.assertEqual(job["status"], "done")
                self.assertEqual(
                    job["summary"], "Shell returned api-ok and the proof file is updated."
                )
                self.assertEqual(out_file.read_text(encoding="utf-8"), "verified-muse-api")
                self.assertEqual(len(seen_requests), 3)
                self.assertEqual(seen_auth[0], "Bearer test-meta-key")
                self.assertNotIn("delegate_task", seen_requests[0]["messages"][1]["content"])

                step2_tools = [
                    m for m in seen_requests[1]["messages"] if m.get("role") == "tool"
                ]
                self.assertEqual(len(step2_tools), 2)
                shell_res = json.loads(step2_tools[0]["content"])
                self.assertEqual(shell_res["exit_code"], 0)
                self.assertEqual(shell_res["stdout"].strip(), "api-ok")

                self.assertTrue(
                    any(
                        isinstance(f, TTSSpeakFrame)
                        and f.text == "Shell returned api-ok and the proof file is updated."
                        for f in worker.frames
                    )
                )

                done_events = [e for e in session.events if e["kind"] == "worker_done"]
                self.assertEqual(len(done_events), 1)
                ev = done_events[0]
                self.assertEqual(ev["backend"], "muse-api")
                self.assertEqual(ev["worker_model"], "muse-spark-1.3-contributor")
                self.assertEqual(ev["worker_wire_model"], "muse-spark-1.3-contributor")
                self.assertEqual(ev["worker_steps"], 3)
                self.assertEqual(ev["worker_prompt_tokens"], 3260)
                self.assertEqual(ev["worker_completion_tokens"], 127)
                self.assertEqual(ev["worker_cached_tokens"], 1870)
                self.assertEqual(
                    ev["worker_tools"], ["run_shell", "write_file", "edit_file", "list_dir"]
                )

        asyncio.run(_run())

    def test_dispatch_handles_missing_key_and_http_errors_cleanly(self):
        async def _run():
            session = hv.Session()
            ctx = LLMContext(messages=[])
            bridge = hv.DelegationBridge(session, ctx)
            worker = _FakePipelineWorker()
            bridge.attach_worker(worker)

            with (
                patch.object(hv, "WORKER_BACKEND", "muse-api"),
                patch.object(hv, "MUSE_API_BASE_URL", "https://api.meta.ai/v1"),
                patch.object(hv, "_resolve_muse_api_key", return_value=""),
            ):
                info = await bridge.dispatch("Check something")
                job = bridge.jobs[info["job_id"]]
                for _ in range(50):
                    if job["status"] != "running":
                        break
                    await asyncio.sleep(0.02)

            self.assertEqual(job["status"], "error")
            self.assertIn("Muse API key not configured", job["error"])
            self.assertTrue(
                any(
                    isinstance(f, TTSSpeakFrame) and f.text == hv.WORKER_DOWN_MESSAGE
                    for f in worker.frames
                )
            )

        asyncio.run(_run())

    def test_web_fetch_strips_html_and_rejects_non_http_schemes(self):
        async def _run():
            async def handle_page(_request: web.Request):
                return web.Response(
                    text="<html><head><style>x{}</style></head><body><h1>Hours</h1><p>Open 9&ndash;5</p></body></html>",
                    content_type="text/html",
                )

            app = web.Application()
            app.router.add_get("/hours", handle_page)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            import aiohttp

            try:
                async with aiohttp.ClientSession() as s:
                    ok_raw = await hv._exec_worker_tool(
                        "web_fetch", {"url": f"http://127.0.0.1:{port}/hours"}, "/tmp", s
                    )
                    ok_obj = json.loads(ok_raw)
                    self.assertEqual(ok_obj["status"], 200)
                    self.assertIn("Hours Open 9–5", ok_obj["text"])

                    bad_raw = await hv._exec_worker_tool(
                        "web_fetch", {"url": "file:///etc/passwd"}, "/tmp", s
                    )
                    self.assertIn("error", json.loads(bad_raw))
            finally:
                await runner.cleanup()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
