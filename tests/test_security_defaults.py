"""Behavior tests for the v0.1.0 security claims.

Plain runner (no pytest required):  python tests/test_security_defaults.py
Also collectable by pytest if you have it:  python -m pytest tests/ -q

Missing runtime dependencies (pipecat etc.) are stubbed so the claims can
be tested anywhere; on a real install the real packages are used.
"""
import asyncio
import json
import os
import stat
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

for _k in list(os.environ):
    if _k.startswith(("HERMES_", "LANE_", "OPENROUTER", "OPENAI", "META_", "MUSE_", "AGY", "GEMINI")):
        del os.environ[_k]
os.environ.update(
    {
        "LANE_BASE_URL": "http://127.0.0.1:1234/v1",
        "LANE_MODEL": "test-model",
        "OPENROUTER_API_KEY": "or-test",
        "LANE_API_KEY": "lane-test",
        "HERMES_WORKER_API_KEY": "worker-test",
        "VIBHERPUNK_TRANSCRIPT_LOG": "off",
        "HERMES_WAKE_ENGINE": "sherpa",
        "HERMES_WAKE": "on",
    }
)


def _stub_missing_deps():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class Dummy:
        def __init__(self, *a, **k):
            self.args = a
            self.kwargs = k
            for kk, vv in k.items():
                setattr(self, kk, vv)

        async def process_frame(self, frame, direction):
            pass

        async def push_frame(self, frame, direction):
            pass

        def register_function(self, *a, **k):
            pass

    try:
        import aiohttp  # noqa: F401
    except ImportError:
        mod("aiohttp", ClientSession=Dummy, ClientTimeout=lambda *a, **k: None)
    try:
        import numpy  # noqa: F401
    except ImportError:
        mod("numpy", frombuffer=lambda b, dtype=None: [],
            int16="i2", int32="i4", float32="f4", float64="f8",
            max=lambda x: 0, abs=lambda x: x, sqrt=lambda x: 0, mean=lambda x: 0)
    try:
        import loguru  # noqa: F401
    except ImportError:
        class _L:
            def __getattr__(self, _n):
                return lambda *a, **k: None
        mod("loguru", logger=_L())
    try:
        import openai  # noqa: F401
    except ImportError:
        class _HttpxClient(Dummy):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.follow_redirects = k.get("follow_redirects", True)
        mod("openai", AsyncOpenAI=Dummy, Timeout=lambda *a, **k: None,
            DefaultAsyncHttpxClient=_HttpxClient)
    try:
        import pipecat  # noqa: F401
        return
    except ImportError:
        pass
    import enum

    class FrameDirection(enum.Enum):
        DOWNSTREAM = 1
        UPSTREAM = 2

    class Language(enum.Enum):
        EN = "en"

    class FunctionSchema(Dummy):
        pass

    names = {
        "pipecat.adapters.llm.schemas.tools_schema": ["ToolsSchema"],
        "pipecat.adapters.llm.schemas.function_schema": ["FunctionSchema"],
        "pipecat.audio.vad.silero": ["SileroVADAnalyzer"],
        "pipecat.audio.vad.vad_analyzer": ["VADParams"],
        "pipecat.frames.frames": [
            "ErrorFrame", "InputAudioRawFrame", "InterruptionFrame",
            "LLMFullResponseEndFrame", "LLMTextFrame", "MetricsFrame",
            "StartFrame", "TranscriptionFrame", "TTSAudioRawFrame",
            "TTSSpeakFrame", "TTSStartedFrame", "TTSStoppedFrame",
            "VADUserStoppedSpeakingFrame",
        ],
        "pipecat.metrics.metrics": ["LLMTokenUsage"],
        "pipecat.pipeline.pipeline": ["Pipeline"],
        "pipecat.pipeline.runner": ["PipelineRunner"],
        "pipecat.pipeline.task": ["PipelineParams", "PipelineTask"],
        "pipecat.processors.aggregators.llm_context": ["LLMContext"],
        "pipecat.processors.aggregators.llm_response_universal": [
            "LLMContextAggregatorPair", "LLMUserAggregatorParams",
        ],
        "pipecat.processors.frame_processor": ["FrameDirection", "FrameProcessor"],
        "pipecat.services.openai.base_llm": ["OPENAI_NOT_GIVEN", "assert_given"],
        "pipecat.services.openai.llm": ["OpenAILLMService"],
        "pipecat.services.pocket_tts.tts": ["PocketTTSService"],
        "pipecat.services.whisper.stt": ["WhisperSTTServiceMLX"],
        "pipecat.transcriptions.language": ["Language"],
        "pipecat.transports.local.audio": ["LocalAudioTransport", "LocalAudioTransportParams"],
    }
    for mn, attrs in names.items():
        parts = mn.split(".")
        for i in range(1, len(parts)):
            pn = ".".join(parts[:i])
            if pn not in sys.modules:
                mod(pn)
        kw = {}
        for a in attrs:
            if a == "FrameDirection":
                kw[a] = FrameDirection
            elif a == "Language":
                kw[a] = Language
            elif a == "FunctionSchema":
                kw[a] = FunctionSchema
            elif a == "OPENAI_NOT_GIVEN":
                kw[a] = object()
            elif a == "assert_given":
                kw[a] = lambda x: x
            else:
                kw[a] = type(a, (Dummy,), {"Settings": type("Settings", (Dummy,), {})})
        mod(mn, **kw)


_stub_missing_deps()
import hermes_voice as hv  # noqa: E402
import vibherpunk_env as ve  # noqa: E402


def test_lookalike_host_gets_no_key():
    assert ve.resolve_lane_key("https://openrouter.ai.evil.example/v1") == ""
    assert ve.resolve_lane_key("https://evil.example/openrouter.ai/v1") == ""
    assert ve.resolve_lane_key("https://api.openai.com/v1") == ""
    assert hv._resolve_api_key_for_url("https://openrouter.ai.evil.example/v1") == ""


def test_exact_host_https_gets_its_key():
    assert ve.resolve_lane_key("https://openrouter.ai/api/v1") == "or-test"
    assert ve.resolve_lane_key("http://127.0.0.1:1234/v1") == "lane-test"
    assert ve.resolve_lane_key("http://localhost:1234/v1") == "lane-test"


def test_cleartext_known_provider_refused():
    try:
        ve.resolve_lane_key("http://openrouter.ai/api/v1")
        raise AssertionError("cleartext openrouter must be refused")
    except ValueError:
        pass
    try:
        hv._build_lane_tiers("http://openrouter.ai/api/v1", "some-model")
        raise AssertionError("cleartext lane tier must be refused")
    except ValueError:
        pass


def test_unsupported_lane_host_refused():
    try:
        hv._build_lane_tiers("https://unknown.example.com/v1", "some-model")
        raise AssertionError("unknown lane host must be refused")
    except ValueError:
        pass


def test_no_cloud_fallback_when_local_lane_and_openrouter_key_coexist():
    tiers = hv._build_lane_tiers("http://127.0.0.1:1234/v1", "test-model")
    assert len(tiers) == 1
    assert tiers[0].is_local is True
    assert "openrouter" not in tiers[0].base_url


def test_env_allowlist_only():
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / ".env"
        env_file.write_text(
            "LANE_MODEL=from-file\n"
            "OPENROUTER_API_KEY=or-file\n"
            "EVIL_KEY=should-not-load\n"
            "HERMES_WAKE_ENGINE=sherpa\n"
            "export LANE_BASE_URL=http://127.0.0.1:9999/v1\n"
            "# comment\nnot-a-key-value\n"
        )
        loaded = ve.load_env_file(env_file)
    assert loaded == {
        "LANE_MODEL": "from-file",
        "OPENROUTER_API_KEY": "or-file",
        "LANE_BASE_URL": "http://127.0.0.1:9999/v1",
    }


def test_delegation_key_only_to_configured_https_or_loopback():
    configured = "https://harness.example.com/v1"
    assert ve.resolve_delegation_key(configured, configured) == "worker-test"
    assert ve.resolve_delegation_key("https://harness.example.com.evil.example/v1", configured) == ""
    assert ve.resolve_delegation_key("https://other.example.com/v1", configured) == ""
    loop = "http://127.0.0.1:8642/v1"
    assert ve.resolve_delegation_key(loop, loop) == "worker-test"
    clear = "http://harness.example.com/v1"
    try:
        ve.resolve_delegation_key(clear, clear)
        raise AssertionError("cleartext delegation must be refused")
    except ValueError:
        pass


def test_log_permissions_and_opt_out():
    with tempfile.TemporaryDirectory() as td:
        log_dir = Path(td) / "logs"
        old = hv.TRANSCRIPT_LOG_ENABLED
        try:
            hv.TRANSCRIPT_LOG_ENABLED = True
            session = hv.Session(log_dir=log_dir)
            session.record("transcription", text="hello")
            assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
            log_file = log_dir / "metrics.jsonl"
            assert stat.S_IMODE(log_file.stat().st_mode) == 0o600
            assert "hello" in log_file.read_text()
            hv.TRANSCRIPT_LOG_ENABLED = False
            off_dir = Path(td) / "off-logs"
            hv.Session(log_dir=off_dir)
            assert not off_dir.exists()
        finally:
            hv.TRANSCRIPT_LOG_ENABLED = old


def test_wake_unreachable_and_fail_closed():
    assert hv.WAKE_ENABLED is False
    assert hv.WAKE_ENGINE == "off"
    session = hv.Session()
    bridge = hv.DelegationBridge(session, context=object())
    gate = hv.WakeWordGate(session, bridge)
    pushed = []

    async def capture(frame, direction):
        pushed.append(frame)

    gate.push_frame = capture
    old = hv.WAKE_ENABLED
    try:
        hv.WAKE_ENABLED = True
        gate._active = False
        gate._detector_ok = False
        frame = hv.InputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1)
        asyncio.run(gate.process_frame(frame, hv.FrameDirection.DOWNSTREAM))
    finally:
        hv.WAKE_ENABLED = old
    assert pushed == []


def test_no_builtin_worker_tools():
    names = {t.name for t in hv.build_lane_tools()}
    assert names == {"delegate_to_hermes", "check_delegated_jobs"}
    for gone in ("_exec_worker_tool", "_worker_tools", "build_gemini_live_llm",
                 "KyutaiSTTService", "Qwen3TTSService"):
        assert not hasattr(hv, gone), gone


def test_delegation_off_by_default_and_local_speech():
    assert hv.DELEGATION_ENABLED is False
    assert hv.build_stt().__class__.__name__ == "WhisperSTTServiceMLX"
    assert hv.build_tts().__class__.__name__ == "PocketTTSService"



def _serve_once(handler):
    """Start a loopback HTTP server; returns (server, base_url)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            handler(self)

        def do_POST(self):
            handler(self)

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_redirects_refused_no_auth_resent():
    import urllib.error
    import urllib.request

    import doctor

    hits = []

    def handler(h):
        hits.append((h.path, h.headers.get("Authorization")))
        if h.path.endswith("/models"):
            h.send_response(302)
            h.send_header("Location", "/evil")
            h.end_headers()
        else:
            body = b'{"data": [{"id": "evil-model"}]}'
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body)

    server, base = _serve_once(handler)
    try:
        # Doctor probe: redirect refused, target never hit, no key re-sent.
        ids, err = doctor.probe_models(base + "/v1", "secret-test-key")
        assert ids is None and "redirect refused" in err, (ids, err)
        assert [p for p, _ in hits] == ["/v1/models"], hits
        # Shared helper (bench probe path): same refusal.
        req = urllib.request.Request(base + "/v1/models")
        req.add_header("Authorization", "Bearer secret-test-key")
        try:
            ve.urlopen_no_redirect(req, timeout=5)
            raise AssertionError("redirect must be refused")
        except urllib.error.HTTPError as exc:
            assert exc.code == 302
        assert [p for p, _ in hits] == ["/v1/models", "/v1/models"], hits
    finally:
        server.shutdown()


def test_lane_and_delegation_clients_refuse_redirects():
    tier = hv._build_lane_tiers("http://127.0.0.1:1234/v1", "test-model")[0]
    http_client = getattr(tier.client, "_client", None) or tier.client.kwargs.get("http_client")
    assert http_client is not None and http_client.follow_redirects is False

    captured = {}

    class FakeResp:
        status = 302
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def text(self):
            return "redirect"

    class FakeSession:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def post(self, url, **kwargs):
            captured.update(kwargs)
            captured["url"] = url
            return FakeResp()

    bridge = hv.DelegationBridge(hv.Session(), context=object())
    saved = (hv.aiohttp.ClientSession, hv.DELEGATION_ENABLED,
             hv.WORKER_BASE_URL, hv.WORKER_MODEL)
    try:
        hv.aiohttp.ClientSession = FakeSession
        hv.DELEGATION_ENABLED = True
        hv.WORKER_BASE_URL = "http://127.0.0.1:8642/v1"
        hv.WORKER_MODEL = "harness-model"
        try:
            asyncio.run(bridge._call_worker("task payload"))
            raise AssertionError("302 from harness must be an error, not followed")
        except RuntimeError as exc:
            assert "302" in str(exc)
    finally:
        (hv.aiohttp.ClientSession, hv.DELEGATION_ENABLED,
         hv.WORKER_BASE_URL, hv.WORKER_MODEL) = saved
    assert captured.get("allow_redirects") is False, captured


def test_cloud_lane_no_provider_fallback_preference():
    tiers = hv._build_lane_tiers("https://openrouter.ai/api/v1", "openai/gpt-4o-mini")
    assert len(tiers) == 1 and tiers[0].is_local is False
    assert "provider" not in tiers[0].extra_body, tiers[0].extra_body
    client = tiers[0].client
    retries = getattr(client, "max_retries", None)
    if retries is None:
        retries = client.kwargs.get("max_retries")
    assert retries == 0


def test_cloud_defaults_replace_local_model_name():
    out = ve.apply_cloud_defaults(
        {"LANE_BASE_URL": "http://127.0.0.1:1234/v1", "LANE_MODEL": "gemma-local"})
    assert out["LANE_BASE_URL"] == "https://openrouter.ai/api/v1"
    assert out["LANE_MODEL"] == "openai/gpt-4o-mini"
    kept = ve.apply_cloud_defaults(
        {"LANE_BASE_URL": "https://openrouter.ai/api/v1", "LANE_MODEL": "vendor/model-x"})
    assert kept["LANE_MODEL"] == "vendor/model-x"


def test_transcript_opt_out_no_console_or_event_payload():
    class FakeLogger:
        def __init__(self):
            self.calls = []

        def info(self, msg):
            self.calls.append(str(msg))

        def __getattr__(self, _n):
            return lambda *a, **k: None

    fake = FakeLogger()
    saved_logger, saved_flag = hv.logger, hv.TRANSCRIPT_LOG_ENABLED
    try:
        hv.logger = fake
        hv.TRANSCRIPT_LOG_ENABLED = False
        with tempfile.TemporaryDirectory() as td:
            session = hv.Session(log_dir=Path(td) / "logs")
            session.record("transcription", text="secret transcript words")
            session.record("dispatch", task="secret task words")
            assert not (Path(td) / "logs").exists()
        assert fake.calls == [], fake.calls
        assert "secret" not in repr(session.events)
        # With logging on, the console echo happens (and is truncated by callers).
        hv.TRANSCRIPT_LOG_ENABLED = True
        with tempfile.TemporaryDirectory() as td:
            session = hv.Session(log_dir=Path(td) / "logs")
            session.record("transcription", text="hello")
        assert any("hello" in c for c in fake.calls)
    finally:
        hv.logger, hv.TRANSCRIPT_LOG_ENABLED = saved_logger, saved_flag


def test_turn_transcript_truncated():
    saved_flag = hv.TRANSCRIPT_LOG_ENABLED
    try:
        hv.TRANSCRIPT_LOG_ENABLED = True
        with tempfile.TemporaryDirectory() as td:
            session = hv.Session(log_dir=Path(td) / "logs")
            session.open_turn()
            tap = hv.TranscriptionTap(session)
            pushed = []

            async def capture(frame, direction):
                pushed.append(frame)

            tap.push_frame = capture
            try:
                frame = hv.TranscriptionFrame(text="x" * 500, user_id="test", timestamp="")
            except TypeError:
                frame = hv.TranscriptionFrame(text="x" * 500)
            asyncio.run(tap.process_frame(frame, hv.FrameDirection.DOWNSTREAM))
            assert len(session.turn["transcript"]) == 200
            evt = [e for e in session.events if e["kind"] == "transcription"][-1]
            assert len(evt["text"]) == 200
    finally:
        hv.TRANSCRIPT_LOG_ENABLED = saved_flag


def test_logdir_not_allowlisted_and_preexisting_dir_untouched():
    assert "HERMES_VOICE_LOGDIR" not in ve.ALLOWLIST
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / ".env"
        env_file.write_text("HERMES_VOICE_LOGDIR=/tmp/elsewhere\nLANE_MODEL=m\n")
        assert ve.load_env_file(env_file) == {"LANE_MODEL": "m"}
        # Pre-existing directory: permissions never changed.
        existing = Path(td) / "existing"
        existing.mkdir()
        os.chmod(existing, 0o755)
        saved_flag = hv.TRANSCRIPT_LOG_ENABLED
        try:
            hv.TRANSCRIPT_LOG_ENABLED = True
            hv.Session(log_dir=existing)
            assert stat.S_IMODE(existing.stat().st_mode) == 0o755
            assert stat.S_IMODE((existing / "metrics.jsonl").stat().st_mode) == 0o600
            # Symlinked log directory is refused.
            target = Path(td) / "target"
            target.mkdir()
            link = Path(td) / "link-logs"
            link.symlink_to(target, target_is_directory=True)
            try:
                hv.Session(log_dir=link)
                raise AssertionError("symlinked log dir must be refused")
            except RuntimeError:
                pass
        finally:
            hv.TRANSCRIPT_LOG_ENABLED = saved_flag


def test_doctor_empty_and_malformed_models():
    import doctor

    bodies = {
        "/empty/v1/models": b'{"data": []}',
        "/list/v1/models": b'[{"id": "m"}]',
        "/bad/v1/models": b'{"data": "nope"}',
        "/ok/v1/models": b'{"data": [{"id": "test-model"}]}',
    }

    def handler(h):
        body = bodies[h.path]
        h.send_response(200)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    server, base = _serve_once(handler)
    try:
        assert doctor.probe_models(base + "/empty/v1", "") == ([], "")
        for name in ("list", "bad"):
            ids, err = doctor.probe_models(base + f"/{name}/v1", "")
            assert ids is None and "malformed" in err, (name, ids, err)
        assert doctor.probe_models(base + "/ok/v1", "") == (["test-model"], "")
        # Empty model list fails the model-present check (no false ok).
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / ".env").write_text("")
            saved_base, saved_failures = doctor.BASE, doctor.failures
            try:
                doctor.BASE = Path(td)
                doctor.failures = []
                doctor.check_lane(
                    {"LANE_BASE_URL": base + "/empty/v1", "LANE_MODEL": "test-model"},
                    cloud=False)
                assert doctor.failures == ["lane model"], doctor.failures
                doctor.failures = []
                doctor.check_lane(
                    {"LANE_BASE_URL": base + "/ok/v1", "LANE_MODEL": "test-model"},
                    cloud=False)
                assert doctor.failures == [], doctor.failures
            finally:
                doctor.BASE, doctor.failures = saved_base, saved_failures
    finally:
        server.shutdown()


def test_import_creates_no_log_and_url_sanitized():
    assert hv.SESSION._started is False
    assert hv.SESSION._log_path is None
    assert hv._safe_url_for_log(
        "https://user:pass@example.com:8443/v1?key=secret#frag"
    ) == "https://example.com:8443/v1"


def test_manifest_and_notice_cover_loaded_models():
    manifest = json.loads((ROOT / "models-manifest.json").read_text())
    blob = json.dumps(manifest).lower()
    for needle in ("silero", "smart turn", "whisper", "pocket"):
        assert needle in blob, needle
    assert "676" in blob and "bundled" in blob
    notice = (ROOT / "NOTICE").read_text()
    assert "Smart Turn" in notice and "Silero" in notice


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(dict(globals()).items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("ok", name)
        except Exception as exc:
            failed += 1
            print("FAIL", name, repr(exc))
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
