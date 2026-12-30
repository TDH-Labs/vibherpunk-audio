#!/usr/bin/env python3
"""Vibherpunk Audio doctor: verify platform, Python, portaudio, deps, and
the configured conversation lane (reachability + model present).

Every failure names the exact remedy. Exit 0 only when the desk loop is
ready to run. Usage: .venv/bin/python doctor.py [--cloud]
"""
from __future__ import annotations

import json
import platform
import py_compile
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from vibherpunk_env import is_loopback_url, merged_env, resolve_delegation_key, resolve_lane_key, urlopen_no_redirect

BASE = Path(__file__).resolve().parent
failures: list[str] = []


def ok(label: str, detail: str = "") -> None:
    print(f"ok   {label}" + (f": {detail}" if detail else ""))


def fail(label: str, problem: str, remedy: str) -> None:
    failures.append(label)
    print(f"FAIL {label}: {problem}\n     remedy: {remedy}")


def check_platform() -> None:
    system, machine = platform.system(), platform.machine()
    if system == "Darwin" and machine == "arm64":
        ok("platform", "macOS Apple Silicon")
    else:
        fail(
            "platform",
            f"{system}/{machine} is not supported",
            "run on macOS on Apple Silicon (the only supported target in v0.1.0)",
        )


def check_python() -> None:
    v = sys.version_info
    if (v.major, v.minor) == (3, 12):
        ok("python", f"{v.major}.{v.minor}.{v.micro}")
    else:
        fail(
            "python",
            f"Python {v.major}.{v.minor}.{v.micro}, need 3.12",
            "install uv (https://docs.astral.sh/uv/), then rerun ./quickstart.sh "
            "(it creates .venv with Python 3.12); run doctor as "
            "./quickstart.sh --doctor",
        )
    if Path(sys.prefix).name != ".venv":
        fail(
            "venv",
            f"doctor is running outside the project .venv ({sys.prefix})",
            "run ./quickstart.sh first, then ./quickstart.sh --doctor",
        )


def check_portaudio() -> None:
    try:
        import pyaudio  # noqa: F401
        ok("portaudio", "pyaudio imports (microphone/speaker access)")
    except Exception as exc:
        fail(
            "portaudio",
            f"pyaudio cannot load ({type(exc).__name__})",
            "brew install portaudio, then rerun ./quickstart.sh to reinstall pyaudio",
        )


def check_deps() -> None:
    try:
        import pipecat
        ok("pipecat", getattr(pipecat, "__version__", "installed"))
    except Exception as exc:
        fail("pipecat", f"not importable ({type(exc).__name__})",
             "rerun ./quickstart.sh to install requirements.txt into .venv")
    for module, label in (("mlx_whisper", "MLX Whisper"), ("pocket_tts", "Pocket TTS")):
        try:
            __import__(module)
            ok(label, "installed (model weights download on first run)")
        except Exception as exc:
            fail(label, f"not importable ({type(exc).__name__})",
                 "rerun ./quickstart.sh to install requirements.txt into .venv")
    try:
        for name in ("hermes_voice.py", "vibherpunk_env.py", "doctor.py"):
            py_compile.compile(str(BASE / name), doraise=True)
        ok("syntax", "hermes_voice.py, vibherpunk_env.py, doctor.py compile")
    except Exception as exc:
        fail("syntax", str(exc)[:200], "restore the named file from the release and rerun doctor")


def probe_models(base_url: str, key: str) -> tuple[list[str] | None, str]:
    """GET {base}/models -> (model ids, error)."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    if key and key != "local":
        req.add_header("Authorization", f"Bearer {key}")
    try:
        # Never follow redirects: the Authorization header must not be
        # re-sent to a redirect target on another host.
        with urlopen_no_redirect(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            return None, f"HTTP {exc.code} (redirect refused)"
        return None, f"HTTP {exc.code}"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return None, "malformed /models response (expected JSON object with a data list)"
    ids = [str(m.get("id")) for m in data["data"] if isinstance(m, dict) and m.get("id")]
    return ids, ""


def check_lane(env: dict, cloud: bool) -> None:
    url = (env.get("LANE_BASE_URL") or "http://127.0.0.1:1234/v1").strip()
    model = (env.get("LANE_MODEL") or "").strip()
    host = (urlparse(url).hostname or "").lower()
    if not (BASE / ".env").exists():
        fail(".env", "missing",
             "cp templates/hermes.env.example .env && chmod 600 .env, then fill in your lane settings")
    if host != "openrouter.ai" and not is_loopback_url(url):
        fail("lane endpoint", f"{url} is not a supported lane",
             "use a loopback OpenAI-compatible server (e.g. http://127.0.0.1:1234/v1) "
             "or the OpenRouter lane (./run.sh --cloud with OPENROUTER_API_KEY in .env)")
        return
    try:
        key = resolve_lane_key(url, env)
    except ValueError as exc:
        fail("lane key", str(exc), "set LANE_BASE_URL to the https URL of the provider")
        return
    if host == "openrouter.ai" and not key:
        fail("lane key", "OpenRouter lane selected but OPENROUTER_API_KEY is not set",
             "add OPENROUTER_API_KEY to ./.env (see templates/hermes.env.example)")
        return
    if not model:
        fail("lane model", "LANE_MODEL is not set",
             f"start your local lane server at {url} serving a model, then set "
             "LANE_MODEL in .env to that model's id — or set OPENROUTER_API_KEY "
             "and run ./run.sh --cloud")
        return
    ids, err = probe_models(url, key)
    if ids is None:
        if is_loopback_url(url):
            remedy = (f"start your local lane server serving model {model!r} at {url} "
                      "(any OpenAI-compatible server, e.g. LM Studio), or set "
                      "OPENROUTER_API_KEY in .env and run ./run.sh --cloud")
        elif err.startswith("HTTP 401") or err.startswith("HTTP 403"):
            remedy = "check OPENROUTER_API_KEY in ./.env is valid for openrouter.ai"
        else:
            remedy = f"check network access to {url} and that OPENROUTER_API_KEY is set in .env"
        fail("lane reachability", f"GET {url}/models failed ({err})", remedy)
        return
    if model not in ids:
        shown = ", ".join(ids[:10]) + ("…" if len(ids) > 10 else "") if ids else "none — the endpoint serves no models"
        fail("lane model", f"endpoint does not serve {model!r}",
             f"set LANE_MODEL in .env to a served model ({shown}), or start/load {model!r} on the server")
        return
    kind = "OpenRouter cloud" if host == "openrouter.ai" else "local"
    ok("lane", f"{kind} {url} serving {model}")


def check_delegation(env: dict) -> None:
    url = (env.get("HERMES_WORKER_URL") or "").strip()
    model = (env.get("HERMES_WORKER_MODEL") or "").strip()
    if not url and not model:
        ok("delegation", "not configured (desk loop still talks; delegated requests report unavailable)")
        return
    if not url or not model:
        fail("delegation", "only one of HERMES_WORKER_URL / HERMES_WORKER_MODEL is set",
             "set both to your agent harness endpoint and its model name, or neither")
        return
    try:
        resolve_delegation_key(url, url, env)
    except ValueError as exc:
        fail("delegation", str(exc),
             "point HERMES_WORKER_URL at an https endpoint or a loopback harness (e.g. http://127.0.0.1:8642/v1)")
        return
    ok("delegation", f"harness {url} model {model} (form checked; harness is not probed)")


def main(argv: list[str]) -> int:
    cloud = "--cloud" in argv
    print("== Vibherpunk Audio doctor ==")
    check_platform()
    check_python()
    check_portaudio()
    check_deps()
    env = merged_env(BASE / ".env", cloud=cloud)
    check_lane(env, cloud)
    check_delegation(env)
    log_state = (env.get("VIBHERPUNK_TRANSCRIPT_LOG") or "on").strip().lower()
    if log_state in ("0", "false", "no", "off"):
        ok("transcript log", "off (VIBHERPUNK_TRANSCRIPT_LOG=off; no log file, no console event text)")
    else:
        ok("transcript log", "on: session events incl. truncated transcript text in logs/metrics.jsonl "
                              "(dir 0700, file 0600) and echoed to console; opt out with VIBHERPUNK_TRANSCRIPT_LOG=off in .env")
    if failures:
        print(f"doctor: {len(failures)} failure(s): {', '.join(failures)}")
        return 1
    print("doctor: ready — run ./run.sh" + (" --cloud" if cloud else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
