"""Allowlisted .env loading and the single key-attachment rule.

Only the documented keys below are ever read from ./.env. Nothing is read
from any other app's env file. Keys are attached by exact host match and
only over https or to a loopback endpoint; unknown hosts get no key and
cleartext http to a known provider is refused.
"""
from __future__ import annotations

import os
import shlex
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ALLOWLIST = (
    "LANE_BASE_URL",
    "LANE_MODEL",
    "LANE_API_KEY",
    "OPENROUTER_API_KEY",
    "HERMES_WORKER_URL",
    "HERMES_WORKER_MODEL",
    "HERMES_WORKER_API_KEY",
    "HERMES_WORKER_TIMEOUT_SECS",
    "HERMES_VOICE",
    "HERMES_VAD_STOP_SECS",
    "VIBHERPUNK_TRANSCRIPT_LOG",
)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# The one supported cloud lane provider: exact host -> env var holding its key.
KNOWN_PROVIDER_KEYS = {"openrouter.ai": "OPENROUTER_API_KEY"}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: a 3xx becomes an HTTPError instead of a
    follow-up request, so an Authorization header (or payload) is never
    re-sent to a redirect target on another host or over cleartext."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def urlopen_no_redirect(req, timeout=None):
    """urlopen that never follows redirects (see _NoRedirectHandler)."""
    opener = urllib.request.build_opener(_NoRedirectHandler())
    return opener.open(req, timeout=timeout)


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE lines, returning allowlisted keys only.

    The file is parsed, never executed. Non-allowlisted keys, comments,
    and malformed lines are ignored.
    """
    out: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if key not in ALLOWLIST:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        out[key] = value
    return out


def _host(url: str) -> str:
    return (urlparse((url or "").strip()).hostname or "").lower()


def _scheme(url: str) -> str:
    return (urlparse((url or "").strip()).scheme or "").lower()


def is_loopback_url(url: str) -> bool:
    return _host(url) in LOOPBACK_HOSTS


def is_https_or_loopback(url: str) -> bool:
    return _scheme(url) == "https" or is_loopback_url(url)


def resolve_lane_key(url: str, env: dict | None = None) -> str:
    """Key for a conversation-lane URL, by exact host + https-or-loopback.

    - Loopback endpoint: LANE_API_KEY if set, else the placeholder "local"
      (OpenAI-compatible clients require a non-empty key; local servers
      typically ignore it).
    - openrouter.ai over https: OPENROUTER_API_KEY.
    - openrouter.ai over cleartext http: refused (ValueError).
    - Any other host: no key (""). Lookalike hosts such as
      openrouter.ai.evil.example get no key.
    """
    env = os.environ if env is None else env
    host = _host(url)
    if host in LOOPBACK_HOSTS:
        return (env.get("LANE_API_KEY") or "").strip() or "local"
    key_name = KNOWN_PROVIDER_KEYS.get(host)
    if key_name is None:
        return ""
    if _scheme(url) != "https":
        raise ValueError(
            f"refusing to send {key_name} over cleartext http to {host}; "
            f"use https://{host}/... instead"
        )
    return (env.get(key_name) or "").strip()


def resolve_delegation_key(
    url: str, configured_url: str, env: dict | None = None
) -> str:
    """Key for the delegation harness, sent only to the configured endpoint.

    The harness is the user's own agent endpoint (HERMES_WORKER_URL); its
    key goes only to that exact configured URL, and only when that URL is
    https or loopback. Cleartext http to a non-loopback harness is refused
    outright. Any other URL gets no key.
    """
    env = os.environ if env is None else env
    if (url or "").strip().rstrip("/") != (configured_url or "").strip().rstrip("/"):
        return ""
    if not is_https_or_loopback(url):
        raise ValueError(
            "HERMES_WORKER_URL must be https or loopback; refusing to "
            "delegate (and refusing to send its key) over cleartext http "
            f"to {_host(url) or 'an unknown host'}"
        )
    return (env.get("HERMES_WORKER_API_KEY") or "").strip()


def apply_cloud_defaults(env: dict) -> dict:
    """--cloud: point the lane at OpenRouter. Speech stays local.

    Switching from a non-OpenRouter (e.g. local) lane also switches the
    model to the cloud default: a local model name means nothing to
    OpenRouter. To use a different OpenRouter model, set
    LANE_BASE_URL=https://openrouter.ai/api/v1 and LANE_MODEL=<model> in
    .env; --cloud then keeps that model.
    """
    out = dict(env)
    if _host(out.get("LANE_BASE_URL", "")) != "openrouter.ai":
        out["LANE_BASE_URL"] = "https://openrouter.ai/api/v1"
        out["LANE_MODEL"] = "openai/gpt-4o-mini"
    elif not out.get("LANE_MODEL"):
        out["LANE_MODEL"] = "openai/gpt-4o-mini"
    return out


def merged_env(path: str | Path, *, cloud: bool = False) -> dict:
    """./.env allowlisted keys, with the real environment winning."""
    env = load_env_file(path)
    for key in ALLOWLIST:
        if os.environ.get(key):
            env[key] = os.environ[key]
    if cloud:
        env = apply_cloud_defaults(env)
    return env


def main(argv: list[str]) -> int:
    """Print shell exports for allowlisted keys in ./.env (for run.sh).

    Values are shell-quoted; keys already set in the environment win and
    are not re-exported. With --cloud, the OpenRouter lane defaults are
    exported as overrides. Nothing outside the allowlist is ever printed.
    """
    cloud = "--cloud" in argv
    args = [a for a in argv[1:] if a != "--cloud"]
    path = args[0] if args else ".env"
    env = merged_env(path, cloud=cloud)
    for key in ALLOWLIST:
        if key not in env:
            continue
        if not cloud and os.environ.get(key):
            continue
        if cloud and key not in ("LANE_BASE_URL", "LANE_MODEL") and os.environ.get(key):
            continue
        print(f"export {key}={shlex.quote(env[key])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
