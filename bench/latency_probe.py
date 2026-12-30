#!/usr/bin/env python3
"""Lane first-token latency probe for an OpenAI-compatible streaming endpoint.

This probes the lane only; it does not run the voice loop and cannot
reproduce the end-to-end numbers in BENCHMARKS.md.
Usage: LANE_BASE_URL=... LANE_MODEL=... python3 bench/latency_probe.py [rounds]
The key is attached by the same exact-host rule as the app
(vibherpunk_env.resolve_lane_key): loopback gets LANE_API_KEY, OpenRouter
https gets OPENROUTER_API_KEY, anything else gets no key.
"""
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vibherpunk_env import resolve_lane_key, urlopen_no_redirect  # noqa: E402

base = os.environ.get("LANE_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
model = os.environ.get("LANE_MODEL", "default")
key = resolve_lane_key(base)
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def once():
    body = json.dumps(
        {"model": model, "stream": True,
         "messages": [{"role": "user", "content": "Say hello in five words."}]}
    ).encode()
    headers = {"Content-Type": "application/json"}
    if key and key != "local":
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/chat/completions", data=body, headers=headers)
    t0 = time.time()
    # Never follow redirects: the key must not be re-sent cross-host.
    with urlopen_no_redirect(req, timeout=30) as r:
        r.readline()
    return (time.time() - t0) * 1000


for _ in range(3):
    once()  # warmups discarded
samples = [once() for _ in range(rounds)]
print(
    f"n={rounds} median={statistics.median(samples):.0f}ms "
    f"range={min(samples):.0f}-{max(samples):.0f}ms "
    f"samples={[round(s) for s in samples]}"
)
