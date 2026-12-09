"""Regression tests for WebGUI avatar rendering and live audio lip-sync.

Covers the user's stated intent:
- Transparent 512x512 RGBA Vibherpunk portrait frames served cleanly on #0B111C
  matching the SenseCAP Watcher and Pixel Watch renderer family.
- Live WebGUI lip-sync resilience under real CoreAudio/Bluetooth outputLatency
  quantum quantization and suspended AudioContext states.
- Watcher-style Spring1D canvas rendering, Watch #FFD166 listening halo & ear-perk,
  and reduced-motion lip-sync preservation.
- Zero-latency AudioLevelTap 24 kHz PCM-RMS fallback over the WebRTC data channel
  and env/tailscale TURN host resolution with no hardcoded IP.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi import HTTPException
from PIL import Image
from pipecat.frames.frames import EndFrame, InterruptionFrame, TTSAudioRawFrame, TTSStoppedFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

import mobile_server as ms


ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
EXPECTED_SPRITES = ("closed", "mid", "wide", "open", "ear-perk")


class TestWebGuiAvatarSpritesAndRoutes(unittest.TestCase):
    def test_transparent_rgba_sprites_match_watch_family_and_routes(self):
        hashes = set()
        for frame in EXPECTED_SPRITES:
            path = CLIENT_DIR / f"vibherpunk-{frame}.png"
            self.assertTrue(path.is_file(), f"Missing sprite {path}")
            with Image.open(path) as img:
                self.assertEqual(img.mode, "RGBA", f"{frame} must have alpha channel")
                self.assertEqual(img.size, (512, 512), f"{frame} must be 512x512")
                alpha = np.asarray(img)[..., 3]
                corners = [int(alpha[0, 0]), int(alpha[0, -1]), int(alpha[-1, 0]), int(alpha[-1, -1])]
                self.assertEqual(corners, [0, 0, 0, 0], f"{frame} corners must be transparent")
                self.assertGreater(int((alpha > 200).sum()), 50000, f"{frame} portrait is empty")
            hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
            resp = asyncio.run(ms.vibherpunk_sprite(frame))
            self.assertEqual(resp.media_type, "image/png")
            self.assertEqual(Path(resp.path), path)
        self.assertEqual(len(hashes), len(EXPECTED_SPRITES), "Every avatar frame must be visually distinct")

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(ms.vibherpunk_sprite("invalid"))
        self.assertEqual(ctx.exception.status_code, 404)


class TestWebGuiLipSyncAndCanvasRenderer(unittest.TestCase):
    def test_quantum_latency_stalls_and_suspended_context_do_not_freeze_mouth(self):
        node_driver = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const m = html.match(/const LIPSYNC_CFG =[\s\S]*?function createAvatarRenderer\([\s\S]*?^\}/m);
if (!m) throw new Error("Renderer/lip-sync code block not found");

const avatarStageEl = {
  dataset: {},
  classes: new Set(),
  classList: { add(c) { avatarStageEl.classes.add(c); } },
  style: { props: {}, setProperty(k, v) { this.props[k] = v; } },
};
let reducedMotion = false;
const drawLog = [];
const fakeCtx = {
  fillStyle: "",
  strokeStyle: "",
  lineWidth: 0,
  globalAlpha: 1,
  fillRect(x, y, w, h) { drawLog.push({ op: "fillRect", style: this.fillStyle, x, y, w, h }); },
  createRadialGradient() { return { addColorStop() {} }; },
  createLinearGradient() { return { addColorStop() {} }; },
  save() {},
  restore() {},
  translate(x, y) { drawLog.push({ op: "translate", x, y }); },
  rotate(r) { drawLog.push({ op: "rotate", r }); },
  scale(sx, sy) { drawLog.push({ op: "scale", sx, sy }); },
  drawImage(img) { drawLog.push({ op: "drawImage", src: img.src }); },
  beginPath() {},
  arc(x, y, r) { drawLog.push({ op: "arc", strokeStyle: this.strokeStyle, r }); },
  stroke() { drawLog.push({ op: "stroke", strokeStyle: this.strokeStyle, lineWidth: this.lineWidth }); },
};
const fakeCanvas = { width: 512, height: 512, getContext() { return fakeCtx; } };
class FakeImage {
  set src(v) {
    this._src = v;
    if (this.onload) this.onload();
  }
  get src() { return this._src; }
}

const sandbox = {
  Math, Number, Object, Float32Array,
  Image: FakeImage,
  avatarStageEl,
  window: { matchMedia: () => ({ get matches() { return reducedMotion; } }) },
};
vm.runInNewContext(
  m[0] + "\nthis.ctrl = createLipSyncController(); this.renderer = createAvatarRenderer(this.fakeCanvas, this.avatarStageEl);",
  Object.assign(sandbox, { fakeCanvas })
);
const ctrl = sandbox.ctrl;
const renderer = sandbox.renderer;

// 1. Quantum-stepped AudioContext.currentTime with 50 ms outputLatency must NEVER drop to 0 mid-speech.
let zeroDrops = 0;
let speakingFrames = 0;
for (let i = 0; i < 60; i++) {
  const ct = 1.0 + Math.floor((i * 16.7) / 21.33) * 0.02133;
  const st = ctrl.stepFromClock(0.15, i * 16.7, { state: "running", currentTime: ct, outputLatency: 0.045, baseLatency: 0.005 });
  if (st.speaking) speakingFrames += 1;
  if (i >= 10 && st.rawRms === 0) zeroDrops += 1;
}
if (zeroDrops !== 0 || speakingFrames < 50) {
  throw new Error("Audio quantum stalls dropped speech: " + JSON.stringify({ zeroDrops, speakingFrames }));
}

// 2. Suspended AudioContext (currentTime=0, latency=35ms) must bypass delay ring instead of staying silent.
ctrl.reset();
let suspendedSpeaking = 0;
for (let i = 0; i < 20; i++) {
  const st = ctrl.stepFromClock(0.15, i * 16.7, { state: "suspended", currentTime: 0, outputLatency: 0.03, baseLatency: 0.005 });
  if (st.speaking) suspendedSpeaking += 1;
}
if (suspendedSpeaking < 15) {
  throw new Error("Suspended AudioContext froze mouth: " + suspendedSpeaking);
}

// 3. Linear RMS modulation visits mid, wide, and open cleanly (not pinned wide-open).
ctrl.reset();
const seenFrames = new Set();
for (const rms of [0.02, 0.045, 0.09, 0.20]) {
  for (let i = 0; i < 6; i++) {
    const st = ctrl.step(rms, 20);
    seenFrames.add(st.frame);
  }
}
for (const req of ["mid", "wide", "open"]) {
  if (!seenFrames.has(req)) throw new Error("Missing mouth frame " + req + ": " + JSON.stringify([...seenFrames]));
}

// 4. Canvas renderer clears to #0b111c, draws Watch #ffd166 halo when listening, suppresses halo when speaking,
//    and keeps mouth motion active under prefers-reduced-motion.
ctrl.reset();
ctrl.updateListeningHalo(0.09, 1000, false);
ctrl.updateListeningHalo(0.09, 1020, false);
drawLog.length = 0;
renderer.renderFrame(1000, ctrl.getState(), "live");
renderer.renderFrame(1017, ctrl.getState(), "live");
renderer.renderFrame(1034, ctrl.getState(), "live");
const bgClears = drawLog.filter(d => d.op === "fillRect" && d.style === "#0b111c" && d.w === 512 && d.h === 512);
const listenDrawIdx = drawLog.findIndex(d => d.op === "drawImage" && d.src === "vibherpunk-ear-perk.png");
const listenHaloIdx = drawLog.findIndex(d => d.op === "stroke" && d.strokeStyle === "#ffd166");
if (!bgClears.length || listenDrawIdx < 0 || listenHaloIdx < 0) {
  throw new Error("Listening render missing #0b111c clear, ear-perk sprite, or #ffd166 halo: " + JSON.stringify({ bg: bgClears.length, listenDrawIdx, listenHaloIdx, springs: renderer.springs }));
}
if (listenHaloIdx > listenDrawIdx) {
  throw new Error("Listening halo must render behind portrait sprite, not over shoulders");
}

// Switch to speaking under reduced motion: halo gone, spring bob 0, open mouth still rendered.
reducedMotion = true;
for (let i = 0; i < 8; i++) ctrl.step(0.22, 20);
drawLog.length = 0;
renderer.renderFrame(1200, ctrl.getState(), "speaking");
const speakDraws = drawLog.filter(d => d.op === "drawImage" && d.src === "vibherpunk-open.png");
const speakHalos = drawLog.filter(d => d.op === "stroke" && d.strokeStyle === "#ffd166");
if (!speakDraws.length || speakHalos.length !== 0 || renderer.springs.bob !== 0) {
  throw new Error("Reduced-motion speaking render failed: " + JSON.stringify({ speakDraws, speakHalos, springs: renderer.springs }));
}

console.log(JSON.stringify({ ok: true, zeroDrops, speakingFrames, suspendedSpeaking, seenFrames: [...seenFrames] }));
"""
        proc = subprocess.run(
            ["node", "-e", node_driver, str(CLIENT_DIR / "index.html")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        out = json.loads(proc.stdout.strip())
        self.assertTrue(out["ok"])


class TestAudioLevelTapAndTurnResolution(unittest.TestCase):
    def test_audio_level_tap_passes_frames_first_computes_rms_and_flushes(self):
        async def _run():
            events = []
            order = []

            def _record_notify(msg):
                events.append(msg)
                order.append(("notify", msg.get("rms"), msg.get("final", False)))

            tap = ms.AudioLevelTap(notify=_record_notify, window_sec=0.04)
            orig_push = tap.push_frame

            async def _wrapped_push(frame, direction=FrameDirection.DOWNSTREAM):
                if isinstance(frame, (TTSAudioRawFrame, TTSStoppedFrame, InterruptionFrame)):
                    order.append(("push", type(frame).__name__))
                await orig_push(frame, direction)

            tap.push_frame = _wrapped_push

            first_done = asyncio.Event()
            second_audio_seen = asyncio.Event()
            audio_seen = 0

            class _Sink(FrameProcessor):
                async def process_frame(self, frame, direction):
                    nonlocal audio_seen
                    await super().process_frame(frame, direction)
                    if isinstance(frame, TTSStoppedFrame):
                        first_done.set()
                    elif isinstance(frame, TTSAudioRawFrame):
                        audio_seen += 1
                        if audio_seen == 2:
                            second_audio_seen.set()
                    await self.push_frame(frame, direction)

            sink = _Sink()
            task = PipelineTask(Pipeline([tap, sink]))
            runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))

            # 40 ms of 24 kHz sine wave at amplitude 0.25 -> exact theoretical RMS = 0.25 / sqrt(2) ~= 0.17678
            n = 960
            t = np.arange(n, dtype=np.float64) / 24000.0
            pcm = np.round(0.25 * 32767.0 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.int16)
            audio_frame = TTSAudioRawFrame(audio=pcm.tobytes(), sample_rate=24000, num_channels=1)

            await task.queue_frames([audio_frame, TTSStoppedFrame()])
            await asyncio.wait_for(first_done.wait(), timeout=2.0)
            await task.queue_frames([audio_frame])
            await asyncio.wait_for(second_audio_seen.wait(), timeout=2.0)
            await task.queue_frames([InterruptionFrame(), EndFrame()])
            await runner_task

            # Every audio frame must be pushed downstream BEFORE its notify callback runs.
            self.assertEqual(order[0], ("push", "TTSAudioRawFrame"))
            self.assertEqual(order[1][0], "notify")
            self.assertEqual(events[0]["type"], "audio_rms")
            self.assertAlmostEqual(events[0]["rms"], 0.25 / math.sqrt(2.0), places=3)
            self.assertEqual(events[1], {"type": "audio_rms", "rms": 0.0, "final": True})
            self.assertAlmostEqual(events[2]["rms"], 0.25 / math.sqrt(2.0), places=3)
            self.assertEqual(events[3], {"type": "audio_rms", "rms": 0.0, "final": True})

        asyncio.run(_run())

    def test_resolve_turn_host_prefers_env_then_tailscale_then_loopback(self):
        with mock.patch.dict(os.environ, {"MOBILE_TURN_HOST": "198.51.100.42"}):
            self.assertEqual(ms._resolve_turn_host(), "198.51.100.42")

        fake_ok = subprocess.CompletedProcess(["tailscale", "ip", "-4"], 0, stdout="100.64.0.9\n", stderr="")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MOBILE_TURN_HOST", None)
            with mock.patch.object(ms.subprocess, "run", return_value=fake_ok):
                self.assertEqual(ms._resolve_turn_host(), "100.64.0.9")
            with mock.patch.object(ms.subprocess, "run", side_effect=OSError("no tailscale")):
                self.assertEqual(ms._resolve_turn_host(), "127.0.0.1")


class TestTapToTalkDisconnectResilience(unittest.TestCase):
    def test_disconnect_grace_window_and_midcall_sw_reload_guard(self):
        node_driver = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const m = html.match(/const DISCONNECT_GRACE_MS =[\s\S]*?function createSwReloadGuard\([\s\S]*?^\}/m);
if (!m) throw new Error("Disconnect grace / SW reload guard not found");

const sandbox = { setTimeout, clearTimeout };
vm.runInNewContext(m[0] + "\nthis.graceMs = DISCONNECT_GRACE_MS; this.mkGrace = createDisconnectGraceController; this.mkSw = createSwReloadGuard;", sandbox);

if (sandbox.graceMs < 5000) throw new Error("Grace window too short: " + sandbox.graceMs);

// 1. Transient ICE "disconnected" waits out grace window; recovery cancels teardown.
let nextId = 1;
const timers = new Map();
let connected = 0, disconnected = 0, expired = 0, terminal = 0;
const g = sandbox.mkGrace({
  graceMs: sandbox.graceMs,
  setTimer: (fn, ms) => { const id = nextId++; timers.set(id, { fn, ms }); return id; },
  clearTimer: (id) => { timers.delete(id); },
  onConnected: () => { connected += 1; },
  onDisconnected: () => { disconnected += 1; },
  onGraceExpired: () => { expired += 1; },
  onTerminal: () => { terminal += 1; },
});
const peer = { connectionState: "connected" };
g.handleStateChange(peer);
peer.connectionState = "disconnected";
g.handleStateChange(peer);
if (expired !== 0 || terminal !== 0 || disconnected !== 1 || !g.isWaiting || timers.size !== 1) {
  throw new Error("Transient disconnect tore down immediately or missed timer");
}
// Recover to connected before grace expires.
peer.connectionState = "connected";
g.handleStateChange(peer);
if (g.isWaiting || timers.size !== 0 || expired !== 0 || connected !== 2) {
  throw new Error("Recovery did not cancel disconnect grace timer");
}

// 2. Sustained "disconnected" past grace window expires and triggers teardown once.
peer.connectionState = "disconnected";
g.handleStateChange(peer);
const [[entryId, entry]] = [...timers.entries()];
if (entry.ms !== sandbox.graceMs) throw new Error("Wrong grace timer ms: " + entry.ms);
timers.delete(entryId);
entry.fn();
if (expired !== 1 || g.isWaiting) throw new Error("Grace expiry did not fire teardown");

// 3. Terminal "failed" cancels waiting timer and tears down immediately.
peer.connectionState = "disconnected";
g.handleStateChange(peer);
peer.connectionState = "failed";
g.handleStateChange(peer);
if (terminal !== 1 || g.isWaiting || timers.size !== 0) {
  throw new Error("Terminal failed did not cancel timer and tear down");
}

// 4. Service-worker controllerchange must NEVER reload mid-call; defers until session end.
let activePc = { connectionState: "connected" };
let reloads = 0, deferredReloads = 0, deferNotices = 0;
const swLive = sandbox.mkSw({
  getPc: () => activePc,
  onDeferred: () => { deferNotices += 1; },
  reload: () => { reloads += 1; },
  reloadDeferred: () => { deferredReloads += 1; },
});
swLive.onControllerChange();
if (reloads !== 0 || deferredReloads !== 0 || !swLive.pending || deferNotices !== 1) {
  throw new Error("SW controllerchange reloaded mid-call");
}
activePc = null;
swLive.onSessionEnded();
if (deferredReloads !== 1 || swLive.pending || !swLive.reloaded) {
  throw new Error("Deferred SW reload did not fire after session end");
}
swLive.onSessionEnded();
if (deferredReloads !== 1) throw new Error("Deferred SW reload fired twice");

// 5. Idle SW controllerchange reloads immediately once.
let idleReloads = 0;
const swIdle = sandbox.mkSw({
  getPc: () => null,
  reload: () => { idleReloads += 1; },
});
swIdle.onControllerChange();
swIdle.onControllerChange();
if (idleReloads !== 1) throw new Error("Idle SW reload count wrong: " + idleReloads);

console.log(JSON.stringify({ ok: true, graceMs: sandbox.graceMs }));
"""
        proc = subprocess.run(
            ["node", "-e", node_driver, str(CLIENT_DIR / "index.html")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(json.loads(proc.stdout.strip())["ok"])

    def test_parse_webrtc_offer_accepts_profile_and_extra_fields(self):
        raw = {"sdp": "v=0\r\n", "type": "offer", "profile": "android-pwa"}
        req = ms._parse_webrtc_offer(raw)
        self.assertEqual(req.sdp, "v=0\r\n")
        self.assertEqual(req.type, "offer")
        self.assertEqual(req.request_data, {"profile": "android-pwa"})
        self.assertIn("profile", raw)

        # CamelCase requestData + extra field merges cleanly without TypeError.
        req2 = ms._parse_webrtc_offer(
            {"sdp": "v=0\r\n", "type": "offer", "profile": "mobile", "requestData": {"client": "pwa"}}
        )
        self.assertEqual(req2.request_data, {"profile": "mobile", "client": "pwa"})

        # Missing required sdp/type yields HTTP 400 rather than 500 TypeError.
        with self.assertRaises(HTTPException) as ctx:
            ms._parse_webrtc_offer({"profile": "mobile"})
        self.assertEqual(ctx.exception.status_code, 400)

        # Exercise the FastAPI offer route end-to-end with an extra profile field.
        async def _call_offer():
            captured = {}

            async def _fake_handle(parsed_req, _cb):
                captured["req"] = parsed_req
                return {"sdp": "v=0-ans\r\n", "type": "answer", "pc_id": "pc-test-1"}

            class _FakeRequest:
                query_params = {"token": "test-offer-token"}
                headers = {}

                async def json(self):
                    return {"sdp": "v=0\r\n", "type": "offer", "profile": "mobile"}

            with mock.patch.dict(os.environ, {"MOBILE_ACCESS_TOKEN": "test-offer-token"}):
                with mock.patch.object(ms.webrtc_handler, "handle_web_request", side_effect=_fake_handle):
                    resp = await ms.offer(_FakeRequest())
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(captured["req"].sdp, "v=0\r\n")
            self.assertEqual(captured["req"].request_data, {"profile": "mobile"})

        asyncio.run(_call_offer())


class TestSpeechOutputReliability(unittest.TestCase):
    """Covers SCR-908 user intent: Vibherpunk Audio web app must produce audible speech
    across browser autoplay policies, WebAudio AudioContext interruptions, and cold TTS latency."""

    def test_audio_output_controller_unlocks_recovers_autoplay_and_falls_back_on_ctx_suspend(self):
        node_driver = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const uriMatch = html.match(/const SILENT_WAV_DATA_URI = "[^"]+";/);
const ctrlMatch = html.match(/function createAudioOutputController\([\s\S]*?^\}/m);
if (!uriMatch || !ctrlMatch) throw new Error("AudioOutputController block not found");

const sandbox = { Promise };
vm.runInNewContext(
  uriMatch[0] + "\n" + ctrlMatch[0] + "\nthis.SILENT = SILENT_WAV_DATA_URI; this.mk = createAudioOutputController;",
  sandbox
);

let srcAttr = "";
let playMode = "ok";
let playCalls = [];
const audioEl = {
  muted: true,
  srcObject: null,
  get src() { return srcAttr; },
  set src(v) { srcAttr = v; },
  getAttribute(k) { return k === "src" ? srcAttr : null; },
  removeAttribute(k) { if (k === "src") srcAttr = ""; },
  play() {
    playCalls.push({ src: srcAttr, hasObj: !!this.srcObject, muted: this.muted, mode: playMode });
    if (!this.srcObject && !srcAttr) {
      return Promise.reject(Object.assign(new Error("no source"), { name: "NotSupportedError" }));
    }
    if (playMode === "abort") {
      return Promise.reject(Object.assign(new Error("aborted by new load"), { name: "AbortError" }));
    }
    if (playMode === "block") {
      return Promise.reject(Object.assign(new Error("autoplay blocked"), { name: "NotAllowedError" }));
    }
    return Promise.resolve();
  },
};

let ctxState = "running";
const connections = [];
const audioCtx = { get state() { return ctxState; }, destination: { id: "dest" } };
const botAnalyser = { id: "analyser" };
const botGain = {
  id: "gain",
  connect(t) { connections.push(["gain->connect", t.id]); },
  disconnect() { connections.push(["gain->disconnect"]); },
};
const botSource = {
  id: "src",
  connect(t) { connections.push(["src->connect", t.id]); },
  disconnect(t) { connections.push(["src->disconnect", t ? t.id : "all"]); },
};

const logs = [];
const blockedEvents = [];
let hasStream = false;
const ctrl = sandbox.mk({
  getAudioEl: () => audioEl,
  getAudioCtx: () => audioCtx,
  getBotSource: () => botSource,
  getBotAnalyser: () => botAnalyser,
  getBotGain: () => botGain,
  hasRemoteStream: () => hasStream,
  onLog: (m) => logs.push(m),
  onBlockedChange: (b) => blockedEvents.push(b),
});

(async () => {
  // 1. Gesture unlock primes <audio> with a valid silent WAV so play() succeeds before srcObject.
  ctrl.unlockInGesture();
  if (!srcAttr.startsWith("data:audio/wav;base64,") || audioEl.muted !== false || playCalls.length !== 1) {
    throw new Error("Gesture unlock did not prime silent WAV and unmute: " + JSON.stringify({ srcAttr, muted: audioEl.muted, playCalls }));
  }

  // 2. Transient AbortError during src->srcObject handoff must not trigger a false autoplay block;
  //    real NotAllowedError surfaces playBlocked=true and clears when gesture retry succeeds.
  hasStream = true;
  audioEl.srcObject = { id: "remote-stream" };
  audioEl.removeAttribute("src");
  playMode = "abort";
  const okAbort = await ctrl.ensurePlaying("ontrack-handoff");
  if (okAbort !== false || ctrl.playBlocked || logs.some((l) => l.includes("AbortError"))) {
    throw new Error("Transient AbortError caused false autoplay block: " + JSON.stringify({ okAbort, blocked: ctrl.playBlocked, logs }));
  }
  playMode = "block";
  const ok1 = await ctrl.ensurePlaying("ontrack");
  if (ok1 !== false || !ctrl.playBlocked || !logs.some((l) => l.includes("NotAllowedError"))) {
    throw new Error("Blocked autoplay was silently swallowed: " + JSON.stringify({ ok1, blocked: ctrl.playBlocked, logs }));
  }
  playMode = "ok";
  const ok2 = await ctrl.ensurePlaying("gesture-retry");
  if (ok2 !== true || ctrl.playBlocked) {
    throw new Error("Gesture retry did not clear playBlocked: " + JSON.stringify({ ok2, blocked: ctrl.playBlocked }));
  }

  // 3. Activating WebAudio gain mutes <audio>; suspending/interrupting AudioContext MUST unmute
  //    <audio>, disconnect botGain (not botAnalyser), and resume direct playback.
  const activated = ctrl.maybeActivateGain(0.12);
  if (!activated || !ctrl.gainActive || audioEl.muted !== true) {
    throw new Error("Gain activation failed: " + JSON.stringify({ activated, gainActive: ctrl.gainActive, muted: audioEl.muted }));
  }
  ctxState = "interrupted";
  ctrl.handleAudioCtxStateChange();
  if (ctrl.gainActive !== false || audioEl.muted !== false) {
    throw new Error("Interrupted AudioContext left remoteAudio muted: " + JSON.stringify({ gainActive: ctrl.gainActive, muted: audioEl.muted }));
  }
  const disconnectedGain = connections.some((c) => c[0] === "src->disconnect" && c[1] === "gain");
  if (!disconnectedGain || playCalls.length < 4) {
    throw new Error("Fallback did not disconnect gain and resume <audio>: " + JSON.stringify({ connections, playCalls }));
  }

  // 4. Reset clears srcObject, src, muted, and blocked state.
  ctrl.reset();
  if (audioEl.srcObject !== null || srcAttr !== "" || audioEl.muted !== false || ctrl.playBlocked) {
    throw new Error("Reset left stale audio state");
  }
  console.log(JSON.stringify({ ok: true, blockedEvents, playCalls: playCalls.length }));
})().catch((e) => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(
            ["node", "-e", node_driver, str(CLIENT_DIR / "index.html")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(json.loads(proc.stdout.strip())["ok"])

    def test_qwen_tts_stop_frame_timeout_covers_cold_swap_latency(self):
        tts = ms.SpeakableQwen3TTSService(base_url="http://127.0.0.1:18083")
        self.assertGreaterEqual(
            tts._stop_frame_timeout_s,
            20.0,
            "Qwen3TTSService stop_frame_timeout_s must exceed cold/swap first-chunk spikes (>10s)",
        )


if __name__ == "__main__":
    unittest.main()
