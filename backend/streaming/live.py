"""Live engine: browser camera + microphone -> local Falcon per selected speaker -> browser mixer.

Transport (WebSocket, localhost only)
  client -> server  binary  [u8 kind][7 pad][f64 value][payload]
                     kind 1 audio: value = index of the first sample (16 kHz mono float32 payload)
                     kind 2 video: value = capture time on the audio clock in ms; payload = JPEG
                    text    {"type": "start"|"select"|"mode"|"stop"|"ping", ...}
  server -> client  binary  [u32 header length][JSON header][int16 streams back to back]
                     header = {"start": sample, "n": 8000, "streams": ["mix", <track ids>], ...}
                    text    {"type": "tracks"|"status"|"warning"|"error", ...}

Timing follows Falcon Studio: 2 s windows, a new window every 0.5 s hop, the emitted 0.5 s chunk ends
80 ms before the window end (right context), consecutive chunks are crossfaded over 20 ms, and a
window that would start more than one hop late is skipped (counted) instead of queueing latency.
Each selected speaker costs one Falcon window per hop; the performance mode limits how many run.

EP.006 additions (all optional, defaults unchanged):
  * hop and guard are per-engine settings (``hop_ms`` 500 | 250, ``guard_ms``). The model context is not
    changed by them: every window is still ``context_s`` long.
  * SELECTED mode: one target at a time (ECO's budget of one face), switching replaces the target.
  * a selection epoch: every change of the selected targets increments it; every output chunk carries the
    epoch it was produced under, so consumers (ASR, ECHO routing) can drop audio from an old selection.
  * if a single-target engine running a short hop overloads, it falls back to the 500 ms hop and says so.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from backend.config import SAMPLE_RATE, VIDEO_FPS, CROP_SIZE

log = logging.getLogger("phantom.live")
WINDOW, HOP, GUARD, FADE = 32000, 8000, 1280, 320
# Context length per window. 2 s is Falcon Studio's live setting; longer context costs more compute per
# window but measurably improves extraction (S03 synthetic, 2 s -> 4 s: +4.2 -> +6.9 dB mean SI-SDRi).
CONTEXTS = {2: 32000, 3: 48000, 4: 64000}
RING_SECONDS = 20
MODES = {"SELECTED": 1, "ECO": 1, "BALANCED": 2, "MAX": 3}
HOPS_MS = (500, 250)


class OutputSlicer:
    """Studio's joiner (studio/server.py OutputSlicer, Apache-2.0): crossfade aligned alternate predictions."""

    def __init__(self, hop: int = HOP, guard: int = GUARD):
        self.future = None
        self.last_end = None
        self.hop, self.guard = hop, guard

    def take(self, pred: np.ndarray, end: int) -> np.ndarray:
        w = pred.shape[0]
        start, stop = w - self.guard - self.hop, w - self.guard
        chunk = pred[start:stop].copy()
        if self.last_end is not None and end - self.last_end == self.hop and self.future is not None:
            ramp = np.linspace(0, 1, FADE, dtype=np.float32)
            chunk[:FADE] = self.future * (1 - ramp) + chunk[:FADE] * ramp
        self.future = pred[stop:stop + FADE].copy()
        self.last_end = end
        return np.clip(chunk, -1, 1)


class AudioRing:
    def __init__(self, seconds: int = RING_SECONDS):
        self.cap = seconds * SAMPLE_RATE
        self.buf = np.zeros(self.cap, np.float32)
        self.end = 0  # absolute index one past the newest sample
        self.lock = threading.Lock()
        self.gaps = 0

    def write(self, start: int, x: np.ndarray):
        with self.lock:
            if start > self.end:
                # missing samples (capture hiccup): fill with zeros and count it
                self.gaps += 1
                self._put(self.end, np.zeros(min(start - self.end, self.cap), np.float32))
                self.end = start
            elif start < self.end:
                x = x[self.end - start:]
                start = self.end
            if len(x):
                self._put(start, x)
                self.end = start + len(x)

    def _put(self, start: int, x: np.ndarray):
        i = start % self.cap
        n = len(x)
        first = min(n, self.cap - i)
        self.buf[i:i + first] = x[:first]
        if n > first:
            self.buf[: n - first] = x[first:]

    def read(self, start: int, stop: int) -> np.ndarray | None:
        with self.lock:
            if start < self.end - self.cap or stop > self.end or start < 0:
                return None
            idx = np.arange(start, stop) % self.cap
            return self.buf[idx].copy()


@dataclass
class LiveTrackCrops:
    tid: int
    crops: dict[int, np.ndarray] = field(default_factory=dict)  # slot -> crop
    last_slot: int = -1
    status: str = "TENTATIVE"

    def window(self, first_slot: int, n: int = 50) -> tuple[np.ndarray | None, float]:
        """n crops for slots [first_slot, first_slot+n): nearest earlier crop is held."""
        if not self.crops:
            return None, 0.0
        out = np.empty((n, CROP_SIZE, CROP_SIZE), np.uint8)
        keys = sorted(self.crops)
        held = None
        visible = 0
        ki = 0
        # earliest known crop as left padding (Studio pads a fresh target with its first valid frame)
        first_crop = self.crops[keys[0]]
        for j in range(n):
            s = first_slot + j
            while ki < len(keys) and keys[ki] <= s:
                held = self.crops[keys[ki]]
                if keys[ki] == s:
                    visible += 1
                ki += 1
            out[j] = held if held is not None else first_crop
        return out, visible / n

    def prune(self, before_slot: int):
        for k in [k for k in self.crops if k < before_slot]:
            if len(self.crops) <= 1:
                break
            del self.crops[k]


class LiveEngine:
    def __init__(self):
        self.running = False
        self.mode = "BALANCED"
        self.window = WINDOW  # samples of context per inference window (see CONTEXTS)
        self.hop = HOP        # samples between windows (EP.006: 8000 or 4000)
        self.guard = GUARD    # samples between the emitted chunk's end and the window end
        self.epoch = 0        # incremented on every change of the selected targets
        self._switch: dict | None = None  # {"t": perf time of the change, "epoch": n, "target": tid}
        self.on_chunk = None  # optional callback(target, epoch, start_sample, chunk) for downstream consumers
        self.on_mix = None    # optional callback(start_sample, mix_chunk)
        self.on_frame = None  # optional callback(t_ms, frame_bgr, faces) after each processed camera frame
        self.targets: list[int] = []  # priority order (user selection first)
        self.ring = AudioRing()
        self.video_q: queue.Queue = queue.Queue(maxsize=3)
        self.tracks: dict[int, LiveTrackCrops] = {}
        self.slicers: dict[int, OutputSlicer] = {}
        self.out_q: queue.Queue = queue.Queue(maxsize=64)
        self.stats = self._fresh_stats()
        self.lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self.tracker = None
        self.landmarker = None
        self.continuity = None
        self.next_end = None
        self.frame_size = (0, 0)
        self.device = None
        self.voiceprints: dict[int, np.ndarray] = {}
        self.recent_out: dict[int, deque] = {}

    @staticmethod
    def _fresh_stats() -> dict:
        return {"windows": 0, "skipped_windows": 0, "video_frames": 0, "video_dropped": 0, "vision_ms": deque(maxlen=50),
                "infer_ms": deque(maxlen=60), "hop_compute_ms": deque(maxlen=20), "frame_intervals": deque(maxlen=100),
                "last_frame_t": None, "overload_hops": 0, "started": time.time(), "audio_gaps": 0, "warnings": [],
                "av_lag_ms": deque(maxlen=50), "degraded": False, "switch_ms": deque(maxlen=50),
                "hop_fallback": False}

    # ------------------------------------------------------------------ lifecycle
    def set_context(self, seconds: int):
        with self.lock:
            self.window = CONTEXTS.get(int(seconds), WINDOW)
            for s in self.slicers.values():
                s.last_end = None  # windows of a different length must not be crossfaded together

    def _new_slicer(self) -> OutputSlicer:
        return OutputSlicer(self.hop, self.guard)

    def set_timing(self, hop_ms: int | None = None, guard_ms: int | None = None):
        """Change hop and/or guard. Existing slicers are replaced so no chunk is crossfaded with a
        prediction made under the old timing."""
        with self.lock:
            if hop_ms is not None:
                if int(hop_ms) not in HOPS_MS:
                    raise ValueError(f"hop_ms must be one of {HOPS_MS}")
                self.hop = int(hop_ms) * SAMPLE_RATE // 1000
            if guard_ms is not None:
                g = int(guard_ms)
                # the 20 ms crossfade reads FADE samples past the chunk end, so the guard can never be below it
                if not FADE * 1000 // SAMPLE_RATE <= g <= 200 or g % 20:
                    raise ValueError("guard_ms must be 20..200 in steps of 20")
                self.guard = g * SAMPLE_RATE // 1000
            self.slicers = {t: self._new_slicer() for t in self.slicers}
            self.next_end = None
            self.stats["hop_fallback"] = False

    def start(self, mode: str = "BALANCED", device: str = "auto", context_s: int = 2, hop_ms: int = 500,
              guard_ms: int = 80):
        from backend.separation.falcon import FalconExtractor
        from backend.tracking.tracker import MultiFaceTracker, TrackPolicy
        from backend.vision.landmarks import TwoStageFaceLandmarker
        from backend.identity.state_machine import ContinuityEngine
        self.stop()
        self._stop.clear()
        self.mode = mode if mode in MODES else "BALANCED"
        self.window = CONTEXTS.get(int(context_s), WINDOW)
        self.hop, self.guard = HOP, GUARD
        self.epoch, self._switch = 0, None
        self.fx = FalconExtractor.shared(device)
        self.device = self.fx.device
        self.landmarker = TwoStageFaceLandmarker(max_faces=4, det_side=640)
        self.tracker = MultiFaceTracker(TrackPolicy(max_live_tracks=6))
        self.continuity = ContinuityEngine()
        self.ring = AudioRing()
        self.tracks, self.slicers, self.targets = {}, {}, []
        self.voiceprints, self.recent_out = {}, {}
        self.stats = self._fresh_stats()
        self.next_end = None
        self.set_timing(hop_ms, guard_ms)
        self.running = True
        for fn, name in ((self._vision_loop, "phantom-vision"), (self._infer_loop, "phantom-infer"),
                         (self._identity_loop, "phantom-identity")):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self.running = False
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        self._threads = []
        if self.landmarker:
            self.landmarker.close()
            self.landmarker = None

    # ------------------------------------------------------------------ inputs
    def push_audio(self, start: int, pcm: np.ndarray):
        self.ring.write(start, pcm)
        self.stats["audio_gaps"] = self.ring.gaps

    def push_video(self, t_ms: float, jpeg: bytes):
        lt = self.stats["last_frame_t"]
        if lt is not None:
            self.stats["frame_intervals"].append(t_ms - lt)
        self.stats["last_frame_t"] = t_ms
        try:
            self.video_q.put_nowait((t_ms, jpeg))
        except queue.Full:
            try:
                self.video_q.get_nowait()  # drop the oldest frame, keep the newest
                self.stats["video_dropped"] += 1
            except queue.Empty:
                pass
            self.video_q.put_nowait((t_ms, jpeg))

    def select(self, targets: list[int]) -> int:
        """Set the targets (priority order). Returns the selection epoch."""
        with self.lock:
            new = [int(t) for t in targets][:6]
            if self.mode == "SELECTED":
                new = new[:1]
            if new != self.targets:
                self.epoch += 1
                added = [t for t in new if t not in self.targets]
                for t in added:  # a newly selected face starts a fresh output stream (no crossfade with old audio)
                    self.slicers[t] = self._new_slicer()
                self._switch = {"t": time.perf_counter(), "epoch": self.epoch, "target": new[0]} if new else None
            self.targets = new
            for t in self.targets:
                self.slicers.setdefault(t, self._new_slicer())
            return self.epoch

    # ------------------------------------------------------------------ workers
    def _vision_loop(self):
        import cv2
        from backend.vision.landmarks import crop_mouth
        while not self._stop.is_set():
            try:
                t_ms, jpeg = self.video_q.get(timeout=0.2)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            self.frame_size = (frame.shape[1], frame.shape[0])
            faces = self.landmarker.detect(frame)
            t = t_ms / 1000.0
            matches = self.tracker.update(t, faces)
            slot = int(round(t * VIDEO_FPS))
            payload = []
            with self.lock:
                for tr, f in matches:
                    lt = self.tracks.setdefault(tr.tid, LiveTrackCrops(tr.tid))
                    cx, cy, side = tr.roi
                    crop = crop_mouth(frame, cx, cy, side, CROP_SIZE)
                    # fill skipped slots since the previous frame with this crop (duplicate, counted)
                    for s in range(max(lt.last_slot + 1, slot - 3), slot + 1):
                        lt.crops[s] = crop
                    lt.last_slot = slot
                    lt.prune(slot - 150)
                for tr in self.tracker.tracks:
                    lt = self.tracks.get(tr.tid)
                    if lt:
                        lt.status = tr.status
                matched = {tr.tid: f for tr, f in matches}
                for tr in self.tracker.tracks:
                    if tr.status == "LOST" and tr.tid not in matched:
                        continue
                    f = matched.get(tr.tid)
                    payload.append({"id": tr.tid, "status": tr.status,
                                    "box": [round(v, 1) for v in f.bbox] if f else None,
                                    "mouth": [round(v, 1) for v in tr.roi] if tr.roi else None,
                                    "lips": [[round(x, 1), round(y, 1)] for x, y in f.lips] if f else None,
                                    "yaw": round(f.yaw_deg, 1) if f else None})
            ms = (time.perf_counter() - t0) * 1000
            self.stats["vision_ms"].append(ms)
            self.stats["video_frames"] += 1
            audio_now_ms = self.ring.end / SAMPLE_RATE * 1000
            self.stats["av_lag_ms"].append(audio_now_ms - t_ms)
            self._emit_json({"type": "tracks", "t_ms": round(t_ms, 1), "frame": self.frame_size, "faces": payload,
                             "vision_ms": round(ms, 1)})
            if self.on_frame is not None:
                try:
                    self.on_frame(t_ms, frame, payload)
                except Exception:  # noqa: BLE001  a consumer must never stop the vision thread
                    log.exception("on_frame consumer failed")

    def _infer_loop(self):
        while not self._stop.is_set():
            end_avail = self.ring.end
            if self.next_end is None:
                if end_avail >= self.hop:
                    self.next_end = (end_avail // self.hop) * self.hop
                else:
                    time.sleep(0.02)
                    continue
            if end_avail < self.next_end:
                time.sleep(0.01)
                continue
            # stale-window policy: never run more than one hop behind
            if end_avail - self.next_end >= 2 * self.hop:
                skipped = (end_avail - self.next_end) // self.hop - 1
                self.stats["skipped_windows"] += int(skipped)
                self.next_end += int(skipped) * self.hop
                for s in self.slicers.values():
                    s.last_end = None
            E = self.next_end
            self.next_end += self.hop
            # give the vision thread up to 120 ms to deliver frames up to the window end
            deadline = time.perf_counter() + 0.12
            while time.perf_counter() < deadline and (self.stats["last_frame_t"] or 0) / 1000 * SAMPLE_RATE < E - 640:
                time.sleep(0.005)
            try:
                self._run_window(E)
            except Exception as exc:  # noqa: BLE001  one bad window must never stop the live engine
                log.exception("live window failed")
                self.stats["window_errors"] = self.stats.get("window_errors", 0) + 1
                self._emit_json({"type": "error", "message": f"window failed: {exc}"[:300]})

    def _run_window(self, E: int):
        t0 = time.perf_counter()
        W = self.window
        start = E - W
        mix = self.ring.read(max(0, start), E)
        if mix is None:
            return
        if start < 0:  # first seconds: silent left context, as Studio does
            mix = np.concatenate([np.zeros(-start, np.float32), mix])
        first_slot = start // 640
        with self.lock:
            budget = MODES[self.mode]
            if self.stats["degraded"]:
                budget = max(1, budget - 1)
            targets = [t for t in self.targets if t in self.tracks][:budget]
            epoch = self.epoch
            crops = {t: self.tracks[t].window(first_slot, W // 640) for t in targets}
        streams = {"mix": mix[W - self.guard - self.hop:W - self.guard].copy()}
        infer = {}
        vis = {}
        for t in targets:
            c, visible = crops[t]
            if c is None:
                continue
            ti = time.perf_counter()
            try:
                if W == WINDOW:
                    pred = self.fx.window(mix.astype(np.float32), c)
                else:
                    with self.fx.lock:
                        pred = self.fx._run(mix.astype(np.float32), c)
            except Exception as exc:  # noqa: BLE001
                self._emit_json({"type": "error", "message": f"Falcon window failed: {exc}"[:300]})
                continue
            infer[t] = round((time.perf_counter() - ti) * 1000, 1)
            self.stats["infer_ms"].append(infer[t])
            chunk = self.slicers.setdefault(t, self._new_slicer()).take(pred, E)
            streams[str(t)] = chunk
            vis[t] = round(visible, 2)
            dq = self.recent_out.setdefault(t, deque(maxlen=8))
            dq.append(chunk)
        compute = (time.perf_counter() - t0) * 1000
        sw = self._switch
        if sw is not None and sw["target"] in infer:
            # selection change -> first output chunk of the new target leaves the engine
            self.stats["switch_ms"].append(round((time.perf_counter() - sw["t"]) * 1000, 1))
            self._switch = None
        self.stats["hop_compute_ms"].append(compute)
        self.stats["windows"] += 1
        hop_ms = self.hop / SAMPLE_RATE * 1000
        if compute > 0.9 * hop_ms:
            # A hop that took several hops' worth of time counts that many times, so a slow machine
            # (e.g. CPU-only, seconds per hop) degrades after one or two windows instead of never
            # reaching the threshold. Capped so that recovery stays possible.
            self.stats["overload_hops"] = min(8, self.stats["overload_hops"] + max(1, int(compute // hop_ms)))
            if self.stats["overload_hops"] >= 4 and MODES[self.mode] == 1 and self.hop < HOP:
                # one target cannot be dropped: fall back to the stable 500 ms hop instead
                self.hop = HOP
                self.slicers = {t: self._new_slicer() for t in self.slicers}
                self.next_end = None
                self.stats["hop_fallback"] = True
                self.stats["overload_hops"] = 0
                self._emit_json({"type": "warning", "code": "hop_fallback",
                                 "message": f"{compute:.0f} ms per {hop_ms:.0f} ms hop is not sustainable here. "
                                            "Fell back to the 500 ms hop."})
            elif self.stats["overload_hops"] >= 4 and not self.stats["degraded"] and MODES[self.mode] > 1:
                self.stats["degraded"] = True
                self._emit_json({"type": "warning", "code": "overload",
                                 "message": f"{self.mode} cannot keep up ({compute:.0f} ms per {hop_ms:.0f} ms hop). "
                                            "Dropped the lowest-priority speaker until load falls."})
        else:
            self.stats["overload_hops"] = max(0, self.stats["overload_hops"] - 1)
            if self.stats["degraded"] and self.stats["overload_hops"] == 0 and compute < 0.5 * hop_ms:
                self.stats["degraded"] = False
        header = {"start": E - self.guard - self.hop, "n": self.hop, "streams": list(streams.keys()), "infer_ms": infer,
                  "compute_ms": round(compute, 1), "visible": vis, "window_end": E, "sent_perf": time.time(),
                  "epoch": epoch, "guard": self.guard}
        if self.on_mix is not None:
            try:
                self.on_mix(E - self.guard - self.hop, streams["mix"])
            except Exception:  # noqa: BLE001  a consumer must never stop the audio engine
                log.exception("on_mix consumer failed")
        if self.on_chunk is not None:
            for t in infer:
                try:
                    self.on_chunk(t, epoch, E - self.guard - self.hop, streams[str(t)])
                except Exception:  # noqa: BLE001
                    log.exception("on_chunk consumer failed")
        hb = json.dumps(header).encode()
        body = b"".join((np.clip(s, -1, 1) * 32767).astype("<i2").tobytes() for s in streams.values())
        self._emit_bytes(struct.pack("<I", len(hb)) + hb + body)

    def _identity_loop(self):
        """Every ~1.5 s: voice verification of each target's recent output + continuity states."""
        from backend.identity.embedder import SpeakerEmbedder, cosine
        try:
            emb = SpeakerEmbedder.shared()
        except Exception as exc:  # noqa: BLE001
            log.warning("identity disabled: %s", exc)
            emb = None
        while not self._stop.wait(1.5):
            now = self.ring.end / SAMPLE_RATE
            with self.lock:
                targets = list(self.targets)
                status = {t: self.tracks[t].status for t in targets if t in self.tracks}
            voices = {}
            for t in targets:
                dq = self.recent_out.get(t)
                if not dq or len(dq) < 4:
                    continue
                x = np.concatenate(list(dq)[-6:])
                level = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
                active = level > -45
                if emb is None or not active:
                    voices[t] = (active, None)
                    continue
                e = emb.embed(x)
                if status.get(t) == "TRACKING" and t not in self.voiceprints:
                    self.voiceprints[t] = e  # enrol from a visible, active stretch
                elif status.get(t) == "TRACKING" and t in self.voiceprints:
                    self.voiceprints[t] = 0.9 * self.voiceprints[t] + 0.1 * e
                if self.voiceprints:
                    scores = {k: cosine(e, v) for k, v in self.voiceprints.items()}
                    best = max(scores, key=scores.get)
                    srt = sorted(scores.values(), reverse=True)
                    margin = srt[0] - (srt[1] if len(srt) > 1 else 0.0)
                    voices[t] = (active, {"score": scores.get(t), "best": best, "margin": margin})
                else:
                    voices[t] = (active, None)
            states = []
            for t in targets:
                active, v = voices.get(t, (False, None))
                st = self.continuity.update(t, now, status.get(t, "LOST"), active, v)
                states.append(st.public())
            self._emit_json({"type": "identity", "states": states})
            self._emit_json({"type": "status", **self.public_status()})

    # ------------------------------------------------------------------ outputs
    def _emit_json(self, obj: dict):
        try:
            text = json.dumps(obj, allow_nan=False)
        except ValueError:  # NaN/inf would be emitted as bare Infinity, which browsers refuse to parse
            text = json.dumps(_finite(obj))
        self._emit(("text", text))

    def _emit_bytes(self, b: bytes):
        self._emit(("bytes", b))

    def _emit(self, item):
        try:
            self.out_q.put_nowait(item)
        except queue.Full:
            try:
                self.out_q.get_nowait()
            except queue.Empty:
                pass
            self.out_q.put_nowait(item)

    def public_status(self) -> dict:
        s = self.stats
        def med(d):
            return round(float(np.median(d)), 1) if d else None
        def p95(d):
            return round(float(np.percentile(d, 95)), 1) if d else None
        fi = list(s["frame_intervals"])
        return _finite({"running": self.running, "mode": self.mode, "device": self.device, "targets": self.targets,
                "context_s": self.window / SAMPLE_RATE, "hop_ms": self.hop * 1000 // SAMPLE_RATE,
                "guard_ms": self.guard * 1000 // SAMPLE_RATE, "epoch": self.epoch, "hop_fallback": s["hop_fallback"],
                "switch_ms_median": med(s["switch_ms"]), "switch_ms_p95": p95(s["switch_ms"]),
                "budget": MODES.get(self.mode, 2), "degraded": s["degraded"], "windows": s["windows"],
                "skipped_windows": s["skipped_windows"], "video_frames": s["video_frames"],
                "video_dropped": s["video_dropped"], "audio_gaps": s["audio_gaps"],
                "infer_ms_median": med(s["infer_ms"]), "infer_ms_p95": p95(s["infer_ms"]),
                "hop_compute_ms_median": med(s["hop_compute_ms"]), "vision_ms_median": med(s["vision_ms"]),
                "frame_interval_ms_median": med(fi), "frame_interval_ms_std": round(float(np.std(fi)), 1) if fi else None,
                "camera_fps": round(1000 / float(np.median(fi)), 1) if fi and float(np.median(fi)) > 0 else None,
                "av_lag_ms_median": med(s["av_lag_ms"]),
                "audio_seconds": round(self.ring.end / SAMPLE_RATE, 1),
                "uptime_s": round(time.time() - s["started"], 1)})


def _finite(x):
    """Replace NaN / infinity by None, recursively (JSON has no representation for them)."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


async def serve_live(ws, eng: LiveEngine, ext=None):
    """Bridge one browser connection to the engine. Only one live client at a time.

    ext (optional, EP.006 Fusion): an object with on_started(), on_stopping() and handle(message) -> reply |
    NOT_HANDLED. handle() sees every text message first; /ws/live passes no ext and behaves as before."""
    from fastapi import WebSocketDisconnect
    await ws.accept()
    loop = asyncio.get_running_loop()
    sender_stop = asyncio.Event()

    async def sender():
        while not sender_stop.is_set():
            try:
                kind, item = await loop.run_in_executor(None, lambda: eng.out_q.get(timeout=0.25))
            except queue.Empty:
                continue
            except Exception:
                break
            try:
                if kind == "text":
                    await ws.send_text(item)
                else:
                    await ws.send_bytes(item)
            except Exception:
                break

    task = asyncio.create_task(sender())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                b = msg["bytes"]
                if len(b) < 16 or not eng.running:
                    continue
                kind = b[0]
                value = struct.unpack("<d", b[8:16])[0]
                if kind == 1:
                    eng.push_audio(int(value), np.frombuffer(b[16:], "<f4").astype(np.float32))
                elif kind == 2:
                    eng.push_video(value, b[16:])
            elif msg.get("text"):
                data = json.loads(msg["text"])
                typ = data.get("type")
                if ext is not None and typ not in ("start", "stop", "ping"):
                    reply = await asyncio.to_thread(ext.handle, data)
                    if reply is not getattr(ext, "NOT_HANDLED", None):
                        if reply is not None:
                            try:
                                await ws.send_text(json.dumps(reply))
                            except (WebSocketDisconnect, RuntimeError):
                                break  # the client closed (e.g. right after END SESSION)
                        continue
                if typ == "start":
                    try:
                        await asyncio.to_thread(eng.start, data.get("mode", "BALANCED"), data.get("device", "auto"),
                                                int(data.get("context", 2)), int(data.get("hop_ms", 500)),
                                                int(data.get("guard_ms", 80)))
                        await ws.send_text(json.dumps({"type": "started", "device": eng.device, "mode": eng.mode,
                                                       "context_s": eng.window / SAMPLE_RATE,
                                                       "hop_ms": eng.hop * 1000 // SAMPLE_RATE,
                                                       "guard_ms": eng.guard * 1000 // SAMPLE_RATE}))
                        if ext is not None:
                            await asyncio.to_thread(ext.on_started)
                    except Exception as exc:  # noqa: BLE001
                        await ws.send_text(json.dumps({"type": "error", "message": f"Could not start: {exc}"[:300]}))
                elif typ == "select":
                    ep = eng.select(data.get("targets", []))
                    await ws.send_text(json.dumps({"type": "selected", "targets": eng.targets, "epoch": ep}))
                elif typ == "timing":
                    try:
                        eng.set_timing(data.get("hop_ms"), data.get("guard_ms"))
                    except ValueError as exc:
                        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
                elif typ == "mode":
                    if data.get("mode") in MODES:
                        eng.mode = data["mode"]
                        eng.stats["degraded"] = False
                elif typ == "context":
                    eng.set_context(int(data.get("seconds", 2)))
                    eng.stats["degraded"] = False
                elif typ == "stop":
                    if ext is not None:
                        await asyncio.to_thread(ext.on_stopping)
                    await asyncio.to_thread(eng.stop)
                    try:
                        await ws.send_text(json.dumps({"type": "stopped", "status": eng.public_status()}))
                    except (WebSocketDisconnect, RuntimeError):
                        break  # client closed right after sending stop; nothing left to tell it
                elif typ == "ping":
                    await ws.send_text(json.dumps({"type": "pong", "t": data.get("t"), "server": time.time()}))
    except WebSocketDisconnect:
        pass
    finally:
        sender_stop.set()
        if ext is not None:
            await asyncio.to_thread(ext.on_stopping)
        await asyncio.to_thread(eng.stop)
        task.cancel()
