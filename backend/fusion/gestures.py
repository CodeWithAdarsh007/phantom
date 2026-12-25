"""Gesture selection (EP.006, KINETIC-style): choose whom PHANTOM listens to with a hand.

Two gestures, both held for a dwell time so a passing hand never selects anyone:

* POINT at a face (index finger straight, ring and pinky curled) for ``point_dwell_s`` -> that face.
  The pointer's own face (the face nearest the wrist) is excluded. The ray runs from the index knuckle
  through the fingertip; a face is a candidate when its centre lies ahead of the hand and within
  ``ray_tol`` face widths of the ray. If a second face is nearly as close to the ray, the gesture is
  AMBIGUOUS and nothing is selected.
* OPEN PALM raised next to one's own face for ``palm_dwell_s`` -> that face ("listen to me").
* Several hands that name *different* people at the same moment (two raised palms, or a point and a palm at two
  people) are AMBIGUOUS too: the selector never picks one of them.

After a selection there is a ``cooldown_s`` and the hand must release (no candidate for ``rearm_s``)
before the next one. Every selection goes through the attention controller like a mouse click.

Coordinates: everything here is in the camera's own (sensor) pixel coordinates, the same space as the
face boxes, so a mirrored preview in the browser cannot flip left and right. Only drawing is mirrored.

The feature definitions (finger straightness from 3-D world landmarks, pointing, open hand) are ported
from PROJECT KINETIC's ``frontend/src/hand/features.ts``.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("phantom.fusion.gestures")

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17


@dataclass
class GestureConfig:
    point_dwell_s: float = 0.7
    palm_dwell_s: float = 1.0
    cooldown_s: float = 1.5
    rearm_s: float = 0.3
    max_gap_s: float = 0.25       # a candidate may disappear this long (missed frame) without restarting
    ray_tol: float = 0.9          # face centre within this many face widths of the pointing ray
    ambiguity_gap: float = 0.45   # runner-up must be this many face widths further from the ray
    owner_max: float = 3.5        # wrist within this many face widths of a face -> that face is the pointer
    palm_near: float = 2.2        # open palm within this many face widths of a face centre -> "me"
    min_score: float = 0.6


def features(lm: np.ndarray, world: np.ndarray) -> dict:
    """lm: (21, 2) pixels; world: (21, 3) metres. Port of KINETIC's features()."""
    d2 = lambda a, b: float(np.hypot(*(lm[a] - lm[b])))
    d3 = lambda a, b: float(np.linalg.norm(world[a] - world[b]))
    palm = max(d2(WRIST, MIDDLE_MCP), 1.15 * d2(INDEX_MCP, PINKY_MCP), 1e-4)
    palm3 = max(d3(WRIST, MIDDLE_MCP), 1e-4)
    pinch = 0.65 * (d2(THUMB_TIP, INDEX_TIP) / palm) + 0.35 * (d3(THUMB_TIP, INDEX_TIP) / palm3)

    def straight(a, b, c, t):
        return d3(a, t) / (d3(a, b) + d3(b, c) + d3(c, t) + 1e-6)

    ext = [straight(1, 2, 3, 4) > 0.9 and d3(THUMB_TIP, INDEX_MCP) / palm3 > 0.55] + \
          [straight(k, k + 1, k + 2, k + 3) > 0.88 for k in (5, 9, 13, 17)]
    spread = d3(INDEX_TIP, 20) / palm3
    centre = (lm[WRIST] + lm[MIDDLE_MCP] + lm[INDEX_MCP] + lm[PINKY_MCP]) / 4
    return {"palm": palm, "pinch": pinch, "extended": ext, "reach": straight(5, 6, 7, 8), "centre": centre,
            "pointing": ext[1] and not ext[3] and not ext[4],
            "open": all(ext) and spread > 0.6 and pinch > 0.6,
            "fist": not ext[1] and not ext[2] and not ext[3] and d3(INDEX_MCP, INDEX_TIP) / palm3 < 0.5}


def _face_geom(f: dict):
    x0, y0, x1, y1 = f["box"]
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2]), max(x1 - x0, 1.0)


class GestureSelector:
    """Pure decision logic. update() once per hand frame; returns the public gesture state, with
    ``fire`` set to a track id on the frame a selection should happen."""

    def __init__(self, cfg: GestureConfig | None = None):
        self.cfg = cfg or GestureConfig()
        self.key = None          # (kind, track) being held
        self.started = 0.0
        self.last_seen = -1e9
        self.cooldown_until = -1e9
        self.armed = True
        self.last_candidate_t = -1e9

    def _point(self, f, lm, faces):
        c = self.cfg
        origin = lm[INDEX_MCP]
        d = lm[INDEX_TIP] - origin
        n = float(np.hypot(*d))
        if n < 1e-3:
            return None, "finger too short in view"
        d = d / n
        geo = [(fc["id"], *_face_geom(fc)) for fc in faces]
        owner = None
        if geo:
            dist = [(float(np.hypot(*(lm[WRIST] - ctr))) / w, tid) for tid, ctr, w in geo]
            dmin, tid = min(dist)
            if dmin <= c.owner_max:
                owner = tid
        cands = []
        for tid, ctr, w in geo:
            if tid == owner:
                continue
            v = ctr - origin
            along = float(v @ d)
            if along <= 0:
                continue
            perp = abs(float(v[0] * d[1] - v[1] * d[0])) / w
            if perp <= c.ray_tol:
                cands.append((perp, tid))
        if not cands:
            return None, "pointing, but not at another face"
        cands.sort()
        if len(cands) > 1 and cands[1][0] - cands[0][0] < c.ambiguity_gap:
            return "AMBIGUOUS", f"pointing between faces {cands[0][1]} and {cands[1][1]}"
        return ("POINT", cands[0][1]), f"pointing at face {cands[0][1]}"

    def _palm(self, f, faces):
        c = self.cfg
        best = None
        for fc in faces:
            ctr, w = _face_geom(fc)
            r = float(np.hypot(*(f["centre"] - ctr))) / w
            if r <= c.palm_near and (best is None or r < best[0]):
                best = (r, fc["id"])
        if best is None:
            return None, "open palm, not next to a face"
        return ("PALM", best[1]), f"open palm beside face {best[1]}"

    def update(self, t: float, hands: list[dict], faces: list[dict], current: int | None) -> dict:
        c = self.cfg
        faces = [f for f in faces if f.get("box")]
        cand, reason, gesture = None, "no hand in view", None
        found = []  # (candidate, reason, gesture) of every hand that names someone
        for h in hands:
            if h.get("score", 1.0) < c.min_score:
                continue
            lm, world = np.asarray(h["lm"], float), np.asarray(h["world"], float)
            f = features(lm, world)
            hc = None
            if f["pointing"] and f["reach"] > 0.8:
                gesture = "POINT"
                hc, reason = self._point(f, lm, faces)
            elif f["open"]:
                gesture = "PALM"
                hc, reason = self._palm(f, faces)
            else:
                reason = "hand seen, no selection gesture"
            if hc == "AMBIGUOUS":
                found = [(hc, reason, gesture)]
                break
            if hc is not None:
                found.append((hc, reason, gesture))
        if found:
            cand, reason, gesture = found[0]
            if cand != "AMBIGUOUS" and len({fc[1] for fc, _, _ in found}) > 1:
                # two hands name two different people (e.g. both raise a palm): never pick one of them
                cand, reason = "AMBIGUOUS", "two hands select different people"
        out = {"gesture": gesture, "reason": reason, "candidate": None, "progress": 0.0, "fire": None,
               "cooldown_s": round(max(0.0, self.cooldown_until - t), 2), "state": "IDLE"}
        if cand == "AMBIGUOUS":
            self.key = None
            out["state"] = "AMBIGUOUS"
            self.last_candidate_t = t
            return out
        if cand is None:
            if t - self.last_seen > c.max_gap_s:
                self.key = None
            if t - self.last_candidate_t >= c.rearm_s:
                self.armed = True
            out["state"] = "COOLDOWN" if t < self.cooldown_until else ("HAND" if hands else "NO_HAND")
            return out
        self.last_candidate_t = t
        if cand != self.key or t - self.last_seen > c.max_gap_s:
            self.key, self.started = cand, t
        self.last_seen = t
        kind, tid = cand
        dwell = c.point_dwell_s if kind == "POINT" else c.palm_dwell_s
        out["candidate"] = tid
        out["progress"] = round(min(1.0, (t - self.started) / dwell), 2)
        if t < self.cooldown_until:
            out["state"] = "COOLDOWN"
        elif not self.armed:
            out["state"] = "RELEASE_TO_REARM"
        elif tid == current:
            out["state"] = "ALREADY_SELECTED"
        elif out["progress"] >= 1.0:
            out["state"] = "SELECTED"
            out["fire"] = tid
            self.cooldown_until = t + c.cooldown_s
            self.armed = False
            self.key = None
        else:
            out["state"] = "DWELL"
        return out


class HandWorker:
    """Runs MediaPipe Hand Landmarker (CPU) on the newest camera frame, ~12 times a second, in its own
    thread, and feeds GestureSelector. Frames are dropped, never queued."""

    def __init__(self, model_path, on_state, rate_hz: float = 12.0):
        self.model_path = str(model_path)
        self.on_state = on_state
        self.period = 1.0 / rate_hz
        self.selector = GestureSelector()
        self._frame = None
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self.current: int | None = None
        self.ms: list[float] = []
        self.error: str | None = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="fusion-hands", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self._thread:
            self._thread.join(timeout=2)
        self._thread = None

    def push(self, t_ms: float, frame_bgr, faces: list[dict]):
        with self._cv:
            self._frame = (t_ms, frame_bgr, faces)
            self._cv.notify()

    def _loop(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as mpv
            opts = mpv.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=self.model_path),
                                            running_mode=mpv.RunningMode.VIDEO, num_hands=2,
                                            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
            lmk = mpv.HandLandmarker.create_from_options(opts)
        except Exception as exc:  # noqa: BLE001
            self.error = f"hand tracking unavailable: {exc}"[:300]
            log.warning(self.error)
            self.on_state({"type": "gesture", "state": "UNAVAILABLE", "reason": self.error, "hands": []})
            return
        last_ts = -1
        next_t = 0.0
        try:
            while not self._stop.is_set():
                with self._cv:
                    while self._frame is None and not self._stop.is_set():
                        self._cv.wait(0.25)
                    if self._stop.is_set():
                        break
                    t_ms, frame, faces = self._frame
                    self._frame = None
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(next_t - now)
                next_t = time.perf_counter() + self.period
                ts = max(int(t_ms), last_ts + 1)
                last_ts = ts
                t0 = time.perf_counter()
                rgb = np.ascontiguousarray(frame[:, :, ::-1])
                res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                ms = (time.perf_counter() - t0) * 1000
                self.ms = (self.ms + [ms])[-50:]
                H, W = frame.shape[:2]
                hands = []
                for i, pts in enumerate(res.hand_landmarks or []):
                    lm = [[p.x * W, p.y * H] for p in pts]
                    world = [[p.x, p.y, p.z] for p in res.hand_world_landmarks[i]]
                    score = res.handedness[i][0].score if res.handedness and res.handedness[i] else 1.0
                    hands.append({"lm": lm, "world": world, "score": float(score)})
                st = self.selector.update(t_ms / 1000.0, hands, faces, self.current)
                st.update({"type": "gesture", "hand_ms": round(ms, 1),
                           "hands": [[[round(x), round(y)] for x, y in h["lm"]] for h in hands]})
                self.on_state(st)
        finally:
            lmk.close()
