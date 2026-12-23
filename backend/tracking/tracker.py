"""Multi-face tracking with stable IDs.

Online stage (per analysed frame):
  * constant-velocity prediction of each track's face centre,
  * Hungarian assignment on normalised centre distance + appearance distance, with size gating,
  * grace period (crop held) -> OCCLUDED -> LOST, and appearance-based re-acquisition of LOST tracks.

Offline stage (after the whole clip): tracklets that never overlap in time and look alike are merged,
so a person who leaves and returns, or is briefly occluded, keeps one speaker ID. Speakers are numbered
left-to-right by where they first appear. Position is never the identity: two people who swap seats keep
their IDs as long as the tracker can follow the crossing or the appearance cue separates them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.vision.landmarks import FaceObservation

GRACE_S = 0.5
LOST_S = 3.0


def appearance_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Bhattacharyya distance between L1-normalised histograms, 0 (same) .. 1."""
    if a is None or b is None:
        return 0.5
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))))
    return float(np.sqrt(max(0.0, 1.0 - min(1.0, bc))))


@dataclass
class TrackPolicy:
    gate_distance: float = 1.2  # face widths
    gate_growth_per_s: float = 0.8  # gate widens while a track is missing
    size_ratio_limit: float = 1.8
    appearance_weight: float = 1.5
    reacquire_appearance: float = 0.30
    confirm_hits: int = 3
    max_live_tracks: int = 8


@dataclass
class Track:
    tid: int
    first_t: float
    last_t: float
    center: tuple[float, float]
    face_width: float
    velocity: tuple[float, float] = (0.0, 0.0)
    roi: tuple[float, float, float] | None = None  # cx, cy, side (smoothed)
    scale_ratios: list[float] = field(default_factory=list)
    appearance: np.ndarray | None = None
    hits: int = 0
    status: str = "TENTATIVE"
    # per-slot records written while this track is matched
    slots: list[int] = field(default_factory=list)
    crops: list[np.ndarray] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    mouths: list[tuple[float, float, float]] = field(default_factory=list)  # cx, cy, side of crop
    lips: list[list[tuple[float, float]]] = field(default_factory=list)
    yaw: list[float] = field(default_factory=list)
    mouth_open: list[float] = field(default_factory=list)
    reacquired: int = 0

    @property
    def scale_ratio(self) -> float:
        # Studio calibrates once at lock; we take the median of the first observations for stability.
        return float(np.median(self.scale_ratios)) if self.scale_ratios else 0.8

    def predicted_center(self, t: float) -> tuple[float, float]:
        dt = min(max(t - self.last_t, 0.0), 0.5)
        return (self.center[0] + self.velocity[0] * dt, self.center[1] + self.velocity[1] * dt)


class MultiFaceTracker:
    def __init__(self, policy: TrackPolicy | None = None):
        self.policy = policy or TrackPolicy()
        self.tracks: list[Track] = []
        self.retired: list[Track] = []
        self._next_id = 1
        self.events: list[dict] = []

    # ------------------------------------------------------------------ online
    def update(self, t: float, faces: list[FaceObservation]) -> list[tuple[Track, FaceObservation]]:
        p = self.policy
        live = [tr for tr in self.tracks if tr.status != "LOST"]
        matches: list[tuple[Track, FaceObservation]] = []
        unmatched_dets = list(range(len(faces)))
        if live and faces:
            cost = np.full((len(live), len(faces)), 1e6)
            for i, tr in enumerate(live):
                pc = tr.predicted_center(t)
                missing = max(0.0, t - tr.last_t)
                gate = p.gate_distance + p.gate_growth_per_s * min(missing, 2.0)
                for j, f in enumerate(faces):
                    scale = max(tr.face_width, f.face_width, 1.0)
                    d = float(np.hypot(f.center[0] - pc[0], f.center[1] - pc[1])) / scale
                    ratio = f.face_width / max(tr.face_width, 1e-6)
                    if d > gate or ratio > p.size_ratio_limit or ratio < 1 / p.size_ratio_limit:
                        continue
                    cost[i, j] = d + p.appearance_weight * appearance_distance(tr.appearance, f.appearance)
            rows, cols = linear_sum_assignment(cost)
            used = set()
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e5:
                    matches.append((live[r], faces[c]))
                    used.add(c)
            unmatched_dets = [j for j in range(len(faces)) if j not in used]
        # Re-acquire LOST tracks by appearance before creating new ones.
        lost = [tr for tr in self.tracks if tr.status == "LOST"]
        for j in list(unmatched_dets):
            f = faces[j]
            best, best_d = None, p.reacquire_appearance
            for tr in lost:
                d = appearance_distance(tr.appearance, f.appearance)
                if d < best_d:
                    best, best_d = tr, d
            if best is not None:
                best.status = "TRACKING"
                best.reacquired += 1
                self.events.append({"t": round(t, 3), "event": "reacquired", "track": best.tid, "appearance_distance": round(best_d, 3)})
                lost.remove(best)
                matches.append((best, f))
                unmatched_dets.remove(j)
        for j in unmatched_dets:
            if sum(1 for tr in self.tracks if tr.status != "LOST") >= p.max_live_tracks:
                break
            f = faces[j]
            tr = Track(tid=self._next_id, first_t=t, last_t=t, center=f.center, face_width=f.face_width,
                       appearance=f.appearance)
            self._next_id += 1
            self.tracks.append(tr)
            self.events.append({"t": round(t, 3), "event": "new_track", "track": tr.tid})
            matches.append((tr, f))
        matched_ids = set()
        for tr, f in matches:
            self._apply(tr, f, t)
            matched_ids.add(tr.tid)
        for tr in self.tracks:
            if tr.tid in matched_ids:
                continue
            missing = t - tr.last_t
            if tr.status == "TENTATIVE" and missing > GRACE_S:
                tr.status = "LOST"
            elif missing > LOST_S and tr.status != "LOST":
                tr.status = "LOST"
                self.events.append({"t": round(t, 3), "event": "lost", "track": tr.tid})
            elif missing > GRACE_S and tr.status == "TRACKING":
                tr.status = "OCCLUDED"
                self.events.append({"t": round(t, 3), "event": "occluded", "track": tr.tid})
        return matches

    def _apply(self, tr: Track, f: FaceObservation, t: float) -> None:
        dt = t - tr.last_t
        if dt > 1e-3 and tr.hits > 0:
            vx = (f.center[0] - tr.center[0]) / dt
            vy = (f.center[1] - tr.center[1]) / dt
            k = 0.4
            tr.velocity = (tr.velocity[0] * (1 - k) + vx * k, tr.velocity[1] * (1 - k) + vy * k)
        if tr.status == "OCCLUDED":
            self.events.append({"t": round(t, 3), "event": "visible_again", "track": tr.tid})
        tr.center, tr.face_width = f.center, f.face_width
        if len(tr.scale_ratios) < 15:
            tr.scale_ratios.append(f.scale_ratio)
        if f.appearance is not None:
            tr.appearance = f.appearance if tr.appearance is None else 0.9 * tr.appearance + 0.1 * f.appearance
        side_target = f.face_width * tr.scale_ratio
        cx, cy = f.mouth_center
        if tr.roi is None or dt > GRACE_S:
            tr.roi = (cx, cy, side_target)
        else:
            # Studio's exponential smoothing: 65 ms time constant for position, 220 ms for size.
            e = min(max(dt * 1000, 1), 160)
            a, b = 1 - np.exp(-e / 65), 1 - np.exp(-e / 220)
            r = tr.roi
            tr.roi = (r[0] + a * (cx - r[0]), r[1] + a * (cy - r[1]), r[2] + b * (side_target - r[2]))
        tr.last_t = t
        tr.hits += 1
        if tr.status in ("TENTATIVE", "OCCLUDED", "LOST") and tr.hits >= self.policy.confirm_hits:
            tr.status = "TRACKING"

    # ------------------------------------------------------------------ offline
    def finalize(self, max_speakers: int, min_slots: int, merge_appearance: float = 0.35) -> list["Speaker"]:
        tracks = [tr for tr in self.tracks if len(tr.slots) >= max(3, self.policy.confirm_hits)]
        groups = [[tr] for tr in sorted(tracks, key=lambda tr: -len(tr.slots))]

        def overlap(g1, g2) -> int:
            s1 = set(s for tr in g1 for s in tr.slots)
            return sum(1 for tr in g2 for s in tr.slots if s in s1)

        def app(g) -> np.ndarray | None:
            hs = [tr.appearance for tr in g if tr.appearance is not None]
            if not hs:
                return None
            w = np.array([len(tr.slots) for tr in g if tr.appearance is not None], dtype=np.float32)
            return np.average(np.stack(hs), axis=0, weights=w)

        merged = True
        merges: list[dict] = []
        while merged:
            merged = False
            best = None
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    if overlap(groups[i], groups[j]) > 2:
                        continue
                    d = appearance_distance(app(groups[i]), app(groups[j]))
                    if d < merge_appearance and (best is None or d < best[0]):
                        best = (d, i, j)
            if best:
                d, i, j = best
                merges.append({"into": groups[i][0].tid, "from": [tr.tid for tr in groups[j]], "appearance_distance": round(d, 3)})
                groups[i].extend(groups[j])
                del groups[j]
                merged = True
        groups = [g for g in groups if sum(len(tr.slots) for tr in g) >= min_slots]
        groups.sort(key=lambda g: -sum(len(tr.slots) for tr in g))
        groups = groups[:max_speakers]

        def first_x(g):
            first = min(g, key=lambda tr: tr.slots[0])
            return np.median([b[0] + b[2] for b in first.boxes[:10]]) / 2

        groups.sort(key=first_x)
        self.merge_log = merges
        return [Speaker(index=i + 1, tracklets=g) for i, g in enumerate(groups)]


@dataclass
class Speaker:
    index: int
    tracklets: list[Track]

    @property
    def track_ids(self) -> list[int]:
        return [tr.tid for tr in self.tracklets]

    def assemble(self, n_slots: int, crop_size: int = 96):
        """Per-slot crops (held across gaps), visibility mask and geometry for this speaker."""
        crops = np.zeros((n_slots, crop_size, crop_size), np.uint8)
        visible = np.zeros(n_slots, bool)
        boxes = np.full((n_slots, 4), np.nan, np.float32)
        mouths = np.full((n_slots, 3), np.nan, np.float32)
        yaw = np.full(n_slots, np.nan, np.float32)
        mopen = np.full(n_slots, np.nan, np.float32)
        lips: dict[int, list] = {}
        for tr in self.tracklets:
            for k, s in enumerate(tr.slots):
                if 0 <= s < n_slots and not visible[s]:
                    crops[s] = tr.crops[k]
                    visible[s] = True
                    boxes[s] = tr.boxes[k]
                    mouths[s] = tr.mouths[k]
                    yaw[s] = tr.yaw[k]
                    mopen[s] = tr.mouth_open[k]
                    lips[s] = tr.lips[k]
        idx = np.flatnonzero(visible)
        if idx.size:
            # Hold the last visible crop through gaps (Studio behaviour); before the first sighting,
            # use the first visible crop so the model sees this person's mouth, not another's.
            last = idx[0]
            for s in range(n_slots):
                if visible[s]:
                    last = s
                else:
                    crops[s] = crops[last] if s > idx[0] else crops[idx[0]]
        return crops, visible, boxes, mouths, yaw, mopen, lips
