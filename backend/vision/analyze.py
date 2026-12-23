"""Visual pipeline: decode timestamped frames, map them to Falcon's 25 fps slots, track faces, crop mouths.

The slot grid lives on the *audio* timeline: slot k covers audio samples [640k, 640k+640). Its
video-time is k/25 + (audio_start - video_start) + user offset, using container start times, and it
takes the decoded frame whose real timestamp is nearest (frames are never assumed evenly spaced).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from backend.config import VIDEO_FPS, CROP_SIZE
from backend.media.io import MediaInfo, MediaError
from backend.tracking.tracker import MultiFaceTracker, Speaker, TrackPolicy
from backend.vision.landmarks import TwoStageFaceLandmarker, crop_mouth


class Cancelled(Exception):
    pass


@dataclass
class SyncReport:
    n_slots: int
    n_frames_decoded: int
    n_frames_analysed: int
    container_offset_s: float
    user_offset_ms: float
    frame_interval_ms_median: float
    frame_interval_ms_std: float
    frame_interval_ms_max: float
    dropped_frame_gaps: int  # intervals > 1.5x median
    duplicated_slots: int  # consecutive slots mapped to the same frame
    slots_without_video: int
    slot_error_ms_mean: float
    slot_error_ms_max: float
    variable_frame_rate: bool
    measured_fps: float
    slot_frame: list[int] = field(default_factory=list)
    slot_error_ms: list[float] = field(default_factory=list)
    frame_times_ms: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in ("slot_frame", "slot_error_ms", "frame_times_ms")}
        return d


@dataclass
class AnalysisResult:
    speakers: list[Speaker]
    sync: SyncReport
    frame_size: tuple[int, int]
    thumbnails: dict[int, np.ndarray]  # track id -> BGR face image
    events: list[dict]
    merge_log: list[dict]
    faces_per_frame: list[int]
    seconds: float
    landmarks_ms_mean: float


def analyse_video(info: MediaInfo, n_slots: int, max_speakers: int = 3, max_side: int = 1280,
                  user_offset_ms: float = 0.0, min_track_seconds: float = 1.0,
                  progress: Callable[[float, str], None] | None = None,
                  cancel: Callable[[], bool] | None = None) -> AnalysisResult:
    import cv2
    if not info.has_video:
        raise MediaError("This file has no video track. Audio-only files can use the audio-only baseline.")
    cap = cv2.VideoCapture(info.path)
    if not cap.isOpened():
        raise MediaError("OpenCV could not open the video stream.")
    started = time.perf_counter()
    offset = info.av_start_offset + user_offset_ms / 1000.0
    slot_vt = np.arange(n_slots) / VIDEO_FPS + offset  # video-time of each slot (s)
    landmarker = TwoStageFaceLandmarker(max_faces=max(max_speakers + 1, 2))
    tracker = MultiFaceTracker(TrackPolicy(max_live_tracks=max_speakers + 5))
    thumbs: dict[int, tuple[float, np.ndarray]] = {}
    slot_frame = np.full(n_slots, -1, np.int64)
    slot_err = np.full(n_slots, np.nan, np.float64)
    frame_times: list[float] = []
    faces_per_frame: list[int] = []
    lm_ms: list[float] = []
    next_slot = 0
    prev = None  # (index, t, frame)
    scale = None
    analysed = 0
    total_est = max(1, info.video_frames or int(info.duration * (info.fps_average or 30)))

    def process(frame_idx: int, t: float, frame: np.ndarray, slots: list[int]):
        nonlocal analysed
        if not slots:
            return
        t0 = time.perf_counter()
        faces = landmarker.detect(frame, int(t * 1000))
        lm_ms.append((time.perf_counter() - t0) * 1000)
        analysed += 1
        faces_per_frame.append(len(faces))
        matches = tracker.update(t, faces)
        for tr, f in matches:
            cx, cy, side = tr.roi
            crop = crop_mouth(frame, cx, cy, side, CROP_SIZE)
            for s in slots:
                tr.slots.append(s)
                tr.crops.append(crop)
                tr.boxes.append(f.bbox)
                tr.mouths.append((cx, cy, side))
                tr.lips.append(f.lips)
                tr.yaw.append(f.yaw_deg)
                tr.mouth_open.append(f.mouth_open)
            frontal = abs(f.yaw_deg) + abs(f.pitch_deg) * 0.5 - f.face_width * 0.01
            if tr.tid not in thumbs or frontal < thumbs[tr.tid][0]:
                x0, y0, x1, y1 = f.bbox
                pad = 0.25 * (x1 - x0)
                h, w = frame.shape[:2]
                img = frame[int(max(0, y0 - pad)):int(min(h, y1 + pad)), int(max(0, x0 - pad)):int(min(w, x1 + pad))]
                if img.size:
                    thumbs[tr.tid] = (frontal, cv2.resize(img, (160, int(160 * img.shape[0] / max(img.shape[1], 1)))))

    idx = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if frame_times and t <= frame_times[-1] / 1000.0:
                # Some decoders report a stale position; fall back to nominal spacing.
                t = frame_times[-1] / 1000.0 + 1.0 / (info.fps_average or VIDEO_FPS)
            frame_times.append(t * 1000.0)
            if scale is None:
                h, w = frame.shape[:2]
                scale = min(1.0, max_side / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale))),
                                   interpolation=cv2.INTER_AREA)
            if prev is not None:
                # Slots up to the midpoint between prev and this frame belong to prev.
                mid = (prev[1] + t) / 2
                valid = []
                tolerance = max(1.5 / VIDEO_FPS, 0.75 * (t - prev[1]))
                while next_slot < n_slots and slot_vt[next_slot] <= mid:
                    err = abs(slot_vt[next_slot] - prev[1])
                    # A slot far before the first frame (video starts late) or inside a long
                    # dropped-frame gap has no matching picture: leave it unmapped (held later).
                    if err <= tolerance:
                        valid.append(next_slot)
                        slot_frame[next_slot] = prev[0]
                        slot_err[next_slot] = err * 1000
                    next_slot += 1
                process(prev[0], prev[1], prev[2], valid)
            prev = (idx, t, frame)
            if next_slot >= n_slots and t > slot_vt[-1] + 2.0 / VIDEO_FPS:
                break  # every slot is mapped; the rest of the video is not needed
            if cancel and cancel():
                raise Cancelled()
            if progress and idx % 10 == 0:
                progress(min(0.99, idx / total_est), f"Tracking faces · frame {idx}")
        if prev is not None:
            slots = []
            while next_slot < n_slots and slot_vt[next_slot] <= prev[1] + 1.5 / VIDEO_FPS:
                slots.append(next_slot)
                slot_frame[next_slot] = prev[0]
                slot_err[next_slot] = abs(slot_vt[next_slot] - prev[1]) * 1000
                next_slot += 1
            process(prev[0], prev[1], prev[2], slots)
    finally:
        cap.release()
        landmarker.close()
    if idx < 0:
        raise MediaError("No video frames could be decoded; the file may be corrupted.")
    ft = np.array(frame_times)
    intervals = np.diff(ft) if ft.size > 1 else np.array([1000 / VIDEO_FPS])
    med = float(np.median(intervals))
    mapped = slot_frame >= 0
    dup = int(np.sum((slot_frame[1:] == slot_frame[:-1]) & mapped[1:]))
    sync = SyncReport(
        n_slots=n_slots, n_frames_decoded=idx + 1, n_frames_analysed=analysed,
        container_offset_s=round(info.av_start_offset, 6), user_offset_ms=user_offset_ms,
        frame_interval_ms_median=round(med, 3), frame_interval_ms_std=round(float(np.std(intervals)), 3),
        frame_interval_ms_max=round(float(np.max(intervals)), 3),
        dropped_frame_gaps=int(np.sum(intervals > 1.5 * med)), duplicated_slots=dup,
        slots_without_video=int(np.sum(~mapped)),
        slot_error_ms_mean=round(float(np.nanmean(slot_err)) if mapped.any() else math.nan, 3),
        slot_error_ms_max=round(float(np.nanmax(slot_err)) if mapped.any() else math.nan, 3),
        variable_frame_rate=bool(np.std(intervals) > 0.1 * med),
        measured_fps=round(1000.0 / med, 3) if med > 0 else 0.0,
        slot_frame=slot_frame.tolist(), slot_error_ms=[None if np.isnan(e) else round(float(e), 2) for e in slot_err],
        frame_times_ms=[round(x, 3) for x in ft.tolist()],
    )
    min_slots = int(min_track_seconds * VIDEO_FPS)
    speakers = tracker.finalize(max_speakers, min_slots)
    h, w = (prev[2].shape[:2]) if prev is not None else (0, 0)
    return AnalysisResult(
        speakers=speakers, sync=sync, frame_size=(w, h),
        thumbnails={tid: img for tid, (_, img) in thumbs.items()},
        events=tracker.events, merge_log=getattr(tracker, "merge_log", []), faces_per_frame=faces_per_frame,
        seconds=time.perf_counter() - started, landmarks_ms_mean=float(np.mean(lm_ms)) if lm_ms else 0.0,
    )
