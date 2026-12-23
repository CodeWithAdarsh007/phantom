"""MediaPipe Face Landmarker (478 points) wrapper and per-face geometry.

Geometry follows Falcon Studio's mouth tracker (studio/web/mouth-tracker.js, Apache-2.0):
a square crop centred between the mouth corners (61, 291), scaled from face width (234-454)
with a ratio calibrated once from the mouth width (2.13 x mouth/face, clamped 0.45-1.1).
This is a geometric crop, not the affine landmark alignment used to build Falcon's training data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from backend.config import MODELS_DIR

OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP_TOP, INNER_LIP_BOTTOM = 13, 14
FACE_LEFT, FACE_RIGHT, NOSE, MOUTH_L, MOUTH_R = 234, 454, 1, 61, 291
LANDMARKER_PATH = MODELS_DIR / "mediapipe" / "face_landmarker.task"


@dataclass
class FaceObservation:
    """One detected face in one frame, pixel units of the analysed frame."""
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1
    mouth_center: tuple[float, float]
    face_width: float
    mouth_width: float
    mouth_open: float  # inner-lip gap / mouth width (unitless)
    yaw_deg: float
    pitch_deg: float
    lips: list[tuple[float, float]] = field(default_factory=list)
    face_points: np.ndarray | None = None  # (478, 2) for export, optional
    appearance: np.ndarray | None = None  # HSV histogram, L1-normalised
    detector_score: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    @property
    def scale_ratio(self) -> float:
        return float(np.clip(2.13 * self.mouth_width / max(self.face_width, 1e-6), 0.45, 1.1))


def _yaw_pitch(matrix: np.ndarray | None) -> tuple[float, float]:
    if matrix is None:
        return 0.0, 0.0
    r = np.asarray(matrix)[:3, :3]
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return yaw, pitch


def appearance_histogram(frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Hue/saturation histogram of the face plus the region below it (clothing).

    A cheap appearance cue for re-associating tracks after crossings or occlusions. It is
    not face recognition and is never compared against anything outside the session.
    """
    import cv2
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = bbox
    fw, fh = x1 - x0, y1 - y0
    # face box plus a torso band of one face height below the chin
    rx0, rx1 = int(max(0, x0 - 0.15 * fw)), int(min(w, x1 + 0.15 * fw))
    ry0, ry1 = int(max(0, y0)), int(min(h, y1 + 1.0 * fh))
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return np.full(48, 1 / 48, np.float32)
    patch = cv2.cvtColor(frame_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([patch], [0, 1], None, [12, 4], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
    return hist / max(hist.sum(), 1e-6)


class FaceLandmarker:
    """Multi-face landmarker in VIDEO mode (monotonic timestamps required)."""

    def __init__(self, max_faces: int = 3, min_conf: float = 0.4):
        from backend.compat import guard_sounddevice
        guard_sounddevice()
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        if not LANDMARKER_PATH.is_file():
            raise FileNotFoundError(f"Face landmarker model missing: {LANDMARKER_PATH}")
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_conf,
            min_face_presence_confidence=min_conf,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int, keep_points: bool = False) -> list[FaceObservation]:
        import cv2
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, ts)
        h, w = frame_bgr.shape[:2]
        out: list[FaceObservation] = []
        mats = result.facial_transformation_matrixes or []
        for i, lms in enumerate(result.face_landmarks or []):
            pts = np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float32)
            if pts.shape[0] < 468:
                continue
            obs = geometry_from_points(pts, mats[i] if i < len(mats) else None)
            if obs is None:
                continue
            obs.appearance = appearance_histogram(frame_bgr, obs.bbox)
            if keep_points:
                obs.face_points = pts
            out.append(obs)
        return out

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


YUNET_PATH = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"


class TwoStageFaceLandmarker:
    """YuNet full-frame face detection, then MediaPipe landmarks on each face crop.

    MediaPipe's bundled BlazeFace short-range detector sees the whole frame at 128x128, so faces
    narrower than ~15% of a wide frame are missed (measured: 3 visible faces in a 1280x720 frame
    were found together in 0 of 400 frames). YuNet (OpenCV Zoo, MIT, 0.23 MB) detects small faces
    at the analysis resolution; each detection is expanded to a square, resized to 256x256 and
    landmarked in IMAGE mode, and the points are mapped back to frame coordinates.
    """

    def __init__(self, max_faces: int = 4, det_side: int = 960, score: float = 0.6):
        import cv2
        from backend.compat import guard_sounddevice
        guard_sounddevice()
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        if not YUNET_PATH.is_file():
            raise FileNotFoundError(f"YuNet face detector missing: {YUNET_PATH}")
        self._mp = mp
        self.max_faces = max_faces
        self.det_side = det_side
        self._det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score, 0.3, 50)
        self._det_size = None
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self.last_detections: list[tuple[float, float, float, float, float]] = []

    def detect_boxes(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        import cv2
        h, w = frame_bgr.shape[:2]
        s = min(1.0, self.det_side / max(h, w))
        small = cv2.resize(frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr
        size = (small.shape[1], small.shape[0])
        if size != self._det_size:
            self._det.setInputSize(size)
            self._det_size = size
        _, faces = self._det.detect(small)
        boxes = []
        if faces is not None:
            for f in faces:
                x, y, bw, bh, score = f[0] / s, f[1] / s, f[2] / s, f[3] / s, float(f[-1])
                boxes.append((x, y, x + bw, y + bh, score))
        boxes.sort(key=lambda b: -b[4])
        return boxes[: self.max_faces + 2]

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int = 0, keep_points: bool = False) -> list[FaceObservation]:
        import cv2
        boxes = self.detect_boxes(frame_bgr)
        self.last_detections = boxes
        out: list[FaceObservation] = []
        for x0, y0, x1, y1, score in boxes:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = 2.0 * max(x1 - x0, y1 - y0)
            n = 256
            crop = cv2.getRectSubPix(frame_bgr, (int(side), int(side)), (cx, cy))
            crop = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA if side > n else cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not res.face_landmarks:
                continue
            lms = res.face_landmarks[0]
            k = int(side) / n
            ox, oy = cx - int(side) / 2, cy - int(side) / 2
            pts = np.array([(ox + p.x * n * k, oy + p.y * n * k) for p in lms], dtype=np.float32)
            mats = res.facial_transformation_matrixes or []
            obs = geometry_from_points(pts, mats[0] if mats else None)
            if obs is None:
                continue
            # Reject landmark sets that drifted onto a neighbouring face.
            mx, my = obs.mouth_center
            if not (x0 - 0.3 * (x1 - x0) <= mx <= x1 + 0.3 * (x1 - x0) and y0 <= my <= y1 + 0.4 * (y1 - y0)):
                continue
            obs.detector_score = score
            obs.appearance = appearance_histogram(frame_bgr, obs.bbox)
            if keep_points:
                obs.face_points = pts
            out.append(obs)
        # de-duplicate overlapping detections of one face
        keep: list[FaceObservation] = []
        for o in out:
            if all(np.hypot(o.mouth_center[0] - k.mouth_center[0], o.mouth_center[1] - k.mouth_center[1]) > 0.3 * k.face_width for k in keep):
                keep.append(o)
        return keep[: self.max_faces]

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:
            pass


def geometry_from_points(pts: np.ndarray, matrix=None) -> FaceObservation | None:
    fw = float(np.linalg.norm(pts[FACE_LEFT] - pts[FACE_RIGHT]))
    mw = float(np.linalg.norm(pts[MOUTH_L] - pts[MOUTH_R]))
    # Same plausibility limits as Studio's mouthGeometry (pixels in the analysed frame).
    if fw < 24 or mw < 6 or mw > fw * 0.85:
        return None
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    mc = (pts[MOUTH_L] + pts[MOUTH_R]) / 2
    gap = float(np.linalg.norm(pts[INNER_LIP_TOP] - pts[INNER_LIP_BOTTOM]))
    yaw, pitch = _yaw_pitch(matrix)
    return FaceObservation(
        bbox=(float(x0), float(y0), float(x1), float(y1)),
        mouth_center=(float(mc[0]), float(mc[1])),
        face_width=fw, mouth_width=mw, mouth_open=gap / max(mw, 1e-6),
        yaw_deg=yaw, pitch_deg=pitch,
        lips=[(float(pts[i, 0]), float(pts[i, 1])) for i in OUTER_LIP],
    )


def crop_mouth(frame_bgr: np.ndarray, cx: float, cy: float, side: float, size: int = 96) -> np.ndarray:
    """Square crop -> size x size grayscale uint8 (BT.601 luma, as Studio computes it)."""
    import cv2
    h, w = frame_bgr.shape[:2]
    side = float(max(8.0, min(side, min(w, h))))
    half = side / 2
    cx = float(np.clip(cx, half, w - half))
    cy = float(np.clip(cy, half, h - half))
    # Sub-pixel square extraction, then area resampling when shrinking (warpAffine has no INTER_AREA).
    n = max(2, int(round(side)))
    region = cv2.getRectSubPix(frame_bgr, (n, n), (cx, cy))
    interp = cv2.INTER_AREA if n > size else cv2.INTER_LINEAR
    patch = cv2.resize(region, (size, size), interpolation=interp)
    b, g, r = patch[..., 0].astype(np.float32), patch[..., 1].astype(np.float32), patch[..., 2].astype(np.float32)
    gray = np.round(r * 0.299 + g * 0.587 + b * 0.114)
    return np.clip(gray, 0, 255).astype(np.uint8)
