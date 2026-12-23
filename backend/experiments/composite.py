"""Controlled composite generator: several recordings of a static scene → one multi-speaker clip.

Use case: the same room filmed several times from a tripod, one person per take, each in a different
seat. The takes are aligned and layered so all people appear in one frame, and their original audio
tracks are summed. The result is a controlled test input with exact clean references.

Video:
  * The take whose face is smallest (furthest from the camera) is the BACK layer and the canvas. Its frames
    are used untouched, so the whole room comes from one take: no duplicated background, no seams in it.
  * Every other take is registered to the back take (SIFT + RANSAC homography on the static room, refined
    over time), segmented (MediaPipe selfie multiclass, edges refined with a guided filter) and composited
    as a person layer, larger faces in front.
  * Exposure: each layer gets a per-channel gain, measured on room pixels visible in both takes.
  * Layout: if a front person's mask would cover a face behind it, that person layer is moved sideways by
    the smallest step that keeps the faces clear (people are moved, the room is not). Shifts are reported.
  * Faces and mouths are original pixels, only resampled by the registration warp. Nothing is generated.

Audio:
  * Each take's audio is placed at its own container offset, so lips and voice stay in sync.
  * Stems are scaled by the configured gains, summed, and ONE common gain sets the mixture peak. Relative
    levels are never changed by that step and nothing is compressed or limited.
  * The stems written to references/ are exactly the signals that were summed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from backend import config
from backend.media import io as mio

SEGMENTER_PATH = config.MODELS_DIR / "mediapipe" / "selfie_multiclass_256x256.tflite"
SEGMENTER_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
EXPERIMENTS_DIR = config.DATA_DIR / "experiments"
AUDIO_RATE = 48_000


@dataclass
class CompositeConfig:
    fps: int = 30
    analysis_fps: float = 5.0
    levels: str = "natural"  # natural: original recorded levels · equal: same active-speech RMS
    gains_db: list[float] = field(default_factory=list)  # extra per-source gain, applied after `levels`
    peak_dbfs: float = -3.0  # one common gain brings the mixture peak here (never above +24 dB)
    noise: str | None = None  # None · "pink" · path to a noise recording
    noise_snr_db: float = 10.0  # mixture-of-speech power vs noise power
    shifts: list[float] | None = None  # override the layout solver (pixels, per source; back layer must be 0)
    max_shift_frac: float = 0.15
    face_cover_p99: float = 0.03  # solver target: 99th-percentile share of a padded face box covered
    crf: int = 14
    max_seconds: float | None = None


# ----------------------------------------------------------------------------------------- helpers
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class FrameReader:
    """Constant-rate RGB frames from a video via ffmpeg (bt709 → full-range RGB, same matrix as the writer)."""

    def __init__(self, path: Path, w: int, h: int, fps: float, start: float = 0.0):
        self.w, self.h = w, h
        vf = f"fps={fps},scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24"
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(path), "-map", "0:v:0", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self) -> np.ndarray | None:
        n = self.w * self.h * 3
        buf = self.p.stdout.read(n)
        if len(buf) < n:
            return None
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)

    def close(self):
        try:
            self.p.stdout.close()
            self.p.kill()
        except Exception:
            pass


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al. guided filter (grey guide), box filters only: snaps a coarse matte to real image edges."""
    import cv2
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)
    mi, mp_ = box(guide), box(src)
    cov = box(guide * src) - mi * mp_
    var = box(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp_ - a * mi
    return box(a) * guide + box(b)


class Segmenter:
    """Person probability in [0, 1] at full resolution (MediaPipe selfie multiclass, 1 - background)."""

    def __init__(self):
        from backend.compat import guard_sounddevice
        guard_sounddevice()
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not SEGMENTER_PATH.is_file():
            raise FileNotFoundError(f"Person segmenter missing: {SEGMENTER_PATH} (python scripts/fetch_models.py --experiments)")
        self._mp = mp
        self._s = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(SEGMENTER_PATH)), output_confidence_masks=True))

    def __call__(self, rgb: np.ndarray, refine: bool = True) -> np.ndarray:
        import cv2
        r = self._s.segment(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        p = 1.0 - r.confidence_masks[0].numpy_view().astype(np.float32)
        if p.ndim == 3:
            p = p[..., 0]
        if refine:
            guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            p = guided_filter(guide, p, 6, 1e-3)
        return np.clip(p, 0.0, 1.0)


def _registration(gray_src: np.ndarray, ref_kp, ref_des, sift, matcher) -> tuple[np.ndarray, int, float]:
    import cv2
    kp, des = sift.detectAndCompute(gray_src, None)
    if des is None or len(kp) < 20:
        raise ValueError("too few features to register this take to the background")
    good = [a for a, b in matcher.knnMatch(des, ref_des, k=2) if a.distance < 0.7 * b.distance]
    if len(good) < 12:
        raise ValueError(f"only {len(good)} background matches: the takes do not seem to share a static camera view")
    p1 = np.float32([kp[g.queryIdx].pt for g in good])
    p2 = np.float32([ref_kp[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
    if H is None:
        raise ValueError("registration failed")
    inl = inl.ravel().astype(bool)
    res = np.linalg.norm(cv2.perspectiveTransform(p1[inl][None], H)[0] - p2[inl], axis=1)
    return H, int(inl.sum()), float(np.median(res))


def _smooth_series(a: np.ndarray, k: int = 5) -> np.ndarray:
    """Running median along axis 0 (robust to a bad registration or exposure sample)."""
    if len(a) < 3:
        return a
    r = k // 2
    return np.stack([np.median(a[max(0, i - r): i + r + 1], axis=0) for i in range(len(a))])


def _interp(series: np.ndarray, t_series: np.ndarray, t: float) -> np.ndarray:
    if t <= t_series[0]:
        return series[0]
    if t >= t_series[-1]:
        return series[-1]
    j = int(np.searchsorted(t_series, t))
    w = (t - t_series[j - 1]) / (t_series[j] - t_series[j - 1])
    return series[j - 1] * (1 - w) + series[j] * w


def video_seconds(info) -> float:
    if info.video_frames and info.fps_average:
        return info.video_frames / info.fps_average
    return info.duration


def _lin(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0, 1), 2.2)


def _shift_h(dx: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]], np.float64)


# ----------------------------------------------------------------------------------------- analysis
def analyse(sources: list[Path], cfg: CompositeConfig, log=print) -> dict:
    """Pick the back layer, register every take, measure exposure, masks and faces at analysis_fps."""
    import cv2
    from backend.vision.landmarks import TwoStageFaceLandmarker
    infos = [mio.probe(p) for p in sources]
    for p, i in zip(sources, infos):
        if not i.has_video or not i.has_audio:
            raise ValueError(f"{p.name}: needs both video and audio")
    w, h = infos[0].width, infos[0].height
    if any((i.width, i.height) != (w, h) for i in infos):
        raise ValueError("all takes must have the same resolution (same camera)")
    dur = min(video_seconds(i) for i in infos)
    if cfg.max_seconds:
        dur = min(dur, cfg.max_seconds)
    n_an = int(dur * cfg.analysis_fps)
    seg = Segmenter()
    det = TwoStageFaceLandmarker()
    sift = cv2.SIFT_create(6000)
    matcher = cv2.BFMatcher()

    # 1. per-take frames at the analysis rate, median plate, face size
    frames, medians, face_w = [], [], []
    for p in sources:
        rd = FrameReader(p, w, h, cfg.analysis_fps)
        fs = []
        while len(fs) < n_an:
            f = rd.read()
            if f is None:
                break
            fs.append(f)
        rd.close()
        frames.append(fs)
        medians.append(np.median(np.stack(fs[:: max(1, len(fs) // 15)]), axis=0).astype(np.uint8))
        ws = []
        for f in fs[:: max(1, len(fs) // 15)]:
            b = det.detect_boxes(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            if b:
                ws.append(b[0][2] - b[0][0])
        if not ws:
            raise ValueError(f"{p.name}: no face found")
        face_w.append(float(np.median(ws)))
    n_an = min(len(f) for f in frames)
    back = int(np.argmin(face_w))
    order = sorted(range(len(sources)), key=lambda i: face_w[i])  # back → front
    log(f"face widths {[round(x) for x in face_w]} → back layer = source {back + 1}, order back→front {[i + 1 for i in order]}")

    ref_gray = cv2.cvtColor(medians[back], cv2.COLOR_RGB2GRAY)
    ref_kp, ref_des = sift.detectAndCompute(ref_gray, None)
    t_an = np.arange(n_an) / cfg.analysis_fps
    reg, masks, faces, gains = {}, {}, {}, {}
    ref_masks = [seg(f, refine=False) for f in frames[back][:n_an]]
    for i, p in enumerate(sources):
        Hs, inliers, resid, ms, fb, gs = [], [], [], [], [], []
        for k in range(n_an):
            f = frames[i][k]
            if i == back:
                H, nin, rr = np.eye(3), 0, 0.0
            else:
                H, nin, rr = _registration(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), ref_kp, ref_des, sift, matcher)
            Hs.append(H / H[2, 2]); inliers.append(nin); resid.append(rr)
            pm = ref_masks[k] if i == back else seg(f, refine=False)
            pw = cv2.warpPerspective(pm, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
            ms.append(cv2.resize(pw, (w // 4, h // 4), interpolation=cv2.INTER_AREA) > 0.5)
            b = det.detect_boxes(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            if b:
                pts = cv2.perspectiveTransform(np.float32([[[b[0][0], b[0][1]], [b[0][2], b[0][3]]]]), H)[0]
                fb.append([float(pts[0, 0]), float(pts[0, 1]), float(pts[1, 0]), float(pts[1, 1])])
            else:
                fb.append(None)
            if i != back:  # exposure: room pixels visible in both takes
                warped = cv2.warpPerspective(f, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255
                valid = cv2.warpPerspective(np.ones((h, w), np.uint8), H, (w, h), borderValue=0) > 0
                bg = valid & (pw < 0.3) & (ref_masks[k] < 0.3)  # background ≈ 0.08, person ≈ 0.98
                bg = cv2.erode(bg.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                a = _lin(warped[bg]); r = _lin(frames[back][k].astype(np.float32)[bg] / 255)
                sel = (a.mean(1) > 0.02) & (a.mean(1) < 0.9) & (r.mean(1) > 0.02) & (r.mean(1) < 0.9)
                gs.append(np.clip(r[sel].sum(0) / (a[sel].sum(0) + 1e-6), 0.5, 2.0) if sel.sum() > 500 else np.ones(3))
            else:
                gs.append(np.ones(3))
        reg[i] = {"H": _smooth_series(np.stack(Hs)), "inliers": inliers, "residual_px": resid}
        masks[i] = np.stack(ms)
        faces[i] = fb
        gains[i] = _smooth_series(np.stack(gs), 7)
        log(f"source {i + 1}: registered (median inliers {int(np.median(inliers))}, residual {np.median(resid):.2f} px), "
            f"exposure gain RGB {np.round(np.median(gains[i], 0), 3).tolist()}, faces {sum(x is not None for x in fb)}/{n_an}")
    seg = None
    det.close()

    shifts = solve_layout(order, masks, faces, w, h, cfg) if cfg.shifts is None else [float(s) for s in cfg.shifts]
    if shifts[back] != 0:
        raise ValueError("the back layer cannot be shifted: it is the room")
    cover = coverage_report(order, masks, faces, shifts)
    log(f"layout shifts px {shifts}; face cover p99 {json.dumps({k: v['p99'] for k, v in cover.items()})}")
    return {"sources": sources, "infos": infos, "w": w, "h": h, "duration": dur, "face_w": face_w, "back": back,
            "order": order, "t_an": t_an, "reg": reg, "faces": faces, "gains": gains, "shifts": shifts, "cover": cover}


def _cover(face, mask, dx: float) -> float:
    if face is None:
        return 0.0
    x0, y0, x1, y1 = np.array(face) / 4.0
    pad = 0.1 * (x1 - x0)
    x0, x1, y0, y1 = int(x0 - pad), int(x1 + pad), int(y0 - pad), int(y1 + pad)
    s = int(round(dx / 4))
    m = np.roll(mask, s, axis=1)
    if s > 0:
        m[:, :s] = False
    elif s < 0:
        m[:, s:] = False
    reg = m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return float(reg.mean()) if reg.size else 0.0


def coverage_report(order, masks, faces, shifts) -> dict:
    """For each face: share of its padded box covered by any layer in front of it (after shifts)."""
    out = {}
    n = min(len(m) for m in masks.values())
    for bi, b in enumerate(order):
        vals = []
        for k in range(n):
            f = faces[b][k]
            if f is None:
                continue
            f = [f[0] + shifts[b], f[1], f[2] + shifts[b], f[3]]
            front = np.zeros_like(masks[b][k])
            for fi in order[bi + 1:]:
                s = int(round(shifts[fi] / 4))
                m = np.roll(masks[fi][k], s, axis=1)
                if s > 0:
                    m[:, :s] = False
                elif s < 0:
                    m[:, s:] = False
                front |= m
            vals.append(_cover(f, front, 0))
        v = np.array(vals) if vals else np.zeros(1)
        out[f"source_{b + 1}"] = {"mean": round(float(v.mean()), 4), "p99": round(float(np.percentile(v, 99)), 4),
                                  "max": round(float(v.max()), 4), "frames_over_5pct": round(float((v > 0.05).mean()), 4)}
    return out


def solve_layout(order, masks, faces, w, h, cfg: CompositeConfig) -> list[float]:
    """Smallest sideways shift per front layer that keeps every face behind it clear."""
    shifts = [0.0] * len(order)
    step, limit = 20.0, cfg.max_shift_frac * w
    n = min(len(m) for m in masks.values())
    for fi_pos in range(1, len(order)):
        f = order[fi_pos]
        fx = np.nanmedian([(b[0] + b[2]) / 2 if b else np.nan for b in faces[f]])
        f_min = np.nanmin([b[0] if b else np.nan for b in faces[f]])
        f_max = np.nanmax([b[2] if b else np.nan for b in faces[f]])
        for b in order[:fi_pos]:
            bx = np.nanmedian([(x[0] + x[2]) / 2 if x else np.nan for x in faces[b]])
            direction = 1.0 if fx >= bx else -1.0

            def p99(dx):
                vals = []
                for k in range(n):
                    face = faces[b][k]
                    if face is not None:
                        vals.append(_cover([face[0] + shifts[b], face[1], face[2] + shifts[b], face[3]], masks[f][k], dx))
                return float(np.percentile(vals, 99)) if vals else 0.0
            dx = shifts[f]
            while p99(dx) > cfg.face_cover_p99 and abs(dx) + step <= limit:
                nxt = dx + direction * step
                if f_max + nxt > w - 8 or f_min + nxt < 8:  # keep the moved face inside the frame
                    break
                dx = nxt
            shifts[f] = dx
    return shifts


# ----------------------------------------------------------------------------------------- audio
def build_audio(an: dict, cfg: CompositeConfig, n_samples: int) -> dict:
    stems = []
    for i, (p, info) in enumerate(zip(an["sources"], an["infos"])):
        x = mio.decode_audio(p, rate=AUDIO_RATE)
        off = int(round((info.audio_start - info.video_start) * AUDIO_RATE))
        y = np.zeros(n_samples, np.float32)
        if off >= 0:
            seg = x[: max(0, n_samples - off)]
            y[off: off + len(seg)] = seg
        else:
            seg = x[-off: -off + n_samples]
            y[: len(seg)] = seg
        stems.append({"audio": y, "offset_samples": off})
    act_rms = []
    for s in stems:
        fr = s["audio"][: n_samples // 960 * 960].reshape(-1, 960).astype(np.float64)
        e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
        act = e > e.max() - 35
        act_rms.append(float(10 * np.log10((fr[act] ** 2).mean() + 1e-12)))
    g = np.zeros(len(stems))
    if cfg.levels == "equal":
        g = np.mean(act_rms) - np.array(act_rms)
    elif cfg.levels != "natural":
        raise ValueError("levels must be natural or equal")
    if cfg.gains_db:
        g = g + np.array(cfg.gains_db[: len(stems)] + [0.0] * (len(stems) - len(cfg.gains_db)))
    fade = int(0.01 * AUDIO_RATE)
    ramp = np.ones(n_samples, np.float32)
    ramp[:fade] = np.linspace(0, 1, fade)
    ramp[-fade:] = np.linspace(1, 0, fade)
    for s, gi in zip(stems, g):
        s["audio"] = s["audio"] * np.float32(10 ** (gi / 20)) * ramp
        s["gain_db"] = float(gi)
    speech = np.sum([s["audio"] for s in stems], axis=0)
    noise = None
    if cfg.noise:
        if cfg.noise == "pink":
            rng = np.random.default_rng(5)
            spec = np.fft.rfft(rng.standard_normal(n_samples))
            f = np.fft.rfftfreq(n_samples, 1 / AUDIO_RATE)
            spec[1:] /= np.sqrt(f[1:])
            spec[0] = 0
            noise = np.fft.irfft(spec, n_samples).astype(np.float32)
        else:
            nz = mio.decode_audio(Path(cfg.noise), rate=AUDIO_RATE)
            noise = np.resize(nz, n_samples).astype(np.float32)
        p_s = float(np.mean(speech.astype(np.float64) ** 2))
        p_n = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
        noise *= np.float32(np.sqrt(p_s / p_n / 10 ** (cfg.noise_snr_db / 10))) * ramp
    mix = speech + (noise if noise is not None else 0)
    pk = float(np.max(np.abs(mix)))
    common_db = float(np.clip(cfg.peak_dbfs - 20 * np.log10(pk + 1e-12), -60, 24))
    c = np.float32(10 ** (common_db / 20))
    for s in stems:
        s["audio"] = s["audio"] * c
    if noise is not None:
        noise = noise * c
    mix = np.sum([s["audio"] for s in stems], axis=0) + (noise if noise is not None else 0)
    return {"stems": stems, "noise": noise, "mixture": mix.astype(np.float32), "common_gain_db": common_db,
            "active_speech_rms_dbfs_before": act_rms, "mixture_peak_dbfs": float(20 * np.log10(np.max(np.abs(mix)) + 1e-12)),
            "clipped_samples": int(np.sum(np.abs(mix) >= 1.0))}


# ----------------------------------------------------------------------------------------- render
def render(an: dict, cfg: CompositeConfig, out_video: Path, log=print) -> dict:
    import cv2
    w, h, fps = an["w"], an["h"], cfg.fps
    n = int(an["duration"] * fps)
    seg = Segmenter()
    readers = [FrameReader(p, w, h, fps) for p in an["sources"]]
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
         "-i", "-", "-vf", "scale=in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(cfg.crf), "-profile:v", "high",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-movflags", "+faststart", "-an", str(out_video)], stdin=subprocess.PIPE)
    back, order = an["back"], an["order"]
    prev = {}
    t0 = time.perf_counter()
    k = 0
    for k in range(n):
        fr = [r.read() for r in readers]
        if any(f is None for f in fr):
            break
        t = k / fps
        out = fr[back].astype(np.float32)
        for i in order:
            if i == back:
                continue
            H = _interp(an["reg"][i]["H"], an["t_an"], t)
            Ht = _shift_h(an["shifts"][i]) @ H
            p = seg(fr[i])
            if i in prev:  # light temporal smoothing against flicker; fast motion keeps 70 % of the new mask
                p = 0.7 * p + 0.3 * prev[i]
            prev[i] = p
            layer = cv2.warpPerspective(fr[i], Ht, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            a = cv2.warpPerspective(p, Ht, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
            a = cv2.GaussianBlur(np.clip((a - 0.15) / 0.7, 0, 1), (0, 0), 1.2)[..., None]
            gain = _interp(an["gains"][i], an["t_an"], t)
            layer = np.power(np.clip(_lin(layer / 255) * gain, 0, 1), 1 / 2.2) * 255
            out = out * (1 - a) + layer * a
        enc.stdin.write(np.clip(out + 0.5, 0, 255).astype(np.uint8).tobytes())
        if k % 90 == 0:
            log(f"  frame {k}/{n}  {(time.perf_counter() - t0) / max(1, k):.3f} s/frame")
    for r in readers:
        r.close()
    enc.stdin.close()
    enc.wait()
    return {"frames": k + 1, "fps": fps, "render_seconds": round(time.perf_counter() - t0, 1)}


# ----------------------------------------------------------------------------------------- driver
def make_experiment(sources: list[Path], name: str, cfg: CompositeConfig | None = None, log=print) -> Path:
    """Build data/experiments/<id>/ with input/ (what PHANTOM may see) and references/ (answers)."""
    cfg = cfg or CompositeConfig()
    if not 2 <= len(sources) <= 6:
        raise ValueError("use 2 to 6 recordings")
    if _sha256(SEGMENTER_PATH) != SEGMENTER_SHA256:
        raise ValueError("segmenter checksum mismatch")
    exp_id = time.strftime("%Y%m%d-%H%M%S") + "-" + hashlib.sha1(name.encode()).hexdigest()[:6]
    d = EXPERIMENTS_DIR / exp_id
    (d / "input").mkdir(parents=True)
    (d / "references" / "stems_48k").mkdir(parents=True)
    (d / "references" / "stems_16k").mkdir(parents=True)
    t0 = time.perf_counter()
    an = analyse(sources, cfg, log)
    video_only = d / "references" / "_video_only.mp4"
    rr = render(an, cfg, video_only, log)
    n_samples = int(round(rr["frames"] / cfg.fps * AUDIO_RATE))
    au = build_audio(an, cfg, n_samples)
    mix_wav = d / "references" / "mixture_48k.wav"
    mio.write_wav(mix_wav, au["mixture"], AUDIO_RATE)
    # input/composite.mov: H.264 video + 24-bit PCM audio, both starting at 0 (lossless audio for evaluation)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-i", str(video_only), "-i", str(mix_wav), "-map", "0:v:0",
                    "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s24le", "-shortest", str(d / "input" / "composite.mov")], check=True)
    # sharing copy (AAC)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-i", str(video_only), "-i", str(mix_wav), "-map", "0:v:0",
                    "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest",
                    str(d / "references" / "composite_share.mp4")], check=True)
    video_only.unlink()
    stems_meta = []
    for i, s in enumerate(au["stems"]):
        p48 = d / "references" / "stems_48k" / f"source_{i + 1:02d}.wav"
        mio.write_wav(p48, s["audio"], AUDIO_RATE)
        # 16 kHz references through the SAME ffmpeg decode PHANTOM applies to the composite → sample-aligned
        mio.write_wav(d / "references" / "stems_16k" / f"source_{i + 1:02d}.wav", mio.decode_audio(p48))
        stems_meta.append({"source": i + 1, "file": Path(an["sources"][i]).name, "gain_db": round(s["gain_db"], 2),
                           "audio_offset_samples_48k": s["offset_samples"],
                           "active_speech_rms_dbfs_original": round(au["active_speech_rms_dbfs_before"][i], 2)})
    if au["noise"] is not None:
        mio.write_wav(d / "references" / "noise_48k.wav", au["noise"], AUDIO_RATE)
        mio.write_wav(d / "references" / "noise_16k.wav", mio.decode_audio(d / "references" / "noise_48k.wav"))
    mio.write_wav(d / "references" / "mixture_16k.wav", mio.decode_audio(d / "input" / "composite.mov"))
    layout = {"canvas": [an["w"], an["h"]], "fps": cfg.fps, "analysis_fps": cfg.analysis_fps,
              "back_layer_source": an["back"] + 1, "order_back_to_front": [i + 1 for i in an["order"]],
              "face_width_px": [round(x, 1) for x in an["face_w"]], "shifts_px": an["shifts"], "face_cover": an["cover"],
              "registration": {f"source_{i + 1}": {"median_inliers": int(np.median(an["reg"][i]["inliers"])),
                                                   "median_residual_px": round(float(np.median(an["reg"][i]["residual_px"])), 3),
                                                   "H_median": np.median(an["reg"][i]["H"], 0).round(6).tolist()} for i in an["reg"]},
              "exposure_gain_rgb_median": {f"source_{i + 1}": np.median(an["gains"][i], 0).round(4).tolist() for i in an["gains"]},
              # face trajectory per source in canvas coordinates (incl. shift) — used ONLY by evaluation to map tracks
              "faces": {f"source_{i + 1}": [[round(t, 3)] + ([b[0] + an["shifts"][i], b[1], b[2] + an["shifts"][i], b[3]] if b else [])
                                            for t, b in zip(an["t_an"].tolist(), an["faces"][i])] for i in an["faces"]}}
    (d / "references" / "layout.json").write_text(json.dumps(layout, indent=1))
    # local absolute paths (references/ only, never exported): lets evaluation re-measure the original takes
    (d / "references" / "sources_local.json").write_text(json.dumps([str(Path(p).resolve()) for p in an["sources"]], indent=1))
    meta = {"id": exp_id, "name": name, "kind": "controlled_composite",
            "classification": "CONTROLLED COMPOSITE · separately recorded takes, digitally layered and summed · NOT a live multi-person recording",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": asdict(cfg),
            "sources": [{"source": i + 1, "file": Path(p).name, "sha256": _sha256(Path(p)),
                         "duration_s": round(video_seconds(an["infos"][i]), 3)} for i, p in enumerate(an["sources"])],
            "output": {"frames": rr["frames"], "fps": cfg.fps, "seconds": round(rr["frames"] / cfg.fps, 3),
                       "resolution": [an["w"], an["h"]], "input_file": "input/composite.mov",
                       "input_sha256": _sha256(d / "input" / "composite.mov")},
            "audio": {"rate": AUDIO_RATE, "levels": cfg.levels, "common_gain_db": round(au["common_gain_db"], 2),
                      "mixture_peak_dbfs": round(au["mixture_peak_dbfs"], 2), "clipped_samples": au["clipped_samples"],
                      "noise": cfg.noise, "noise_snr_db": cfg.noise_snr_db if cfg.noise else None, "stems": stems_meta},
            "segmenter": {"file": SEGMENTER_PATH.name, "sha256": SEGMENTER_SHA256, "licence": "Apache-2.0"},
            "generation_seconds": round(time.perf_counter() - t0, 1), "session": None, "status": "generated"}
    (d / "experiment.json").write_text(json.dumps(meta, indent=1))
    log(f"experiment {exp_id} written in {meta['generation_seconds']} s")
    return d
