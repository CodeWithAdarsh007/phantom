"""Offline session pipeline: probe -> decode -> track faces -> Falcon per speaker -> derived data.

Every stage reports progress and checks for cancellation. Outputs are time-aligned with the
original audio (same length, sample 0 = first audio sample of the input).
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

from backend import config
from backend.config import SAMPLE_RATE, SAMPLES_PER_FRAME, ProcessingSettings
from backend.media import io as mio
from backend.separation.base import Cancelled
from backend.storage import sessions as store
from backend.storage.sessions import SPEAKER_COLORS

MODEL_REVISIONS = {"falcon": "e50af93425c65dfabf15a7f6ea62991c5b632838",
                   "falcon_code": "398f92215b13476e5a11c9dd583dd6f8b32483b5",
                   "face_landmarker": "float16/1"}


class Progress:
    """Maps stage-local progress into one 0..1 value and keeps a human-readable stage text."""
    STAGES = [("probe", 0.02), ("decode", 0.03), ("preview", 0.08), ("tracking", 0.32), ("extract", 0.45),
              ("derive", 0.10)]

    def __init__(self, sink: Callable[[dict], None] | None):
        self.sink = sink
        self.offsets = {}
        acc = 0.0
        for name, w in self.STAGES:
            self.offsets[name] = (acc, w)
            acc += w
        self.stage = "probe"
        self.started = time.perf_counter()
        self.timings: dict[str, float] = {}
        self._stage_t0 = time.perf_counter()

    def begin(self, stage: str):
        now = time.perf_counter()
        self.timings[self.stage] = round(now - self._stage_t0, 3)
        self.stage, self._stage_t0 = stage, now
        self.update(0.0, stage)

    def update(self, frac: float, text: str):
        o, w = self.offsets[self.stage]
        if self.sink:
            self.sink({"stage": self.stage, "progress": round(o + w * max(0.0, min(1.0, frac)), 4), "text": text,
                       "elapsed": round(time.perf_counter() - self.started, 1)})

    def finish(self):
        self.timings[self.stage] = round(time.perf_counter() - self._stage_t0, 3)


def cache_key(input_sha: str, settings: ProcessingSettings, channel) -> str:
    import hashlib
    payload = json.dumps({"input": input_sha, "settings": settings.cache_dict(), "channel": channel,
                          "models": MODEL_REVISIONS, "pipeline": 3}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def aligned_preview(info: mio.MediaInfo, src: Path, out: Path, user_offset_ms: float) -> float:
    """Video-only H.264 preview whose t=0 is the first audio sample. Returns applied shift (s)."""
    import subprocess
    d = info.video_start - info.audio_start - user_offset_ms / 1000.0  # >0: video starts after audio
    vf = ["scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))'"]
    if d > 0.0005:
        vf.append(f"tpad=start_duration={d:.4f}:start_mode=clone")
    elif d < -0.0005:
        vf.append(f"trim=start={-d:.4f},setpts=PTS-STARTPTS")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0", "-an", "-vf", ",".join(vf),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-g", "25",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.run(cmd, capture_output=True, timeout=3600)
    if proc.returncode != 0:
        raise mio.MediaError("Preview transcoding failed: " + proc.stderr.decode(errors="replace")[:300])
    return d


def waveform_peaks(x: np.ndarray, points: int = 2000) -> list[float]:
    n = len(x)
    if n == 0:
        return []
    step = max(1, n // points)
    m = (n // step) * step
    blocks = np.abs(x[:m]).reshape(-1, step).max(axis=1)
    return [round(float(v), 4) for v in blocks]


def activity_track(x: np.ndarray, hop: int = 1600) -> list[float]:
    """RMS level per 100 ms in dBFS (display + activity indicator)."""
    n = len(x) // hop
    if n == 0:
        return []
    r = np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    return [round(float(v), 1) for v in 20 * np.log10(r + 1e-6)]


def cross_track_similarity(tracks: list[np.ndarray]) -> list[list[float]]:
    """|normalised correlation| between extracted tracks. High values mean the tracks share content
    (leakage or duplicated speech). Without clean references this is an indicator, not a leakage metric."""
    k = len(tracks)
    m = [[1.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            a, b = tracks[i], tracks[j]
            c = float(abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            m[i][j] = m[j][i] = round(c, 4)
    return m


def process_session(sid: str, progress_sink: Callable[[dict], None] | None = None,
                    cancel: Callable[[], bool] | None = None) -> dict:
    meta = store.load(sid)
    d = store.session_dir(sid)
    settings = ProcessingSettings(**meta["settings"])
    prog = Progress(progress_sink)
    meta["status"] = "processing"
    meta["error"] = None
    store.save(meta)
    try:
        src = d / meta["input_file"]
        info = mio.probe(src)
        meta["media"] = info.to_dict()
        meta["media"]["path"] = meta["input_file"]
        prog.begin("decode")
        channel = meta.get("audio_channel", "mix")
        audio = mio.decode_audio(src, SAMPLE_RATE, channel)
        n = audio.shape[0]
        n_slots = int(np.ceil(n / SAMPLES_PER_FRAME))
        (d / "audio").mkdir(exist_ok=True)
        mio.write_wav(d / "audio" / "original_mix.wav", audio)
        meta["duration"] = round(n / SAMPLE_RATE, 3)
        meta["samples"] = n
        if cancel and cancel():
            raise Cancelled()
        if not info.has_video:
            raise mio.MediaError("Audio-only input: audiovisual extraction needs a video of the speakers' faces. "
                                 "Use the Benchmark Arena's audio-only baseline for audio files.")
        prog.begin("preview")
        meta["preview_shift_s"] = aligned_preview(info, src, d / "preview.mp4", settings.av_offset_ms)
        prog.update(1.0, "preview ready")
        prog.begin("tracking")
        from backend.vision.analyze import analyse_video, Cancelled as VCancelled
        try:
            res = analyse_video(info, n_slots, settings.max_speakers, settings.analysis_max_side,
                                settings.av_offset_ms, settings.min_track_seconds,
                                progress=prog.update, cancel=cancel)
        except VCancelled:
            raise Cancelled()
        if not res.speakers:
            raise mio.MediaError("No stable face was found. PHANTOM needs each speaker's mouth visible to the camera.")
        an = d / "analysis"
        (an / "crops").mkdir(parents=True, exist_ok=True)
        (an / "thumbs").mkdir(parents=True, exist_ok=True)
        import cv2
        speakers_meta, crops_all, vis_all = [], [], []
        track_json = {"frame_size": res.frame_size, "fps": config.VIDEO_FPS, "speakers": {}}
        for sp in res.speakers:
            crops, vis, boxes, mouths, yaw, mopen, lips = sp.assemble(n_slots)
            np.save(an / "crops" / f"speaker_{sp.index:02d}.npy", crops)
            crops_all.append(crops)
            vis_all.append(vis)
            best = max(sp.tracklets, key=lambda tr: len(tr.slots))
            thumb = res.thumbnails.get(best.tid)
            if thumb is not None:
                cv2.imwrite(str(an / "thumbs" / f"speaker_{sp.index:02d}.jpg"), thumb)
            track_json["speakers"][str(sp.index)] = {
                "visible": vis.astype(np.uint8).tolist(),
                "boxes": [[None if np.isnan(v) else round(float(v), 1) for v in b] for b in boxes],
                "mouth": [[None if np.isnan(v) else round(float(v), 1) for v in m] for m in mouths],
                "yaw": [None if np.isnan(v) else round(float(v), 1) for v in yaw],
                "mouth_open": [None if np.isnan(v) else round(float(v), 3) for v in mopen],
                "lips": {str(k): [[round(x, 1), round(y, 1)] for x, y in v] for k, v in lips.items() if k % 1 == 0},
                "tracklets": sp.track_ids,
            }
            speakers_meta.append({
                "index": sp.index, "name": f"Speaker {sp.index:02d}", "color": SPEAKER_COLORS[(sp.index - 1) % 6],
                "tracklets": sp.track_ids, "visible_fraction": round(float(vis.mean()), 4),
                "first_seen_s": round(float(np.flatnonzero(vis)[0] / config.VIDEO_FPS), 2) if vis.any() else None,
                "reacquisitions": int(sum(tr.reacquired for tr in sp.tracklets)),
            })
        (an / "tracks.json").write_text(json.dumps(track_json))
        sync = res.sync
        (an / "sync.json").write_text(json.dumps({"summary": sync.summary(), "slot_frame": sync.slot_frame,
                                                  "slot_error_ms": sync.slot_error_ms,
                                                  "frame_times_ms": sync.frame_times_ms}))
        (an / "events.json").write_text(json.dumps({"events": res.events, "merges": res.merge_log,
                                                    "faces_per_frame": res.faces_per_frame}))
        meta["sync"] = sync.summary()
        meta["tracking"] = {"seconds": round(res.seconds, 2), "landmarks_ms_mean": round(res.landmarks_ms_mean, 2),
                            "events": len(res.events), "merges": res.merge_log,
                            "faces_detected_hist": np.bincount(res.faces_per_frame).tolist() if res.faces_per_frame else []}
        if cancel and cancel():
            raise Cancelled()
        # ---------------------------------------------------------------- extraction
        prog.begin("extract")
        from backend.separation.falcon import FalconExtractor
        fx = FalconExtractor.shared(settings.device)
        outputs, windows, infer_ms = [], [], []
        k = len(res.speakers)
        for i, (sp, crops) in enumerate(zip(res.speakers, crops_all)):
            def sub(frac, text, i=i):
                prog.update((i + frac) / k, f"Falcon · Speaker {sp.index:02d} · {text}")
            r = fx.extract(audio, crops, settings.chunk_seconds, settings.context_seconds, progress=sub, cancel=cancel,
                           label=f"Speaker {sp.index:02d}")
            outputs.append(r.audio)
            windows = r.windows
            infer_ms.append(round(r.inference_ms, 1))
            mio.write_wav(d / "audio" / f"speaker_{sp.index:02d}.wav", r.audio)
        meta["extraction"] = {"backend": "falcon", "device": fx.device, "inference_ms_per_speaker": infer_ms,
                              "rtf_per_speaker": [round(ms / 1000 / (n / SAMPLE_RATE), 4) for ms in infer_ms],
                              "windows": windows, "chunk_seconds": settings.chunk_seconds,
                              "context_seconds": settings.context_seconds, "model_load_s": round(fx.load_seconds, 3)}
        # ---------------------------------------------------------------- derived
        prog.begin("derive")
        meta["cross_track_similarity"] = cross_track_similarity(outputs)
        residual = audio - np.sum(outputs, axis=0)
        mio.write_wav(d / "audio" / "residual.wav", residual)
        level = {"original": activity_track(audio), "residual": activity_track(residual)}
        peaks = {"original": waveform_peaks(audio), "residual": waveform_peaks(residual)}
        for sp, o, vis in zip(speakers_meta, outputs, vis_all):
            peaks[str(sp["index"])] = waveform_peaks(o)
            level[str(sp["index"])] = activity_track(o)
            sp["rms_db"] = round(float(20 * np.log10(np.sqrt(np.mean(o ** 2)) + 1e-9)), 2)
            sp["peak"] = round(float(np.max(np.abs(o))), 4)
        (d / "waveforms.json").write_text(json.dumps({"peaks": peaks, "level_db_100ms": level}))
        meta["residual"] = {
            "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(residual ** 2)) + 1e-9)), 2),
            "note": "original minus the sum of extracted speakers; contains noise AND extraction errors/leakage",
        }
        prog.update(0.3, "identity embeddings")
        try:
            from backend.identity.embedder import session_identity
            meta["identity"] = session_identity(d, outputs, vis_all)
        except Exception as exc:  # optional model; never blocks the core result
            meta["identity"] = {"available": False, "error": str(exc)[:300]}
        if settings.enhancement:
            prog.update(0.6, "speech enhancement")
            try:
                from backend.enhancement.service import enhance_session
                meta["enhancement"] = enhance_session(d, [s["index"] for s in speakers_meta])
            except Exception as exc:
                meta["enhancement"] = {"available": False, "error": str(exc)[:300]}
        meta["speakers"] = speakers_meta
        meta["n_speakers"] = len(speakers_meta)
        prog.finish()
        meta["timings_s"] = prog.timings
        meta["status"] = "ready"
        meta["completed"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        store.save(meta)
        if progress_sink:
            progress_sink({"stage": "done", "progress": 1.0, "text": "ready", "elapsed": round(time.perf_counter() - prog.started, 1)})
        return meta
    except Cancelled:
        meta["status"] = "cancelled"
        meta["error"] = "Cancelled by user; partial outputs were discarded."
        for sub in ("audio", "analysis"):
            shutil.rmtree(d / sub, ignore_errors=True)
        store.save(meta)
        raise
    except mio.MediaError as exc:
        meta["status"] = "failed"
        meta["error"] = str(exc)
        store.save(meta)
        raise
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()[-2000:]
        store.save(meta)
        raise


def create_session(src_path: Path, name: str, settings: ProcessingSettings, move: bool = False,
                   classification: str = "USER RECORDING", audio_channel="mix") -> dict:
    """Create a session directory holding a copy (or move) of the input. Checks the cache first."""
    config.ensure_dirs()
    info = mio.probe(src_path)  # validates before copying anything
    sha = store.file_sha256(src_path)
    key = cache_key(sha, settings, audio_channel)
    cached = store.find_by_cache_key(key)
    if cached:
        if move:
            src_path.unlink(missing_ok=True)
        cached["cache_hit"] = True
        return cached
    sid = store.new_session_id()
    d = store.session_dir(sid)
    d.mkdir(parents=True)
    suffix = src_path.suffix.lower() or ".bin"
    dst = d / f"input{suffix}"
    if move:
        shutil.move(str(src_path), dst)
    else:
        shutil.copy2(src_path, dst)
    meta = {"id": sid, "name": name, "status": "queued", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "input_file": dst.name, "input_sha256": sha, "cache_key": key, "settings": settings.cache_dict(),
            "audio_channel": audio_channel, "classification": classification, "media": info.to_dict(),
            "duration": round(info.duration, 3), "n_speakers": 0, "model_revisions": MODEL_REVISIONS}
    meta["media"]["path"] = dst.name
    store.save(meta)
    return meta
