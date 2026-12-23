"""Authentic production assets for the Blender pipeline (no inference is re-run).

Writes production_assets/<session-id>/ with a manifest.json listing every file: id, path, session,
format, dimensions/sample rate, time span, model revision, processing configuration, SHA-256,
authenticity classification and intended use. Classifications:
  AUTHENTIC_MODEL_OUTPUT   produced by a model in this session (extracted audio, embeddings)
  AUTHENTIC_MEASUREMENT    measured by PHANTOM code from real data (tracks, sync, spectrograms, metrics)
  SOURCE_MEDIA             the input recording or frames of it
  EDUCATIONAL_DIAGRAM      hand-authored explanation, not data
Speaker embeddings are only exported when explicitly requested (biometric data).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from backend.config import PRODUCTION_DIR, SAMPLE_RATE, VIDEO_FPS, BENCH_RESULTS_PATH
from backend.exports.signals import spectrogram_db, envelope
from backend.media.io import read_wav
from backend.storage import sessions as store


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Manifest:
    def __init__(self, root: Path, sid: str, meta: dict):
        self.root, self.sid, self.meta = root, sid, meta
        self.assets = []

    def add(self, path: Path, fmt: str, cls: str, use: str, **extra):
        rel = path.relative_to(self.root).as_posix()
        self.assets.append({"asset_id": f"{self.sid}:{rel}", "path": rel, "source_session": self.sid, "format": fmt,
                            "authenticity": cls, "intended_use": use, "sha256": _sha(path),
                            "bytes": path.stat().st_size, "model_revisions": self.meta.get("model_revisions"),
                            "processing": self.meta.get("settings"), **extra})


def export_production_assets(sid: str, include_embeddings: bool = False, include_frames: bool = True,
                             progress=None) -> dict:
    meta = store.load(sid)
    if meta.get("status") != "ready":
        raise RuntimeError("Session is not ready")
    sd = store.session_dir(sid)
    root = PRODUCTION_DIR / sid
    if root.exists():
        shutil.rmtree(root)
    for sub in ("source", "tracking", "landmarks", "mouth_crops", "audio", "spectrograms", "waveforms",
                "synchronization", "benchmarks", "comparisons", "clean_video", "architecture"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    m = Manifest(root, sid, meta)
    dur = meta["duration"]
    span = [0.0, dur]

    def step(f, text):
        if progress:
            progress({"stage": "production", "progress": f, "text": text})

    step(0.05, "audio")
    tracks = {"original_mix": sd / "audio" / "original_mix.wav", "residual": sd / "audio" / "residual.wav"}
    for sp in meta["speakers"]:
        tracks[f"speaker_{sp['index']:02d}"] = sd / "audio" / f"speaker_{sp['index']:02d}.wav"
    enh = sd / "audio" / "enhanced"
    for name, src in tracks.items():
        dst = root / "audio" / f"{name}.wav"
        shutil.copy2(src, dst)
        cls = "SOURCE_MEDIA" if name == "original_mix" else "AUTHENTIC_MEASUREMENT" if name == "residual" else "AUTHENTIC_MODEL_OUTPUT"
        m.add(dst, "wav/float32", cls, "audio bed / per-speaker isolated audio", sample_rate=SAMPLE_RATE, time_span=span,
              note="residual = original minus sum of extracted speakers (noise + errors)" if name == "residual" else None)
        if (enh / f"{name}.wav").is_file():
            d2 = root / "audio" / f"{name}_enhanced.wav"
            shutil.copy2(enh / f"{name}.wav", d2)
            m.add(d2, "wav/float32", "AUTHENTIC_MODEL_OUTPUT", "DeepFilterNet3-enhanced variant", sample_rate=SAMPLE_RATE, time_span=span)
    step(0.2, "spectrograms + waveforms")
    for name, src in tracks.items():
        x, _ = read_wav(src)
        spec, smeta = spectrogram_db(x, max_frames=4000)
        p = root / "spectrograms" / f"{name}.npz"
        np.savez_compressed(p, db=spec.astype(np.float16), **{k: np.array(v) for k, v in smeta.items() if not isinstance(v, str)})
        m.add(p, "npz (db: freq x time float16)", "AUTHENTIC_MEASUREMENT", "spectrogram animation", **smeta, time_span=span)
        env = envelope(x, 8000)
        p = root / "waveforms" / f"{name}.npy"
        np.save(p, env.astype(np.float32))
        m.add(p, "npy (N x 2 min/max)", "AUTHENTIC_MEASUREMENT", "waveform animation", points=len(env),
              seconds_per_point=dur / max(1, len(env)), time_span=span)
    step(0.4, "tracking")
    for name in ("tracks.json", "events.json"):
        src = sd / "analysis" / name
        if src.is_file():
            dst = root / "tracking" / name
            shutil.copy2(src, dst)
            m.add(dst, "json", "AUTHENTIC_MEASUREMENT", "face boxes, mouth crop boxes, lip landmarks per 25 fps slot",
                  fps=VIDEO_FPS, frame_size=json.loads(src.read_text()).get("frame_size") if name == "tracks.json" else None,
                  time_span=span)
    tj = sd / "analysis" / "tracks.json"
    if tj.is_file():
        # Per-speaker lip landmarks + face/mouth boxes as compact arrays (NaN where the face was not visible).
        tr = json.loads(tj.read_text())
        for key, t in tr.get("speakers", {}).items():
            n = len(t["visible"])
            lips_pts = max((len(v) for v in t.get("lips", {}).values()), default=0)
            lips = np.full((n, lips_pts, 2), np.nan, np.float32)
            for slot, pts in t.get("lips", {}).items():
                if int(slot) < n and pts:
                    lips[int(slot), :len(pts)] = pts
            boxes = np.array([b if b and b[0] is not None else [np.nan] * 4 for b in t["boxes"]], np.float32)
            mouth = np.array([b if b and b[0] is not None else [np.nan] * 3 for b in t["mouth"]], np.float32)
            p = root / "landmarks" / f"speaker_{int(key):02d}.npz"
            np.savez_compressed(p, lips=lips, face_box=boxes, mouth_crop=mouth, visible=np.array(t["visible"], bool))
            m.add(p, "npz (lips: slots x points x 2 px; face_box x0,y0,x1,y1; mouth_crop cx,cy,side)", "AUTHENTIC_MEASUREMENT",
                  "lip-landmark overlay / face tracking animation", fps=VIDEO_FPS, frame_size=tr.get("frame_size"), time_span=span)
    src = sd / "analysis" / "sync.json"
    if src.is_file():
        dst = root / "synchronization" / "sync.json"
        shutil.copy2(src, dst)
        m.add(dst, "json", "AUTHENTIC_MEASUREMENT", "audio/video timeline, slot->frame mapping, window schedule", time_span=span)
    win = root / "synchronization" / "model_windows.json"
    win.write_text(json.dumps({"windows_samples": meta["extraction"]["windows"], "sample_rate": SAMPLE_RATE,
                               "chunk_seconds": meta["extraction"]["chunk_seconds"],
                               "context_seconds": meta["extraction"]["context_seconds"]}, indent=1))
    m.add(win, "json", "AUTHENTIC_MEASUREMENT", "model input/kept windows", time_span=span)
    step(0.55, "mouth crops")
    for sp in meta["speakers"]:
        p = sd / "analysis" / "crops" / f"speaker_{sp['index']:02d}.npy"
        if p.is_file():
            c = np.load(p)
            dst = root / "mouth_crops" / f"speaker_{sp['index']:02d}.npz"
            np.savez_compressed(dst, crops=c)
            m.add(dst, "npz (crops: T x 96 x 96 uint8 grayscale)", "AUTHENTIC_MEASUREMENT",
                  "exact Falcon visual input per 25 fps slot", fps=VIDEO_FPS, dimensions=[96, 96], frames=int(c.shape[0]),
                  time_span=span)
            import cv2
            sheet = np.concatenate([c[i] for i in range(0, c.shape[0], max(1, c.shape[0] // 24))][:24], axis=1)
            sp_png = root / "mouth_crops" / f"speaker_{sp['index']:02d}_contact_sheet.png"
            cv2.imwrite(str(sp_png), sheet)
            m.add(sp_png, "png", "AUTHENTIC_MEASUREMENT", "contact sheet preview", dimensions=list(sheet.shape[::-1]))
        th = sd / "analysis" / "thumbs" / f"speaker_{sp['index']:02d}.jpg"
        if th.is_file():
            dst = root / "tracking" / f"thumb_speaker_{sp['index']:02d}.jpg"
            shutil.copy2(th, dst)
            m.add(dst, "jpg", "SOURCE_MEDIA", "speaker thumbnail")
    step(0.7, "source video")
    src_video = sd / meta["input_file"]
    if (sd / "preview.mp4").is_file():
        dst = root / "clean_video" / "source_aligned.mp4"
        shutil.copy2(sd / "preview.mp4", dst)
        m.add(dst, "mp4 (H.264, no audio, t=0 = first audio sample)", "SOURCE_MEDIA", "clean footage without overlays",
              time_span=span)
    if include_frames and (sd / "preview.mp4").is_file():
        fr = root / "source" / "frames"
        fr.mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(sd / "preview.mp4"), "-vf", f"fps={VIDEO_FPS},scale=960:-2",
                        "-q:v", "3", str(fr / "frame_%05d.jpg")], capture_output=True, timeout=3600)
        n = len(list(fr.glob("*.jpg")))
        idx = root / "source" / "frames_index.json"
        idx.write_text(json.dumps({"fps": VIDEO_FPS, "count": n, "pattern": "frames/frame_%05d.jpg",
                                   "frame_k_time_s": "(k-1)/25", "scaled_width": 960}, indent=1))
        m.add(idx, "json", "SOURCE_MEDIA", f"{n} JPEG frames at 25 fps (960 px wide) for compositing", time_span=span)
    step(0.8, "comparisons")
    comp = {}
    if (BENCH_RESULTS_PATH / "scenarios.json").is_file():
        shutil.copy2(BENCH_RESULTS_PATH / "scenarios.json", root / "benchmarks" / "scenarios.json")
        m.add(root / "benchmarks" / "scenarios.json", "json", "AUTHENTIC_MEASUREMENT", "SYNTHETIC benchmark results")
    for name in ("hardware.json", "ablation.json", "sync_tolerance.json", "lock.json"):
        p = BENCH_RESULTS_PATH / name
        if p.is_file():
            shutil.copy2(p, root / "benchmarks" / name)
            m.add(root / "benchmarks" / name, "json", "AUTHENTIC_MEASUREMENT", "benchmark summary")
    for k in ("cross_track_similarity", "extraction", "tracking", "sync", "identity", "speakers", "residual"):
        if k in meta:
            comp[k] = meta[k] if k != "identity" else {kk: vv for kk, vv in meta[k].items() if kk != "projection"}
    p = root / "comparisons" / "session_metrics.json"
    p.write_text(json.dumps(comp, indent=1))
    m.add(p, "json", "AUTHENTIC_MEASUREMENT", "session numbers (latency, RTF, identity, cross-track similarity)")
    from backend.registry import load as reg_load
    p = root / "architecture" / "model_registry.json"
    p.write_text(json.dumps(reg_load(), indent=1))
    m.add(p, "json", "AUTHENTIC_MEASUREMENT", "model sizes, parameters, licences, revisions")
    p = root / "architecture" / "pipeline_diagram.json"
    p.write_text(json.dumps({"note": "Hand-authored description of the PHANTOM pipeline for animation.", "stages": [
        "video decode (timestamped)", "YuNet face detection", "MediaPipe 478 landmarks", "tracker (Hungarian + appearance)",
        "mouth crop 96x96 gray @25 fps per speaker", "Falcon per speaker (shared weights)", "WeSpeaker verification",
        "DeepFilterNet3 (optional)", "Reality Mixer (gains, mute, solo, limiter)"]}, indent=1))
    m.add(p, "json", "EDUCATIONAL_DIAGRAM", "architecture explainer (not data)")
    if include_embeddings and (sd / "embeddings" / "voiceprints.npy").is_file():
        (root / "speaker_embeddings").mkdir(exist_ok=True)
        dst = root / "speaker_embeddings" / "voiceprints.npy"
        shutil.copy2(sd / "embeddings" / "voiceprints.npy", dst)
        m.add(dst, "npy (speakers x 256)", "AUTHENTIC_MODEL_OUTPUT", "embedding visualisation (biometric; consent required)")
        idj = sd / "embeddings" / "identity.json"
        if idj.is_file():
            shutil.copy2(idj, root / "speaker_embeddings" / "identity.json")
            m.add(root / "speaker_embeddings" / "identity.json", "json", "AUTHENTIC_MEASUREMENT",
                  "per-segment verification + PCA projection (uncalibrated)")
    step(0.95, "manifest")
    manifest = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "session": sid, "session_name": meta.get("name"),
                "classification": meta.get("classification"), "duration_s": dur,
                "speakers": [{k: s.get(k) for k in ("index", "name", "color")} for s in meta["speakers"]],
                "assets": m.assets, "embeddings_included": include_embeddings,
                "privacy": "Contains faces/voices of the recorded people. Keep local unless everyone consented."}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return {"path": str(root), "assets": len(m.assets)}
