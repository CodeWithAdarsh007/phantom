"""Hardware measurements on this machine: model load times, Falcon latency MPS vs CPU, offline speed for
1/2/3 speakers, memory, and a sustained live run (default 10 min) that records drift in latency/load.

Inputs are the SYNTHETIC S03 mixture and PHANTOM's own crops for it. All numbers are wall-clock
measurements from this process; nothing is estimated.

python -m backend.benchmarks.hardware [--sustain-seconds 600]
"""
from __future__ import annotations

import argparse
import json
import platform
import queue
import subprocess
import time

import numpy as np
import psutil

from backend.config import BENCH_DIR, BENCH_RESULTS_PATH, SAMPLE_RATE
from backend.media.io import read_wav
from backend.storage import sessions as store


def _sysinfo() -> dict:
    def sh(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""
    import torch
    return {"chip": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "macos": platform.mac_ver()[0],
            "python": platform.python_version(), "torch": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()), "cpu_threads": torch.get_num_threads()}


def _thermal() -> str:
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
        lines = [l.strip() for l in out.splitlines() if "CPU_Speed_Limit" in l or "warning level" in l.lower()]
        return "; ".join(lines) or out.strip().splitlines()[-1]
    except Exception as exc:  # noqa: BLE001
        return f"unavailable ({exc})"


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def _med(fn, n: int) -> tuple[float, float]:
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def run(sustain_seconds: float = 600) -> dict:
    import torch
    from backend.separation.falcon import FalconExtractor
    info = _sysinfo()
    rows: list[dict] = []
    models: dict[str, dict] = {}
    res = json.loads((BENCH_RESULTS_PATH / "scenarios.json").read_text())["S03_three_speakers"]
    d = store.session_dir(res["session"])
    mix, _ = read_wav(BENCH_DIR / "S03_three_speakers" / "mixture.wav")
    crops = [np.load(d / "analysis" / "crops" / f"speaker_{r['speaker']:02d}.npy") for r in res["rows"]]
    rss0 = _rss_mb()

    # ---- load times (cold in this process)
    devices = ["mps", "cpu"] if info["mps_available"] else ["cpu"]
    fx = {}
    for dev in devices:
        t = time.perf_counter(); fx[dev] = FalconExtractor.shared(dev); load = time.perf_counter() - t
        rows.append({"name": f"Falcon load ({dev.upper()})", "value": f"{load:.2f} s", "note": "checkpoint read + strict load + to(device)"})
    rss_falcon = _rss_mb()
    from backend.vision.landmarks import TwoStageFaceLandmarker
    t = time.perf_counter(); lm = TwoStageFaceLandmarker(); lm_load = time.perf_counter() - t
    from backend.identity.embedder import SpeakerEmbedder
    t = time.perf_counter(); emb = SpeakerEmbedder.shared(); emb_load = time.perf_counter() - t
    rows.append({"name": "Face pipeline load (YuNet + MediaPipe)", "value": f"{lm_load:.2f} s", "note": "CPU"})
    rows.append({"name": "WeSpeaker load", "value": f"{emb_load:.2f} s", "note": "ONNX Runtime CPU, 2 threads"})

    # ---- single 2 s window latency
    a2 = mix[:32000].astype(np.float32); c2 = crops[0][:50]
    for dev in devices:
        fx[dev].window(a2, c2)
        med, p95 = _med(lambda: fx[dev].window(a2, c2), 20 if dev == "mps" else 8)
        models.setdefault("falcon", {})[dev] = {"window_ms_median": round(med, 1), "window_ms_p95": round(p95, 1)}
        rows.append({"name": f"Falcon 2 s window ({dev.upper()})", "value": f"{med:.0f} ms", "note": f"median; p95 {p95:.0f} ms; live hop budget 500 ms"})
        if dev == "mps":
            for k in (2, 3):
                medb, _ = _med(lambda: fx[dev].window_batch(a2, [c[:50] for c in crops[:k]]), 10)
                rows.append({"name": f"Falcon batch of {k} windows (MPS)", "value": f"{medb:.0f} ms", "note": f"vs {k}× single = {k * med:.0f} ms"})
    models["falcon"]["latency"] = " · ".join(f"{dev.upper()} {models['falcon'][dev]['window_ms_median']:.0f} ms / 2 s window" for dev in devices)

    # ---- landmarks + embedder latency
    import cv2
    cap = cv2.VideoCapture(str(BENCH_DIR / "S03_three_speakers" / "mixture.mp4")); ok, frame = cap.read(); cap.release()
    lm.detect(frame)
    medl, _ = _med(lambda: lm.detect(frame), 20)
    rows.append({"name": "Face detection + landmarks, 3 faces, 1280×720", "value": f"{medl:.0f} ms", "note": "per analysed frame, CPU"})
    models["face_landmarker"] = {"latency": f"{medl:.0f} ms per 720p frame with 3 faces (two-stage, incl. YuNet)"}
    x3 = mix[:48000]
    emb.embed(x3)
    mede, _ = _med(lambda: emb.embed(x3), 10)
    rows.append({"name": "WeSpeaker embedding of 3 s", "value": f"{mede:.0f} ms", "note": "CPU"})
    models["wespeaker"] = {"latency": f"{mede:.0f} ms per 3 s segment (CPU)"}
    lm.close()

    # ---- offline extraction 1/2/3 speakers
    dur = len(mix) / SAMPLE_RATE
    for dev in devices:
        for k in (1, 2, 3):
            t = time.perf_counter()
            for c in crops[:k]:
                fx[dev].extract(mix, c)
            sec = time.perf_counter() - t
            rows.append({"name": f"Offline extraction, {k} speaker{'s' if k > 1 else ''} ({dev.upper()})", "value": f"{sec:.1f} s",
                         "note": f"{dur:.0f} s clip · RTF {sec / dur:.3f} total"})
            models["falcon"][f"offline_rtf_{k}spk_{dev}"] = round(sec / dur, 3)

    # ---- memory
    mps_mb = round(torch.mps.driver_allocated_memory() / 1e6, 1) if info["mps_available"] else None
    rows.append({"name": "Process RSS after loading models", "value": f"{_rss_mb():.0f} MB", "note": f"{rss0:.0f} MB before Falcon, {rss_falcon:.0f} MB after Falcon on {'+'.join(devices)}"})
    if mps_mb is not None:
        rows.append({"name": "MPS driver memory", "value": f"{mps_mb:.0f} MB", "note": "torch.mps.driver_allocated_memory()"})
    rows.append({"name": "Thermal state before sustained run", "value": _thermal(), "note": "pmset -g therm"})

    # ---- sustained live run
    sustained = _sustain(sustain_seconds) if sustain_seconds > 0 else None
    if sustained:
        first, last = sustained["per_minute"][0], sustained["per_minute"][-1]
        rows.append({"name": f"Sustained live BALANCED, {sustain_seconds / 60:.0f} min", "value": f"{first['infer_ms_median']:.0f} → {last['infer_ms_median']:.0f} ms",
                     "note": f"Falcon window median first vs last minute · skipped windows {sustained['skipped_windows']} · degraded {sustained['degraded_ever']}"})
        rows.append({"name": "Thermal state after sustained run", "value": sustained["thermal_after"], "note": "pmset -g therm"})
    return {"classification": "MEASUREMENT on SYNTHETIC input", "machine": f"{info['chip']} · {info['ram_gb']} GB · macOS {info['macos']}",
            "system": info, "rows": rows, "models": models, "sustained": sustained}


def _sustain(seconds: float) -> dict:
    """Live engine in BALANCED mode (2 faces, 2 s context) fed with the looping S03 clip at real-time pace."""
    import cv2
    from backend.streaming.live import LiveEngine
    sd = BENCH_DIR / "S03_three_speakers"
    mix, _ = read_wav(sd / "mixture.wav")
    cap = cv2.VideoCapture(str(sd / "mixture.mp4")); frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.imencode(".jpg", cv2.resize(f, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
    cap.release()
    eng = LiveEngine(); eng.start(mode="BALANCED", context_s=2)
    n_clip = len(mix); block = 320; pos = 0; fi = 0
    t0 = time.perf_counter(); per_min = []; minute_start = 0.0; degraded_ever = False
    selected = False
    try:
        while pos < seconds * SAMPLE_RATE:
            target = pos / SAMPLE_RATE
            now = time.perf_counter() - t0
            if now < target:
                time.sleep(min(0.005, target - now)); continue
            i = pos % n_clip
            eng.push_audio(pos, mix[i:i + block] if i + block <= n_clip else np.concatenate([mix[i:], mix[:i + block - n_clip]]))
            pos += block
            while fi / 25 <= pos / SAMPLE_RATE:
                eng.push_video(fi * 40.0, frames[fi % len(frames)]); fi += 1
            while True:
                try:
                    kind, item = eng.out_q.get_nowait()
                except queue.Empty:
                    break
                if kind == "text" and not selected:
                    m = json.loads(item)
                    if m.get("type") == "tracks" and len([f for f in m["faces"] if f["box"]]) >= 3:
                        eng.select([f["id"] for f in m["faces"] if f["box"]][:2]); selected = True
            degraded_ever |= bool(eng.stats["degraded"])
            if now - minute_start >= 60:
                st = eng.public_status()
                per_min.append({"minute": len(per_min) + 1, "infer_ms_median": st["infer_ms_median"], "infer_ms_p95": st["infer_ms_p95"],
                                "hop_compute_ms_median": st["hop_compute_ms_median"], "skipped_windows_total": st["skipped_windows"],
                                "degraded": st["degraded"], "rss_mb": round(_rss_mb()), "vision_ms_median": st["vision_ms_median"]})
                print(json.dumps(per_min[-1]), flush=True)
                minute_start = now
        st = eng.public_status()
    finally:
        eng.stop()
    return {"mode": "BALANCED (2 targets, 2 s context)", "seconds": seconds, "per_minute": per_min, "skipped_windows": st["skipped_windows"],
            "windows": st["windows"], "degraded_ever": degraded_ever, "thermal_after": _thermal(),
            "note": "Live engine fed in real time with the looping SYNTHETIC S03 clip; numbers are rolling medians at each minute mark."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sustain-seconds", type=float, default=600)
    a = ap.parse_args()
    r = run(a.sustain_seconds)
    BENCH_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    (BENCH_RESULTS_PATH / "hardware.json").write_text(json.dumps(r, indent=1))
    for row in r["rows"]:
        print(f"{row['name']:50s} {row['value']:>16s}  {row.get('note', '')}")
