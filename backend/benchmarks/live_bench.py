"""Live-engine benchmark on a SYNTHETIC scenario, fed at real-time pace (no browser).

Audio is pushed in 20 ms blocks and JPEG frames at 25 fps on the same clock, exactly as the browser
client does. Targets are selected by clicking the tracked face nearest each tile centre (ground truth
positions), then the streamed output chunks are reassembled and scored against the clean references.
Compute latency is measured from the moment a window's last sample was pushed to the moment its
output left the engine; network, jitter buffer and audio-device latency are NOT included here (the
browser measures end-to-end separately).
"""
from __future__ import annotations

import json
import queue
import struct
import sys
import time
from pathlib import Path

import numpy as np

from backend.benchmarks.metrics import si_sdr
from backend.config import BENCH_DIR, BENCH_RESULTS_PATH, SAMPLE_RATE
from backend.media.io import read_wav


def run(scenario: str = "S03_three_speakers", mode: str = "MAX", seconds: float | None = None,
        select_after_s: float = 2.0, device: str = "auto", context_s: int = 2) -> dict:
    import cv2
    from backend.streaming.live import LiveEngine

    sd = BENCH_DIR / scenario
    sc = json.loads((sd / "scenario.json").read_text())
    mix, _ = read_wav(sd / "mixture.wav")
    srcs = [read_wav(sd / s["file"])[0] for s in sc["speakers"]]
    total = len(mix) / SAMPLE_RATE if seconds is None else min(seconds, len(mix) / SAMPLE_RATE)
    cap = cv2.VideoCapture(str(sd / "mixture.mp4"))
    frames = []
    while len(frames) < int(total * 25) + 1:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
        frames.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
    cap.release()

    eng = LiveEngine()
    eng.start(mode=mode, device=device, context_s=context_s)
    n_total = int(total * SAMPLE_RATE)
    out: dict[str, np.ndarray] = {}
    push_time: dict[int, float] = {}
    lat_ms: list[float] = []
    tracks_msgs = []
    selected: dict[int, int] = {}  # track id -> source index
    t0 = time.perf_counter()
    pos = 0
    fi = 0
    block = 320
    tile_w = sc["tile_size"][0]
    sx = 640 / sc["canvas"][0]

    def drain():
        while True:
            try:
                kind, item = eng.out_q.get_nowait()
            except queue.Empty:
                return
            if kind == "text":
                m = json.loads(item)
                if m["type"] == "tracks":
                    tracks_msgs.append(m)
                continue
            hl = struct.unpack("<I", item[:4])[0]
            hdr = json.loads(item[4:4 + hl])
            n = hdr["n"]
            body = np.frombuffer(item[4 + hl:], "<i2").astype(np.float32) / 32767
            we = hdr["window_end"]
            if we in push_time:
                lat_ms.append((time.perf_counter() - push_time[we]) * 1000)
            for i, k in enumerate(hdr["streams"]):
                buf = out.setdefault(k, np.zeros(n_total + SAMPLE_RATE, np.float32))
                s = hdr["start"]
                if 0 <= s < len(buf):
                    seg = body[i * n:(i + 1) * n]
                    buf[s:s + len(seg)] = seg[:len(buf) - s]

    try:
        while pos < n_total:
            target_t = pos / SAMPLE_RATE
            now = time.perf_counter() - t0
            if now < target_t:
                time.sleep(min(0.005, target_t - now))
                continue
            eng.push_audio(pos, mix[pos:pos + block].astype(np.float32))
            pos += block
            if pos % 8000 == 0:
                push_time[pos] = time.perf_counter()
            while fi < len(frames) and fi / 25 <= pos / SAMPLE_RATE:
                eng.push_video(fi * 40.0, frames[fi])
                fi += 1
            drain()
            if not selected and pos / SAMPLE_RATE >= select_after_s and tracks_msgs:
                faces = [f for f in tracks_msgs[-1]["faces"] if f["box"]]
                xs = sc["positions_x_per_frame"][min(fi, len(sc["positions_x_per_frame"]) - 1)]
                for f in faces:
                    cx = (f["box"][0] + f["box"][2]) / 2
                    cands = [(abs((x + tile_w / 2) * sx - cx), i) for i, x in enumerate(xs) if x is not None]
                    if cands:
                        d, i = min(cands)
                        if d < tile_w * sx / 2:
                            selected[f["id"]] = i
                eng.select(list(selected.keys()))
        time.sleep(0.8)
        drain()
        status = eng.public_status()
    finally:
        eng.stop()

    start = int((select_after_s + context_s + 0.5) * SAMPLE_RATE)  # skip warm-up until windows contain selected crops
    rows = []
    for tid, src_i in selected.items():
        y = out.get(str(tid))
        if y is None:
            rows.append({"track": tid, "source": src_i + 1, "error": "no output (mode budget or no crops)"})
            continue
        stop = min(n_total, int(np.flatnonzero(y)[-1]) + 1 if np.any(y) else 0)
        if stop - start < SAMPLE_RATE:
            rows.append({"track": tid, "source": src_i + 1, "error": "too little output"})
            continue
        est, ref, mx = y[start:stop], srcs[src_i][start:stop], mix[start:stop]
        rows.append({"track": tid, "source": src_i + 1, "grid_speaker": sc["speakers"][src_i]["grid_speaker"],
                     "si_sdr": round(si_sdr(est, ref), 2), "si_sdr_mixture": round(si_sdr(mx, ref), 2),
                     "si_sdri": round(si_sdr(est, ref) - si_sdr(mx, ref), 2), "scored_seconds": round((stop - start) / SAMPLE_RATE, 1)})
    lat = np.array(lat_ms) if lat_ms else np.array([np.nan])
    return {"scenario": scenario, "classification": "SYNTHETIC MIXTURE", "mode": mode, "context_s": context_s, "device": status["device"],
            "seconds": round(total, 1), "selected": {str(k): v + 1 for k, v in selected.items()}, "rows": rows,
            "compute_latency_ms": {"median": round(float(np.nanmedian(lat)), 1), "p95": round(float(np.nanpercentile(lat, 95)), 1),
                                   "note": "last pushed sample of a window -> its output leaves the engine; excludes network, jitter buffer, device"},
            "algorithmic_latency_ms": {"guard": 80, "hop": 500,
                                       "note": "a sample is emitted 80 ms (GUARD) before the window end and windows run every 500 ms, so output trails input by 80–580 ms plus compute"},
            "status": status}


CONFIGS = [("ECO", 2), ("BALANCED", 2), ("MAX", 2), ("ECO", 4), ("BALANCED", 3)]


if __name__ == "__main__":
    cfgs = [(c.split("@")[0], int(c.split("@")[1])) for c in sys.argv[1:]] or CONFIGS
    res = {f"{m}@{c}s": run(mode=m, context_s=c) for m, c in cfgs}
    BENCH_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    p = BENCH_RESULTS_PATH / "live.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old = {k: v for k, v in old.items() if "@" in k}  # drop results from before context lengths existed
    old.update(res)
    p.write_text(json.dumps(old, indent=1))
    print(json.dumps({k: {"rows": [(r.get("source"), r.get("si_sdri"), r.get("error")) for r in v["rows"]],
                          "lat": v["compute_latency_ms"]["median"], "skipped": v["status"]["skipped_windows"],
                          "degraded": v["status"]["degraded"], "infer_ms": v["status"]["infer_ms_median"]} for k, v in res.items()}, indent=1))
