"""EP.006 live benchmark: one selected speaker at a time, with a target switch, on SYNTHETIC mixtures.

Same feeding as ``live_bench`` (20 ms audio blocks and 25 fps JPEG frames on one clock, real-time pace,
no browser). A schedule selects one ground-truth speaker, then switches to another. Each selection segment
is scored against that speaker's clean reference (SI-SDR, SI-SDRi) and decomposed into target / other
speaker / artefacts (``projection_breakdown``), so leakage of the unselected speaker is measured, not guessed.

Measured here: Falcon time per window, engine compute latency (last sample of a window pushed -> its chunk
leaves the engine), selection-switch latency (select() -> first chunk of the new target leaves the engine),
skipped windows, fallbacks, peak RSS.
Derived (not measured here): the browser's scheduled-playback latency, which also needs the client's
playback lead and the audio device. The browser measures that separately (tests/browser/qa_live.py).

    python -m backend.benchmarks.ep006_live                 # default sweep on S02
    python -m backend.benchmarks.ep006_live S05_similar_voices 250:80 500:80
"""
from __future__ import annotations

import json
import queue
import resource
import struct
import sys
import time

import numpy as np

from backend.benchmarks.metrics import projection_breakdown, si_sdr
from backend.config import BENCH_DIR, SAMPLE_RATE
from backend.media.io import read_wav

ROOT_OUT = BENCH_DIR.parent / "ep006"


def _frames(sd, total_s: float) -> list[bytes]:
    import cv2
    cap = cv2.VideoCapture(str(sd / "mixture.mp4"))
    out = []
    while len(out) < int(total_s * 25) + 1:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
        out.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
    cap.release()
    return out


def run(scenario: str = "S02_two_speakers", hop_ms: int = 500, guard_ms: int = 80, context_s: int = 2,
        schedule: list[tuple[float, int]] | None = None, mode: str = "SELECTED", device: str = "auto",
        mix_override: np.ndarray | None = None, return_audio: bool = False, on_engine=None) -> dict:
    """schedule: [(time_s, source_index)], e.g. [(2.0, 0), (9.0, 1)]: select speaker 1 at 2 s, speaker 2 at 9 s.
    mix_override: feed this audio instead of the scenario's mixture (same length; e.g. with an added off-screen voice).
    return_audio: also return the selected-target output stream ("_out") and its epoch per sample ("_owner").
    on_engine(engine) -> optional select function(targets) -> epoch, called once the engine has started (used to
    run the EP.006 FusionSession on top of the same engine)."""
    from backend.streaming.live import LiveEngine

    sd = BENCH_DIR / scenario
    sc = json.loads((sd / "scenario.json").read_text())
    mix, _ = read_wav(sd / "mixture.wav")
    if mix_override is not None:
        mix = np.asarray(mix_override, np.float32)[:len(mix)]
    srcs = [read_wav(sd / s["file"])[0] for s in sc["speakers"]]
    total = len(mix) / SAMPLE_RATE
    schedule = schedule or [(2.0, 0), (9.0, 1)]
    frames = _frames(sd, total)
    n_total = len(mix)
    hop = hop_ms * SAMPLE_RATE // 1000

    eng = LiveEngine()
    eng.start(mode=mode, device=device, context_s=context_s, hop_ms=hop_ms, guard_ms=guard_ms)
    select_fn = (on_engine(eng) if on_engine else None) or eng.select
    out = np.zeros(n_total + SAMPLE_RATE, np.float32)     # the selected-target stream, whoever it is
    owner = np.full(n_total + SAMPLE_RATE, -1, np.int16)  # which epoch produced each output sample
    push_time: dict[int, float] = {}
    lat_ms: list[float] = []
    last_tracks: list[dict] = []
    epochs: dict[int, int] = {}  # epoch -> source index
    tile_w = sc["tile_size"][0]
    sx = 640 / sc["canvas"][0]

    def drain():
        nonlocal last_tracks
        while True:
            try:
                kind, item = eng.out_q.get_nowait()
            except queue.Empty:
                return
            if kind == "text":
                m = json.loads(item)
                if m["type"] == "tracks":
                    last_tracks = m["faces"]
                continue
            hl = struct.unpack("<I", item[:4])[0]
            hdr = json.loads(item[4:4 + hl])
            n = hdr["n"]
            body = np.frombuffer(item[4 + hl:], "<i2").astype(np.float32) / 32767
            if hdr["window_end"] in push_time:
                lat_ms.append((time.perf_counter() - push_time[hdr["window_end"]]) * 1000)
            keys = hdr["streams"]
            tgt = [k for k in keys if k != "mix"]
            if not tgt:
                continue
            i = keys.index(tgt[0])
            s = hdr["start"]
            if 0 <= s < len(out):
                seg = body[i * n:(i + 1) * n][:len(out) - s]
                out[s:s + len(seg)] = seg
                owner[s:s + len(seg)] = hdr["epoch"]

    def face_for(src_i: int, fi: int) -> int | None:
        xs = sc["positions_x_per_frame"][min(fi, len(sc["positions_x_per_frame"]) - 1)]
        if xs[src_i] is None:
            return None
        cx_truth = (xs[src_i] + tile_w / 2) * sx
        best = None
        for f in last_tracks:
            if not f["box"]:
                continue
            d = abs((f["box"][0] + f["box"][2]) / 2 - cx_truth)
            if d < tile_w * sx / 2 and (best is None or d < best[0]):
                best = (d, f["id"])
        return best[1] if best else None

    pending = list(schedule)
    switch_times: list[tuple[float, int, int]] = []
    t0 = time.perf_counter()
    pos = fi = 0
    try:
        while pos < n_total:
            now = time.perf_counter() - t0
            if now < pos / SAMPLE_RATE:
                time.sleep(min(0.004, pos / SAMPLE_RATE - now))
                continue
            eng.push_audio(pos, mix[pos:pos + 320].astype(np.float32))
            pos += 320
            if pos % hop == 0:
                push_time[pos] = time.perf_counter()
            while fi < len(frames) and fi / 25 <= pos / SAMPLE_RATE:
                eng.push_video(fi * 40.0, frames[fi])
                fi += 1
            drain()
            if pending and pos / SAMPLE_RATE >= pending[0][0]:
                tid = face_for(pending[0][1], fi)
                if tid is not None:
                    ep = select_fn([tid])
                    epochs[ep] = pending[0][1]
                    switch_times.append((pos / SAMPLE_RATE, pending[0][1], ep))
                    pending.pop(0)
        time.sleep(0.6)
        drain()
        status = eng.public_status()
    finally:
        eng.stop()

    segs = []
    bounds = [s[0] for s in switch_times] + [total]
    for k, (t_sel, src_i, ep) in enumerate(switch_times):
        a = int(t_sel * SAMPLE_RATE) if k else int((t_sel + context_s + 0.5) * SAMPLE_RATE)  # first segment: skip warm-up
        b = int(bounds[k + 1] * SAMPLE_RATE)
        mask = owner[a:b] == ep
        if mask.sum() < SAMPLE_RATE:
            segs.append({"source": src_i + 1, "epoch": ep, "error": "less than 1 s of output from this selection"})
            continue
        idx = np.flatnonzero(mask) + a
        lo, hi = idx[0], idx[-1] + 1
        est, ref, mx = out[lo:hi], srcs[src_i][lo:hi], mix[lo:hi]
        others = [s[lo:hi] for j, s in enumerate(srcs) if j != src_i]
        pb = projection_breakdown(est, ref, others)
        segs.append({"source": src_i + 1, "grid_speaker": sc["speakers"][src_i]["grid_speaker"], "epoch": ep,
                     "seconds": round((hi - lo) / SAMPLE_RATE, 2), "first_output_after_select_s": round(lo / SAMPLE_RATE - t_sel, 3),
                     "si_sdr": round(si_sdr(est, ref), 2), "si_sdr_mixture": round(si_sdr(mx, ref), 2),
                     "si_sdri": round(si_sdr(est, ref) - si_sdr(mx, ref), 2),
                     "leakage_db": [round(v, 1) for v in pb["interferer_leakage_db"]], "artifact_db": round(pb["artifact_db"], 1)})
    lat = np.array(lat_ms) if lat_ms else np.array([np.nan])
    st = status
    extra = {"_out": out[:n_total], "_owner": owner[:n_total]} if return_audio else {}
    return {**extra,
        "scenario": scenario, "classification": "SYNTHETIC MIXTURE (GRID, CC BY 4.0)", "mode": mode,
        "hop_ms": st["hop_ms"], "guard_ms": st["guard_ms"], "context_s": context_s, "device": st["device"],
        "requested": {"hop_ms": hop_ms, "guard_ms": guard_ms}, "segments": segs,
        "mean_si_sdri": round(float(np.mean([s["si_sdri"] for s in segs if "si_sdri" in s])), 2) if any("si_sdri" in s for s in segs) else None,
        "measured": {
            "falcon_ms_median": st["infer_ms_median"], "falcon_ms_p95": st["infer_ms_p95"],
            "compute_latency_ms_median": round(float(np.nanmedian(lat)), 1),
            "compute_latency_ms_p95": round(float(np.nanpercentile(lat, 95)), 1),
            "switch_ms_median": st["switch_ms_median"],
            "skipped_windows": st["skipped_windows"], "windows": st["windows"], "hop_fallback": st["hop_fallback"],
            "audio_gaps": st["audio_gaps"], "video_dropped": st["video_dropped"],
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        },
        "derived": {
            "oldest_sample_engine_ms": round(st["hop_ms"] + st["guard_ms"] + float(np.nanmedian(lat)), 1),
            "newest_sample_engine_ms": round(st["guard_ms"] + float(np.nanmedian(lat)), 1),
            "real_time_factor": round(float(st["infer_ms_median"] or 0) / st["hop_ms"], 3),
            "note": "capture of the oldest / newest sample of a chunk -> chunk leaves the engine = hop + guard (or guard) + "
                    "measured compute latency. Browser playback adds its lead and the device latency.",
        },
    }


SWEEP = [(500, 80), (250, 80), (250, 40), (250, 20), (500, 40)]


if __name__ == "__main__":
    args = sys.argv[1:]
    scenario = args.pop(0) if args and not args[0][0].isdigit() else "S02_two_speakers"
    cfgs = [tuple(int(v) for v in a.split(":")) for a in args] or SWEEP
    ROOT_OUT.mkdir(parents=True, exist_ok=True)
    p = ROOT_OUT / "live_sweep.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for hop_ms, guard_ms in cfgs:
        r = run(scenario, hop_ms, guard_ms)
        res[f"{scenario}:hop{hop_ms}:guard{guard_ms}"] = r
        p.write_text(json.dumps(res, indent=1))
        print(json.dumps({"cfg": f"{scenario} hop {r['hop_ms']} guard {r['guard_ms']}",
                          "segs": [(s["source"], s.get("si_sdri"), s.get("leakage_db"), s.get("error")) for s in r["segments"]],
                          **r["measured"], **{k: v for k, v in r["derived"].items() if k != "note"}}), flush=True)
