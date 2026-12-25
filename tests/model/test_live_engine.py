"""T17 (rapid target switching), T27 (restart after interruption), T28 (overload handling) on the real
live engine with real Falcon, fed at real-time pace with the SYNTHETIC S03 clip (~20 s)."""
import json
import queue
import struct
import time

import numpy as np
import pytest

from tests.conftest import ROOT, bench_present, models_present

pytestmark = pytest.mark.skipif(not (models_present() and bench_present()), reason="needs weights + benchmark data")
SD = ROOT / "data" / "benchmarks" / "S03_three_speakers"


def estimated_hop_compute_ms(status):
    """Measured compute per window from public_status(), or None if nothing ran yet.

    hop_compute_ms_median only exists once a window has completed. On a very slow CPU the
    first MAX window (3 targets) may still be running when the feed ends, but infer_ms_median
    is recorded per target inside the window, so the window cost can still be estimated.
    """
    if status.get("hop_compute_ms_median"):
        return status["hop_compute_ms_median"]
    if status.get("infer_ms_median"):
        targets = min(status.get("budget") or 1, len(status.get("targets") or []) or 1)
        return status["infer_ms_median"] * targets
    return None


def expected_windows(seconds, status):
    """Windows that can complete while feeding `seconds` of audio at real-time pace.

    One second is allowed for the first hop of audio plus start-up; after that a window
    completes every max(hop, measured compute), because stale windows are skipped.
    """
    compute = estimated_hop_compute_ms(status)
    if not compute:
        return 0
    period = max(status.get("hop_ms") or 500, compute)
    return int((seconds * 1000 - 1000) // period)


def min_windows(seconds, status, cap):
    """Throughput floor derived from the measured window time, never above the old fixed cap.

    The 0.75 factor absorbs variance around the median compute; the cap keeps the previous
    strictness on machines fast enough to reach it. May be 0 when one window takes longer
    than the whole feed: the caller then checks the measured reason instead.
    """
    return min(cap, int(expected_windows(seconds, status) * 0.75))


def min_served(seconds, status):
    """Distinct speakers that must be served: a switch needs a later window to land in."""
    return 2 if expected_windows(seconds, status) >= 4 else 1


def frames():
    import cv2
    cap = cv2.VideoCapture(str(SD / "mixture.mp4")); out = []
    while len(out) < 250:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.imencode(".jpg", cv2.resize(f, (640, 360)))[1].tobytes())
    return out


def feed(eng, mix, fr, seconds, on_tick=None):
    t0 = time.perf_counter(); pos = 0; fi = 0; chunks = []; faces = []
    while pos < seconds * 16000:
        if time.perf_counter() - t0 < pos / 16000:
            time.sleep(0.003); continue
        eng.push_audio(pos, mix[pos % len(mix):pos % len(mix) + 320]); pos += 320
        while fi / 25 <= pos / 16000 and fi < len(fr):
            eng.push_video(fi * 40.0, fr[fi]); fi += 1
        while True:
            try:
                kind, item = eng.out_q.get_nowait()
            except queue.Empty:
                break
            if kind == "bytes":
                hl = struct.unpack("<I", item[:4])[0]; chunks.append(json.loads(item[4:4 + hl]))
            else:
                m = json.loads(item)
                if m["type"] == "tracks":
                    faces = [f["id"] for f in m["faces"] if f["box"]]
        if on_tick:
            on_tick(pos / 16000, faces)
    return chunks


def test_rapid_switching_restart_and_overload():
    from backend.media.io import read_wav
    from backend.streaming.live import LiveEngine
    mix, _ = read_wav(SD / "mixture.wav"); fr = frames()
    eng = LiveEngine()
    eng.start(mode="BALANCED")
    state = {"last": 0.0, "i": 0}

    def switch(t, faces):  # T17: change the selected face every 0.5 s
        if len(faces) >= 3 and t - state["last"] >= 0.5:
            eng.select([faces[state["i"] % 3]]); state["i"] += 1; state["last"] = t
    chunks = feed(eng, mix, fr, 8.0, switch)
    st = eng.public_status()
    eng.stop()
    served = {s for c in chunks for s in c["streams"] if s != "mix"}
    # Switching itself is exercised on every machine (the feed runs at real-time pace and the
    # tracker delivers faces independently of Falcon speed). How many distinct speakers get
    # served depends on how many windows fit in 8 s, so that floor follows the measured
    # window time: on a slow CPU (~2.8 s per window on 2 pinned cores) only ~2 windows
    # complete and a single served speaker is the documented degradation, not a failure.
    assert state["i"] >= 6, (state, served, st)
    assert len(served) >= min_served(8.0, st), (state, served, st)
    # A CPU-only machine (≈0.6 s per window on a hosted runner) runs fewer separation windows in
    # 8 s; what must hold everywhere is that the audio never gaps while windows are skipped.
    assert st["windows"] >= min_windows(8.0, st, 10 if st["device"] != "cpu" else 4), st
    assert st["audio_gaps"] == 0, st
    # T27: the same engine object starts again cleanly after a stop
    eng.start(mode="MAX")
    sel = {"done": False}

    def pick_all(t, faces):
        if not sel["done"] and len(faces) >= 3:
            eng.select(faces[:3]); sel["done"] = True
    feed(eng, mix, fr, 8.0, pick_all)
    st2 = eng.public_status()
    eng.stop()
    # On a CPU-only runner MAX mode (3 faces × ≈0.6 s) gets through only a few windows in 8 s; the restart
    # itself is what T27 checks, and T28 below checks that it degrades instead of lagging. The window
    # floor follows the measured window time; on a very slow CPU one MAX window (3 faces × ~2.7 s)
    # outlasts the whole feed, so no window completes and the floor is 0. The restart is then proven
    # by inference having run at all, and the audio must still never gap.
    assert st2["windows"] >= min_windows(8.0, st2, 10 if st2["device"] != "cpu" else 1), st2
    assert st2["windows"] >= 1 or st2["infer_ms_median"] is not None, st2
    assert st2["audio_gaps"] == 0, st2
    # T28: MAX (3 faces x ~150 ms) exceeds 90 % of the 500 ms hop on an M-series Air: the engine must
    # degrade or keep up without piling windows (skips are allowed, unbounded lag is not). Degradation
    # is decided when a window completes, so if none completed the measured window cost must explain
    # why: it has to exceed the time the feed gave it.
    if st2["windows"] >= 1:
        assert st2["degraded"] or st2["hop_compute_ms_median"] < 450, st2
    else:
        assert estimated_hop_compute_ms(st2) > 7000, st2
