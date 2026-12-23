"""Evaluate a processed controlled experiment against its clean references.

Runs only AFTER PHANTOM has produced its session. Reads the session outputs (what PHANTOM extracted) and
the experiment's references/ (what was really said), and writes evaluation/ next to them.

Track ↔ reference mapping is decided by FACE POSITION (the track's face boxes vs the generator's face
trajectory for each take), never by the audio. The audio-optimal assignment is computed separately and
only reported, so a separation failure cannot hide behind a convenient permutation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from backend.benchmarks.metrics import projection_breakdown, rms_db, si_sdr, speech_activity
from backend.config import SAMPLE_RATE
from backend.media import io as mio
from backend.storage import sessions as store

MAX_LAG_S = 0.25


def best_lag(est: np.ndarray, ref: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (samples, positive = estimate late) maximising normalised cross-correlation."""
    n = min(len(est), len(ref))
    a = est[:n] - est[:n].mean()
    b = ref[:n] - ref[:n].mean()
    m = 1 << int(np.ceil(np.log2(2 * n)))
    xc = np.fft.irfft(np.fft.rfft(a, m) * np.conj(np.fft.rfft(b, m)), m)
    xc = np.concatenate([xc[-max_lag:], xc[: max_lag + 1]])
    k = int(np.argmax(xc)) - max_lag
    return k, float(xc[k + max_lag] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """Undo a lag k (estimate late by k samples)."""
    if k == 0:
        return x
    y = np.zeros_like(x)
    if k > 0:
        y[:-k] = x[k:]
    else:
        y[-k:] = x[:k]
    return y


def preservation(est: np.ndarray, ref: np.ndarray, seg_s: float = 0.5) -> dict:
    """How much of the target's speech survives, segment by segment.

    For every 0.5 s segment where the reference is speaking, the local projection gain of the estimate on
    the reference is compared with the clip-wide gain. A segment counts as preserved when it keeps at least
    half the clip-wide gain (−6 dB). Catches words the extractor dropped, which a single SI-SDR hides.
    """
    n = min(len(est), len(ref))
    est, ref = est[:n].astype(np.float64), ref[:n].astype(np.float64)
    g_all = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    act = speech_activity(ref.astype(np.float32), floor_db=-35.0)
    hop = int(SAMPLE_RATE * 0.02)
    L = int(seg_s * SAMPLE_RATE)
    rel = []
    for s0 in range(0, n - L + 1, L):
        a = act[s0 // hop:(s0 + L) // hop]
        if a.size == 0 or a.mean() < 0.5:
            continue
        r, e = ref[s0:s0 + L], est[s0:s0 + L]
        g = float(np.dot(e, r) / (np.dot(r, r) + 1e-12))
        rel.append(g / g_all if g_all > 0 else 0.0)
    rel = np.array(rel)
    db = 20 * np.log10(np.clip(rel, 1e-3, None)) if rel.size else np.zeros(0)
    return {"segments_with_target_speech": int(rel.size),
            "preserved_fraction": round(float((rel >= 0.5).mean()), 3) if rel.size else None,
            "segment_gain_db_median": round(float(np.median(db)), 2) if rel.size else None,
            "segment_gain_db_p10": round(float(np.percentile(db, 10)), 2) if rel.size else None,
            "definition": "share of 0.5 s target-speech segments keeping ≥ −6 dB of the clip-wide projection gain"}


def lip_voice_sync(mouth_open: list[float], ref: np.ndarray, fps: int = 25, max_slots: int = 8) -> dict:
    """Cross-correlate the track's mouth opening with a reference's speech envelope (both at 25 Hz)."""
    mo = np.asarray(mouth_open, np.float64)
    spf = SAMPLE_RATE // fps
    n = min(len(mo), len(ref) // spf)
    env = np.sqrt((ref[: n * spf].astype(np.float64).reshape(n, spf) ** 2).mean(1))
    env = np.log(env + 1e-4)
    mo = mo[:n]
    a = (mo - mo.mean()) / (mo.std() + 1e-9)
    b = (env - env.mean()) / (env.std() + 1e-9)
    cs = []
    for k in range(-max_slots, max_slots + 1):  # k > 0: audio later than lips
        if k >= 0:
            cs.append(float(np.mean(a[: n - k] * b[k:])))
        else:
            cs.append(float(np.mean(a[-k:] * b[: n + k])))
    cs = np.array(cs)
    i = int(np.argmax(cs))
    frac = 0.0
    if 0 < i < len(cs) - 1:  # parabolic sub-slot refinement
        d = cs[i - 1] - 2 * cs[i] + cs[i + 1]
        frac = 0.5 * (cs[i - 1] - cs[i + 1]) / d if d != 0 else 0.0
    return {"peak_correlation": round(float(cs[i]), 3), "zero_lag_correlation": round(float(cs[max_slots]), 3),
            "audio_lag_ms": round((i - max_slots + frac) * 1000 / fps, 1)}


def take_mouth_series(path: Path, seconds: float, fps: int = 25, width: int = 1280) -> np.ndarray:
    """Mouth opening of the (single) face in an ORIGINAL take, same landmarker and rate as PHANTOM's analysis."""
    import subprocess
    from backend.vision.landmarks import TwoStageFaceLandmarker
    info = mio.probe(path)
    h = int(round(info.height * width / info.width / 2) * 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vf", f"fps={fps},scale={width}:{h}", "-t", f"{seconds:.3f}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True)
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, width, 3)
    det = TwoStageFaceLandmarker()
    vals = []
    for k, f in enumerate(frames):
        o = det.detect(f, int(k * 1000 / fps))
        vals.append(o[0].mouth_open if o else np.nan)
    det.close()
    v = np.array(vals, np.float64)
    return np.nan_to_num(v, nan=float(np.nanmean(v)))


def sync_curve(mouth: np.ndarray, ref: np.ndarray, max_slots: int = 12) -> np.ndarray:
    spf = SAMPLE_RATE // 25
    n = min(len(mouth), len(ref) // spf)
    env = np.log(np.sqrt((ref[: n * spf].astype(np.float64).reshape(n, spf) ** 2).mean(1)) + 1e-4)
    a = (mouth[:n] - mouth[:n].mean()) / (mouth[:n].std() + 1e-9)
    b = (env - env.mean()) / (env.std() + 1e-9)
    return np.array([np.mean(a[: n - k] * b[k:]) if k >= 0 else np.mean(a[-k:] * b[: n + k]) for k in range(-max_slots, max_slots + 1)])


def composite_vs_original_sync(exp_dir: Path, tracks: dict, rows: list[dict], refs: list[np.ndarray], seconds: float) -> dict:
    """Did compositing change lip-to-voice timing? Compare the same lip/voice correlation curve measured
    (a) on the composite track and (b) on the original take with its own audio at its own container offset.
    Identical curves (same peak lag) mean the composite kept that take's sync exactly."""
    p = exp_dir / "references" / "sources_local.json"
    if not p.exists():
        return {"available": False, "reason": "original take paths not recorded"}
    paths = [Path(x) for x in json.loads(p.read_text())]
    out = {}
    for r in rows:
        b = r.get("source")
        if not b or not paths[b - 1].exists():
            continue
        src = paths[b - 1]
        info = mio.probe(src)
        a = mio.decode_audio(src)
        off = int(round((info.audio_start - info.video_start) * SAMPLE_RATE))
        a = np.concatenate([np.zeros(max(0, off), np.float32), a])
        c_orig = sync_curve(take_mouth_series(src, seconds), a)
        c_comp = sync_curve(np.asarray(tracks["speakers"][str(r["speaker"])]["mouth_open"], np.float64), refs[b - 1])
        lag = lambda c: (int(np.argmax(c)) - (len(c) - 1) // 2) * 40
        out[r["name"]] = {"take": b, "peak_lag_ms_original": lag(c_orig), "peak_lag_ms_composite": lag(c_comp),
                          "delta_ms": lag(c_comp) - lag(c_orig),
                          "curve_correlation": round(float(np.corrcoef(c_orig, c_comp)[0, 1]), 4),
                          "zero_lag_corr_original": round(float(c_orig[(len(c_orig) - 1) // 2]), 3),
                          "zero_lag_corr_composite": round(float(c_comp[(len(c_comp) - 1) // 2]), 3)}
    out["method"] = ("mouth opening (MediaPipe) vs speech-envelope cross-correlation at 25 Hz, ±480 ms; "
                     "40 ms resolution. The absolute peak lag reflects speaking style, not an A/V offset; delta_ms is the test.")
    return out


def _norm(x: np.ndarray, target_db: float = -24.0) -> np.ndarray:
    g = 10 ** ((target_db - rms_db(x)) / 20)
    y = x * g
    pk = float(np.max(np.abs(y))) or 1.0
    return y * min(1.0, 0.95 / pk)


def evaluate(exp_dir: Path, run_baseline: bool = True, log=print) -> dict:
    from scipy.optimize import linear_sum_assignment
    t0 = time.perf_counter()
    meta = json.loads((exp_dir / "experiment.json").read_text())
    sid = meta["session"]
    if not sid:
        raise ValueError("experiment has not been processed yet")
    sess = store.load(sid)
    sd = store.session_dir(sid)
    refd = exp_dir / "references"
    layout = json.loads((refd / "layout.json").read_text())
    n_src = len(meta["sources"])
    refs = [mio.read_wav(refd / "stems_16k" / f"source_{i + 1:02d}.wav")[0] for i in range(n_src)]
    noise = mio.read_wav(refd / "noise_16k.wav")[0] if (refd / "noise_16k.wav").exists() else None
    mix_ref = mio.read_wav(refd / "mixture_16k.wav")[0]
    mix_ph = mio.read_wav(sd / "audio" / "original_mix.wav")[0]
    speakers = sess["speakers"]
    outs = [mio.read_wav(sd / "audio" / f"speaker_{sp['index']:02d}.wav")[0] for sp in speakers]
    n = min([len(mix_ref), len(mix_ph)] + [len(r) for r in refs] + [len(o) for o in outs])
    input_check = {"phantom_mixture_vs_generated_mixture_max_abs_diff": float(np.max(np.abs(mix_ph[:n] - mix_ref[:n]))),
                   "length_samples": {"phantom_mixture": len(mix_ph), "generated_mixture": len(mix_ref),
                                      "outputs": [len(o) for o in outs]}}

    # ---- mapping by face position (visual), and the audio-oracle permutation as a cross-check
    tracks = json.loads((sd / "analysis" / "tracks.json").read_text())
    fw, fh = tracks["frame_size"]
    sx = layout["canvas"][0] / fw
    cost = np.zeros((len(speakers), n_src))
    for a, sp in enumerate(speakers):
        tr = tracks["speakers"][str(sp["index"])]
        boxes = np.array([b for b, v in zip(tr["boxes"], tr["visible"]) if v and b], np.float64) * sx
        c_tr = np.median(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1), 0)
        for b in range(n_src):
            fb = np.array([f[1:] for f in layout["faces"][f"source_{b + 1}"] if len(f) == 5], np.float64)
            c_src = np.median(np.stack([(fb[:, 0] + fb[:, 2]) / 2, (fb[:, 1] + fb[:, 3]) / 2], 1), 0)
            cost[a, b] = float(np.linalg.norm(c_tr - c_src))
    r_i, c_i = linear_sum_assignment(cost)
    visual_map = {int(a): int(b) for a, b in zip(r_i, c_i)}
    score = np.array([[si_sdr(o[:n], r[:n]) for r in refs] for o in outs])
    ra, ca = linear_sum_assignment(-score)
    audio_map = {int(a): int(b) for a, b in zip(ra, ca)}

    # ---- per-speaker metrics
    rows = []
    for a, sp in enumerate(speakers):
        b = visual_map.get(a)
        if b is None:
            rows.append({"speaker": sp["index"], "name": sp["name"], "source": None, "error": "no matching take"})
            continue
        ref, est = refs[b][:n], outs[a][:n]
        others = [refs[j][:n] for j in range(n_src) if j != b]
        lag, xcorr = best_lag(est, ref, int(MAX_LAG_S * SAMPLE_RATE))
        base = si_sdr(mix_ph[:n], ref)
        s0 = si_sdr(est, ref)
        est_al = shift(est, lag)
        s_al = si_sdr(est_al, ref)
        pb = projection_breakdown(est_al, ref, others, noise[:n] if noise is not None else None)
        tr = tracks["speakers"][str(sp["index"])]
        sync_own = lip_voice_sync(tr["mouth_open"], ref)
        sync_other = [lip_voice_sync(tr["mouth_open"], refs[j][:n])["peak_correlation"] for j in range(n_src) if j != b]
        rows.append({
            "speaker": sp["index"], "name": sp["name"], "source": b + 1, "source_file": meta["sources"][b]["file"],
            "face_distance_px": round(float(cost[a, b]), 1),
            "si_sdr": round(s0, 2), "si_sdr_mixture": round(base, 2), "si_sdri": round(s0 - base, 2),
            "lag_ms": round(lag * 1000 / SAMPLE_RATE, 2), "xcorr_peak": round(xcorr, 3),
            "si_sdr_lag_compensated": round(s_al, 2),
            "si_sdr_vs_each_source": [round(float(x), 2) for x in score[a]],
            "target_gain": round(pb["target_gain"], 3),
            "leakage_db": {f"source_{j + 1}": round(v, 2) for j, v in zip([j for j in range(n_src) if j != b], pb["interferer_leakage_db"])},
            "artifact_db": round(pb["artifact_db"], 2), "noise_db": round(pb["noise_db"], 2) if "noise_db" in pb else None,
            "preservation": preservation(est_al, ref),
            "lip_voice_sync_own_reference": sync_own, "lip_voice_sync_other_references_peak": sync_other,
            "output_seconds": round(len(outs[a]) / SAMPLE_RATE, 3)})
        log(f"{sp['name']} ← take {b + 1}: SI-SDR {s0:+.2f} dB (mixture {base:+.2f}, SI-SDRi {s0 - base:+.2f}), lag {lag} smp, "
            f"leakage {[round(v, 1) for v in pb['interferer_leakage_db']]} dB")

    res = {"experiment": meta["id"], "session": sid, "classification": meta["classification"],
           "evaluated": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "input_check": input_check,
           "mapping": {"method": "face position: Hungarian match of each track's median face centre to each take's face trajectory (canvas px)",
                       "visual": {speakers[a]["name"]: f"take {b + 1}" for a, b in visual_map.items()},
                       "audio_oracle": {speakers[a]["name"]: f"take {b + 1}" for a, b in audio_map.items()},
                       "agree": visual_map == audio_map, "face_distance_px": cost.round(1).tolist()},
           "rows": rows,
           "mean_si_sdri": round(float(np.mean([r["si_sdri"] for r in rows if "si_sdri" in r])), 2),
           "mean_si_sdr": round(float(np.mean([r["si_sdr"] for r in rows if "si_sdr" in r])), 2)}

    # ---- identity: how alike are the three voices, and what did PHANTOM's identity engine do?
    ident = sess.get("identity") or {}
    res["identity"] = identity_report(refs, sess, ident)

    # ---- timing and memory
    run = meta.get("run", {})
    res["performance"] = {"clip_seconds": meta["output"]["seconds"],
                          "wall_seconds_upload_to_ready": run.get("wall_seconds_upload_to_ready"),
                          "rtf_end_to_end": round(run["wall_seconds_upload_to_ready"] / meta["output"]["seconds"], 3) if run.get("wall_seconds_upload_to_ready") else None,
                          "stage_seconds": sess.get("timings_s"), "falcon_ms_per_speaker": sess.get("extraction", {}).get("inference_ms_per_speaker"),
                          "falcon_rtf_per_speaker": sess.get("extraction", {}).get("rtf_per_speaker"),
                          "falcon_device": sess.get("extraction", {}).get("device"),
                          "model_load_s": sess.get("extraction", {}).get("model_load_s"),
                          "server_rss_mb_before": run.get("server_rss_mb_before"), "server_rss_mb_peak": run.get("server_rss_mb_peak"),
                          "memory_note": run.get("rss_sampling")}
    res["sync"] = {"phantom_analysis": json.loads((sd / "analysis" / "sync.json").read_text()).get("summary"),
                   "note": "lag_ms per row = audio lag of PHANTOM's output vs the clean reference (cross-correlation, ±250 ms); "
                           "lip_voice_sync = mouth opening of the tracked face vs that take's clean speech envelope (positive = audio later)"}

    res["sync"]["composite_vs_original_take"] = composite_vs_original_sync(exp_dir, tracks, rows, refs, meta["output"]["seconds"])

    # ---- audio-only baseline (TIGER, oracle assignment)
    if run_baseline:
        res["baseline"] = tiger_baseline(mix_ph[:n], refs, n, exp_dir)
    write_audio(exp_dir, rows, outs, refs, mix_ph, n, speakers)
    res["evaluation_seconds"] = round(time.perf_counter() - t0, 1)
    (exp_dir / "evaluation").mkdir(exist_ok=True)
    (exp_dir / "evaluation" / "results.json").write_text(json.dumps(res, indent=1))
    meta["status"] = "evaluated"
    meta["evaluation"] = {"mean_si_sdri": res["mean_si_sdri"], "file": "evaluation/results.json"}
    (exp_dir / "experiment.json").write_text(json.dumps(meta, indent=1))
    return res


def identity_report(refs: list[np.ndarray], sess: dict, ident: dict) -> dict:
    """WeSpeaker on the CLEAN references (how alike the voices really are) + what the session's engine did."""
    from backend.identity.embedder import SpeakerEmbedder
    out = {}
    try:
        eng = SpeakerEmbedder.shared()
        embs = [eng.embed(r) for r in refs]
        e = np.stack([x / (np.linalg.norm(x) + 1e-9) for x in embs])
        out["clean_reference_similarity"] = (e @ e.T).round(4).tolist()
    except Exception as exc:  # optional model
        out["clean_reference_similarity"] = None
        out["clean_reference_error"] = str(exc)[:200]
    out["session_voiceprint_similarity"] = ident.get("voiceprint_similarity")
    out["state_counts"] = ident.get("state_counts")
    tl = ident.get("timeline") or []
    out["segments_where_another_voiceprint_scored_higher"] = sum(
        1 for t in tl for s in t if s.get("best") is not None and s.get("state") != "SILENT" and s["best"] != tl.index(t) + 1)
    out["tracks"] = len(sess["speakers"])
    out["tracklets_per_track"] = [len(s.get("tracklets", [])) for s in sess["speakers"]]
    out["tracking_merges"] = (sess.get("tracking") or {}).get("merges")
    out["reacquisitions"] = [s.get("reacquisitions") for s in sess["speakers"]]
    return out


def tiger_baseline(mix: np.ndarray, refs: list[np.ndarray], n: int, exp_dir: Path) -> dict:
    try:
        from backend.separation.tiger import TigerSeparator
        t = time.perf_counter()
        tiger = TigerSeparator.shared()
        est, _ = tiger.separate(mix)
        sec = time.perf_counter() - t
    except Exception as exc:
        return {"available": False, "error": str(exc)[:200]}
    d = exp_dir / "evaluation" / "audio" / "baseline_tiger"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ref in enumerate(refs):
        sc = [si_sdr(e[:n], ref[:n]) for e in est]
        j = int(np.argmax(sc))
        base = si_sdr(mix[:n], ref[:n])
        rows.append({"source": i + 1, "tiger_output": j + 1, "si_sdr": round(sc[j], 2), "si_sdr_mixture": round(base, 2),
                     "si_sdri": round(sc[j] - base, 2)})
    for j, e in enumerate(est):
        mio.write_wav(d / f"tiger_out{j + 1}.wav", _norm(e))
    return {"available": True, "model": "TIGER-speech tiny (audio only, always 2 outputs)", "device": tiger.device,
            "assignment": "ORACLE: each reference takes its best TIGER output (favourable to the baseline; two references may share one output)",
            "seconds": round(sec, 2), "rows": rows, "mean_si_sdri": round(float(np.mean([r["si_sdri"] for r in rows])), 2)}


def write_audio(exp_dir: Path, rows: list[dict], outs, refs, mix, n: int, speakers) -> None:
    """Per speaker: mixture · PHANTOM · ground truth · what PHANTOM got wrong, plus an A/B/C sequence."""
    d = exp_dir / "evaluation" / "audio"
    d.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(int(0.6 * SAMPLE_RATE), np.float32)
    for r, sp, est in zip(rows, speakers, outs):
        if not r.get("source"):
            continue
        ref = refs[r["source"] - 1][:n]
        e = est[:n]
        alpha = float(np.dot(e, ref) / (np.dot(ref, ref) + 1e-12))
        tag = f"speaker_{sp['index']:02d}"
        mio.write_wav(d / f"{tag}_1_mixture.wav", _norm(mix[:n]))
        mio.write_wav(d / f"{tag}_2_phantom.wav", _norm(e))
        mio.write_wav(d / f"{tag}_3_ground_truth.wav", _norm(ref))
        mio.write_wav(d / f"{tag}_4_error_leakage_plus_artifacts.wav", (e - alpha * ref) * (10 ** ((-24 - rms_db(e)) / 20)))
        mio.write_wav(d / f"{tag}_ABC_mixture_phantom_truth.wav", np.concatenate([_norm(mix[:n]), gap, _norm(e), gap, _norm(ref)]))
    mio.write_wav(d / "mixture.wav", _norm(mix[:n]))


if __name__ == "__main__":
    import sys
    r = evaluate(Path(sys.argv[1]), run_baseline="--no-baseline" not in sys.argv)
    print(json.dumps({k: r[k] for k in ("mapping", "mean_si_sdri", "mean_si_sdr", "identity", "performance")}, indent=1)[:4000])
