"""Benchmark runner for SYNTHETIC scenarios with exact references.

Association between an extracted speaker and a reference source is decided *visually*: the speaker's
face position at its first sighting is matched to the tile shown there (scenario ground truth). It is
never chosen by picking the best-scoring source, which would hide identity errors.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from backend.config import BENCH_DIR, BENCH_RESULTS_PATH, SAMPLE_RATE, VIDEO_FPS, ProcessingSettings
from backend.benchmarks.metrics import si_sdr, projection_breakdown, rms_db, clipped_fraction
from backend.media.io import read_wav
from backend.pipeline import create_session, process_session
from backend.storage import sessions as store


def visual_association(meta: dict, session_dir: Path, scenario: dict) -> dict[int, int]:
    tracks = json.loads((session_dir / "analysis" / "tracks.json").read_text())
    tile_w = scenario["tile_size"][0]
    pos = scenario["positions_x_per_frame"]
    mapping = {}
    for sp in meta["speakers"]:
        t = tracks["speakers"][str(sp["index"])]
        vis = np.array(t["visible"], bool)
        if not vis.any():
            continue
        k = int(np.flatnonzero(vis)[0])
        box = t["boxes"][k]
        cx = (box[0] + box[2]) / 2
        xs = pos[min(k, len(pos) - 1)]
        best = min((i for i, x in enumerate(xs) if x is not None), key=lambda i: abs(xs[i] + tile_w / 2 - cx))
        mapping[sp["index"]] = best
    return mapping


def segment_si_sdr(est, ref, t0, t1):
    a, b = int(t0 * SAMPLE_RATE), int(t1 * SAMPLE_RATE)
    return si_sdr(est[a:b], ref[a:b])


def evaluate(scenario_dir: Path, settings: ProcessingSettings | None = None, enhancement: bool = False) -> dict:
    scenario = json.loads((scenario_dir / "scenario.json").read_text())
    settings = settings or ProcessingSettings(max_speakers=max(1, len(scenario["speakers"])), enhancement=enhancement)
    meta = create_session(scenario_dir / "mixture.mp4", f"BENCH {scenario['scenario']['sid']}", settings,
                          classification="SYNTHETIC MIXTURE")
    t = time.perf_counter()
    if meta.get("status") != "ready":
        meta = process_session(meta["id"])
    wall = time.perf_counter() - t
    d = store.session_dir(meta["id"])
    mix, _ = read_wav(scenario_dir / "mixture.wav")
    srcs = [read_wav(scenario_dir / s["file"])[0] for s in scenario["speakers"]]
    noise = read_wav(scenario_dir / "sources" / "noise.wav")[0] if scenario.get("noise") else None
    mapping = visual_association(meta, d, scenario)
    rows = []
    for sp in meta["speakers"]:
        idx = sp["index"]
        est, _ = read_wav(d / "audio" / f"speaker_{idx:02d}.wav")
        src_i = mapping.get(idx)
        row = {"speaker": idx, "source": None if src_i is None else src_i + 1,
               "grid_speaker": None if src_i is None else scenario["speakers"][src_i]["grid_speaker"],
               "visible_fraction": sp["visible_fraction"], "tracklets": sp["tracklets"]}
        if src_i is not None:
            ref = srcs[src_i]
            others = [s for j, s in enumerate(srcs) if j != src_i]
            row["si_sdr"] = round(si_sdr(est, ref), 2)
            row["si_sdr_mixture"] = round(si_sdr(mix, ref), 2)
            row["si_sdri"] = round(row["si_sdr"] - row["si_sdr_mixture"], 2)
            pb = projection_breakdown(est, ref, others, noise)
            row["leakage_db"] = [round(v, 1) for v in pb["interferer_leakage_db"]]
            row["artifact_db"] = round(pb["artifact_db"], 1)
            if "noise_db" in pb:
                row["noise_db"] = round(pb["noise_db"], 1)
            row["si_sdr_vs_each_source"] = [round(si_sdr(est, s), 2) for s in srcs]
            enh = d / "audio" / "enhanced" / f"speaker_{idx:02d}.wav"
            if enh.is_file():
                e, _ = read_wav(enh)
                row["si_sdr_enhanced"] = round(si_sdr(e, ref), 2)
                pbe = projection_breakdown(e, ref, others, noise)
                row["leakage_db_enhanced"] = [round(v, 1) for v in pbe["interferer_leakage_db"]]
                if "noise_db" in pbe:
                    row["noise_db_enhanced"] = round(pbe["noise_db"], 1)
            sw = scenario["scenario"].get("swap")
            if sw:
                row["swap_pre_si_sdr"] = round(segment_si_sdr(est, ref, 0, sw[2]), 2)
                row["swap_post_si_sdr"] = round(segment_si_sdr(est, ref, sw[3], scenario["seconds"]), 2)
                row["swap_post_vs_each"] = [round(segment_si_sdr(est, s, sw[3], scenario["seconds"]), 2) for s in srcs]
            for name in ("occlude", "exit"):
                for (who, t0, t1) in scenario["scenario"].get(name, []):
                    if who == src_i:
                        row[f"{name}_window_si_sdr"] = round(segment_si_sdr(est, ref, t0, t1), 2)
                        row[f"{name}_outside_si_sdr"] = round(
                            si_sdr(np.concatenate([est[:int(t0 * SAMPLE_RATE)], est[int(t1 * SAMPLE_RATE):]]),
                                   np.concatenate([ref[:int(t0 * SAMPLE_RATE)], ref[int(t1 * SAMPLE_RATE):]])), 2)
        rows.append(row)
    detected = len(meta["speakers"])
    expected = len(scenario["speakers"])
    assoc_unique = len(set(v for v in mapping.values())) == len(mapping)
    result = {
        "scenario": scenario["scenario"]["sid"], "title": scenario["scenario"]["title"],
        "classification": "SYNTHETIC MIXTURE", "tests": scenario["scenario"]["test_ids"],
        "seconds": scenario["seconds"], "noise": scenario.get("noise"),
        "speakers_expected": expected, "speakers_detected": detected, "association_unique": assoc_unique,
        "session": meta["id"], "device": meta["extraction"]["device"],
        "wall_seconds": round(wall, 2), "timings_s": meta.get("timings_s"),
        "rtf_per_speaker": meta["extraction"]["rtf_per_speaker"],
        "identity_state_counts": (meta.get("identity") or {}).get("state_counts"),
        "voiceprint_similarity": (meta.get("identity") or {}).get("voiceprint_similarity"),
        "tracking_merges": meta["tracking"]["merges"], "faces_hist": meta["tracking"]["faces_detected_hist"],
        "rows": rows,
    }
    if rows and all("si_sdr" in r for r in rows):
        result["mean_si_sdri"] = round(float(np.mean([r["si_sdri"] for r in rows])), 2)
        result["mean_si_sdr"] = round(float(np.mean([r["si_sdr"] for r in rows])), 2)
    return result


def run_all(ids: list[str] | None = None, enhancement: bool = True) -> list[dict]:
    BENCH_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    out = []
    for sd in sorted(BENCH_DIR.glob("S*/scenario.json")):
        sid = sd.parent.name
        if ids and sid not in ids:
            continue
        r = evaluate(sd.parent, enhancement=enhancement)
        out.append(r)
        save_results([r])  # incremental: a crash later never loses finished scenarios
        print(json.dumps({k: r.get(k) for k in ("scenario", "speakers_detected", "mean_si_sdr", "mean_si_sdri",
                                                 "association_unique", "wall_seconds")}), flush=True)
    return out


def save_results(res: list[dict]) -> None:
    p = BENCH_RESULTS_PATH / "scenarios.json"
    existing = json.loads(p.read_text()) if p.exists() else {}
    for r in res:
        existing[r["scenario"]] = r
    p.write_text(json.dumps(dict(sorted(existing.items())), indent=1))


if __name__ == "__main__":
    import sys
    run_all(sys.argv[1:] or None)
