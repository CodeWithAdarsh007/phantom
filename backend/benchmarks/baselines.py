"""Audio-only baseline (TIGER-speech tiny, 2-speaker) vs PHANTOM on the same SYNTHETIC mixtures.

TIGER has no notion of *which* face a voice belongs to, so each reference is matched to its best TIGER
output (oracle assignment). That is the most favourable possible reading of an audio-only model and is
labelled as such. PHANTOM's numbers come from scenarios.json, where association is visual.
TIGER tiny always returns exactly two sources; with three speakers, at most two can be served.
"""
from __future__ import annotations

import json
import time

import numpy as np

from backend.benchmarks.metrics import si_sdr
from backend.config import BENCH_DIR, BENCH_RESULTS_PATH, SAMPLE_RATE
from backend.media.io import read_wav, write_wav

SAVE_AUDIO = {"S02_two_speakers", "S03_three_speakers"}


def run(ids: list[str] | None = None) -> dict:
    from backend.separation.tiger import TigerSeparator
    phantom = json.loads((BENCH_RESULTS_PATH / "scenarios.json").read_text()) if (BENCH_RESULTS_PATH / "scenarios.json").exists() else {}
    t = time.perf_counter()
    tiger = TigerSeparator.shared()
    load_s = time.perf_counter() - t
    out = {"model": "TIGER-speech tiny (JusperLee/TIGER-speech, 2 sources)", "device": tiger.device,
           "load_seconds": round(load_s, 2), "assignment": "ORACLE (best output per reference) — favourable to the baseline",
           "classification": "SYNTHETIC MIXTURE", "scenarios": {}}
    audio_dir = BENCH_RESULTS_PATH / "audio"
    for sd in sorted(BENCH_DIR.glob("S*/scenario.json")):
        sid = sd.parent.name
        if ids and sid not in ids:
            continue
        sc = json.loads(sd.read_text())
        mix, _ = read_wav(sd.parent / "mixture.wav")
        srcs = [read_wav(sd.parent / s["file"])[0] for s in sc["speakers"]]
        t = time.perf_counter()
        est, _ = tiger.separate(mix)
        sec = time.perf_counter() - t
        rows = []
        used = set()
        for i, ref in enumerate(srcs):
            scores = [si_sdr(e, ref) for e in est]
            j = int(np.argmax(scores))
            base = si_sdr(mix, ref)
            rows.append({"source": i + 1, "grid_speaker": sc["speakers"][i]["grid_speaker"], "tiger_output": j + 1,
                         "output_shared_with_other_reference": j in used,
                         "si_sdr": round(scores[j], 2), "si_sdr_mixture": round(base, 2), "si_sdri": round(scores[j] - base, 2),
                         "file": f"{sid}/tiger_out{j + 1}.wav" if sid in SAVE_AUDIO else None})
            used.add(j)
        ph = phantom.get(sid, {})
        ph_rows = {r["source"]: r for r in ph.get("rows", []) if r.get("source")}
        for r in rows:
            p = ph_rows.get(r["source"])
            r["phantom_si_sdri"] = p.get("si_sdri") if p else None
        out["scenarios"][sid] = {"title": sc["scenario"]["title"], "speakers": len(srcs), "seconds": sc["seconds"],
                                 "tiger_seconds": round(sec, 2), "tiger_rtf": round(sec / sc["seconds"], 3), "rows": rows,
                                 "tiger_mean_si_sdri": round(float(np.mean([r["si_sdri"] for r in rows])), 2),
                                 "phantom_mean_si_sdri": ph.get("mean_si_sdri")}
        if sid in SAVE_AUDIO:
            d = audio_dir / sid
            d.mkdir(parents=True, exist_ok=True)
            for j, e in enumerate(est):
                write_wav(d / f"tiger_out{j + 1}.wav", e / max(1e-6, float(np.max(np.abs(e)))) * 0.9)
        print(sid, out["scenarios"][sid]["tiger_mean_si_sdri"], out["scenarios"][sid]["phantom_mean_si_sdri"], flush=True)
    return out


if __name__ == "__main__":
    import sys
    res = run(sys.argv[1:] or None)
    (BENCH_RESULTS_PATH / "baselines.json").write_text(json.dumps(res, indent=1))
