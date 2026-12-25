"""EP.006 ASR study: export identical GRID inputs for every speech recogniser.

For each scenario and each of its first two speakers, writes WAVs of the same GRID sentence spans as
  clean        the speaker's own source (no other voice)
  raw          the microphone mixture (every voice)
  FAST/STABLE/QUALITY   PHANTOM's extracted stream for that speaker (SELECTED mode, real Falcon inference)
plus manifest.json with the reference words (from GRID file names). ECHO's scripts/asr_bench.py transcribes
them with each backend. SYNTHETIC mixtures (GRID, CC BY 4.0); nothing here is a recording of a participant.

    .venv/bin/python -m backend.benchmarks.ep006_asr_export [outdir] [--clips N]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.benchmarks.ep006_fusion import BENCH_DIR, grid_segments
from backend.benchmarks.ep006_live import run as live_run
from backend.config import SAMPLE_RATE
from backend.media.io import read_wav

PRESETS = {"FAST": (250, 80, 2), "STABLE": (500, 80, 2), "QUALITY": (500, 80, 4)}


def big_runs(device: str = "auto") -> dict:
    """Falcon-Big (JusperLee/Falcon-Big, Apache-2.0) in the same live engine: the engine's extractor is swapped
    after start, nothing in the shared engine changes. Weights: models/falcon/falcon-big.pt."""
    from backend.config import MODELS_DIR
    from backend.separation.falcon import FalconExtractor
    from falcon_runtime import FalconRuntime
    big = FalconExtractor.__new__(FalconExtractor)
    t0 = __import__("time").perf_counter()
    big.runtime = FalconRuntime("big", MODELS_DIR / "falcon" / "falcon-big.pt").load(device)
    big.requested_device, big.device, big.lock = device, big.runtime.device, big.runtime._lock
    big.load_seconds = __import__("time").perf_counter() - t0

    def make(hop, guard, ctx):
        def fn(scen, i):
            def swap(eng):
                eng.fx = big
                return None
            r = live_run(scen, hop, guard, context_s=ctx, schedule=[(0.3, i)], return_audio=True, on_engine=swap)
            print(json.dumps({"scenario": scen, "source": i + 1, "preset": f"BIG {hop}/{guard} {ctx}s",
                              "falcon_ms": r["measured"]["falcon_ms_median"], "skipped": r["measured"]["skipped_windows"]}), flush=True)
            return r["_out"], {"model": "falcon-big", "hop_ms": hop, "guard_ms": guard, "context_s": ctx,
                               "falcon_ms_median": r["measured"]["falcon_ms_median"], "skipped_windows": r["measured"]["skipped_windows"]}
        return fn
    return {"BIG_STABLE": make(500, 80, 2), "BIG_QUALITY": make(500, 80, 4)}


def export(out: Path, scenarios=("S02_two_speakers", "S05_similar_voices", "S09_cafe"), clips: int = 5,
           warmup_s: float = 3.0, presets=PRESETS, extra_runs: dict | None = None) -> dict:
    """extra_runs: {name: callable(scenario, source_index) -> output stream} for additional extractors."""
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for scen in scenarios:
        sd = BENCH_DIR / scen
        sc = json.loads((sd / "scenario.json").read_text())
        mix, _ = read_wav(sd / "mixture.wav")
        srcs = [read_wav(sd / s["file"])[0] for s in sc["speakers"]]
        for i, spk in enumerate(sc["speakers"][:2]):
            segs = [s for s in grid_segments(spk["grid_speaker"], 3 * i, len(mix))
                    if s[0] >= warmup_s * SAMPLE_RATE and s[1] - s[0] >= 2 * SAMPLE_RATE][:clips]
            streams = {"clean": srcs[i], "raw": mix}
            info = {}
            for pname, (hop, guard, ctx) in presets.items():
                r = live_run(scen, hop, guard, context_s=ctx, schedule=[(0.3, i)], return_audio=True)
                streams[pname] = r["_out"]
                info[pname] = {"hop_ms": hop, "guard_ms": guard, "context_s": ctx, "si_sdri_db": r.get("mean_si_sdri")}
                print(json.dumps({"scenario": scen, "source": i + 1, "preset": pname, "si_sdri": r.get("mean_si_sdri")}), flush=True)
            for name, fn in (extra_runs or {}).items():
                streams[name], info[name] = fn(scen, i)
            for a, b, words, clip in segs:
                rec = {"scenario": scen, "source": i + 1, "grid_speaker": spk["grid_speaker"], "clip": clip,
                       "reference": " ".join(words), "files": {}}
                for name, sig in streams.items():
                    f = out / f"{scen}_s{i + 1}_{clip}_{name}.wav"
                    sf.write(f, np.asarray(sig[a:b], np.float32), SAMPLE_RATE, subtype="FLOAT")
                    rec["files"][name] = f.name
                items.append(rec)
            items[-1].setdefault("_presets", info)
    man = {"classification": "SYNTHETIC MIXTURES (GRID, CC BY 4.0); references from GRID file names",
           "conditions": ["clean", "raw", *presets, *(extra_runs or {})], "items": items}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


if __name__ == "__main__":
    argv = sys.argv[1:]
    n = 5
    if "--clips" in argv:
        k = argv.index("--clips")
        n = int(argv[k + 1])
        del argv[k:k + 2]
    presets = PRESETS
    if "--presets" in argv:
        k = argv.index("--presets")
        presets = {p: PRESETS[p] for p in argv[k + 1].split(",") if p}
        del argv[k:k + 2]
    extra = None
    if "--big" in argv:
        argv.remove("--big")
        extra = big_runs()
    args = argv
    dest = Path(args[0]) if args else Path("data/ep006/asr_grid")
    m = export(dest, clips=n, presets=presets, extra_runs=extra)
    print(f"{len(m['items'])} spans x {len(m['conditions'])} conditions -> {dest}")
