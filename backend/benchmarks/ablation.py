"""Sync tolerance + visual-cue ablation on SYNTHETIC scenarios, using the exact mouth crops PHANTOM
extracted for each speaker (from the processed benchmark sessions).

Sync tolerance: the crop sequence is shifted against the audio by k slots (k × 40 ms), which is what
an uncorrected A/V offset does to Falcon's input. Positive = video late.
Ablation: correct crops vs a single static crop (no lip motion), another speaker's crops (wrong face),
and a flat grey crop (no visual information). Same audio, same weights, same chunking.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from backend.benchmarks.metrics import si_sdr
from backend.config import BENCH_DIR, BENCH_RESULTS_PATH
from backend.media.io import read_wav
from backend.storage import sessions as store

OFFSETS_MS = [-400, -200, -120, -80, -40, 0, 40, 80, 120, 200, 400]


def _load(sid: str):
    res = json.loads((BENCH_RESULTS_PATH / "scenarios.json").read_text())[sid]
    sc = json.loads((BENCH_DIR / sid / "scenario.json").read_text())
    d = store.session_dir(res["session"])
    mix, _ = read_wav(BENCH_DIR / sid / "mixture.wav")
    srcs = [read_wav(BENCH_DIR / sid / s["file"])[0] for s in sc["speakers"]]
    crops = {r["speaker"]: np.load(d / "analysis" / "crops" / f"speaker_{r['speaker']:02d}.npy") for r in res["rows"]}
    mapping = {r["speaker"]: r["source"] - 1 for r in res["rows"] if r.get("source")}
    return mix, srcs, crops, mapping


def shift(c: np.ndarray, k: int) -> np.ndarray:
    """Video late by k slots: slot i shows the crop of slot i-k (edges held)."""
    idx = np.clip(np.arange(len(c)) - k, 0, len(c) - 1)
    return c[idx]


def run(scenarios=("S02_two_speakers", "S03_three_speakers")) -> dict:
    from backend.separation.falcon import FalconExtractor
    fx = FalconExtractor.shared("auto")
    out = {"classification": "SYNTHETIC MIXTURE", "device": fx.device, "sync": {}, "ablation": {}}
    for sid in scenarios:
        mix, srcs, crops, mapping = _load(sid)
        base = {s: si_sdr(mix, srcs[i]) for s, i in mapping.items()}
        sync_rows = []
        for off in OFFSETS_MS:
            k = int(round(off / 40))
            vals = []
            for spk, i in mapping.items():
                y = fx.extract(mix, shift(crops[spk], k)).audio
                vals.append(round(si_sdr(y, srcs[i]) - base[spk], 2))
            sync_rows.append({"offset_ms": off, "si_sdri_per_speaker": vals, "mean_si_sdri": round(float(np.mean(vals)), 2)})
            print(sid, "sync", off, vals, flush=True)
        out["sync"][sid] = sync_rows
        abl = {}
        spks = list(mapping)
        for name in ("correct", "static", "wrong_face", "blank"):
            vals = []
            for j, spk in enumerate(spks):
                c = crops[spk]
                if name == "static":
                    c = np.repeat(c[len(c) // 2][None], len(c), axis=0)
                elif name == "wrong_face":
                    c = crops[spks[(j + 1) % len(spks)]]
                elif name == "blank":
                    c = np.full_like(c, 107)  # ≈ the normalisation mean (0.421 × 255)
                y = fx.extract(mix, c).audio
                vals.append(round(si_sdr(y, srcs[mapping[spk]]) - base[spk], 2))
            abl[name] = {"si_sdri_per_speaker": vals, "mean_si_sdri": round(float(np.mean(vals)), 2)}
            print(sid, "ablation", name, vals, flush=True)
        out["ablation"][sid] = abl
    return out


NOTES = {"correct": "PHANTOM's own mouth crops (reference)", "static": "one mid-clip crop repeated: face present, no lip motion",
         "wrong_face": "the next speaker's crops: tests that the visual cue really steers extraction",
         "blank": "flat grey crop: no visual information at all"}


if __name__ == "__main__":
    scen = tuple(sys.argv[1:]) or ("S02_two_speakers", "S03_three_speakers")
    r = run(scen)
    main = "S03_three_speakers" if "S03_three_speakers" in r["sync"] else scen[0]
    (BENCH_RESULTS_PATH / "sync_tolerance.json").write_text(json.dumps({
        "classification": r["classification"], "device": r["device"], "scenario": main, "rows": r["sync"][main],
        "note": "Mouth-crop sequence shifted against the audio in 40 ms steps (positive = video late). "
                "Measured on SYNTHETIC mixtures; PHANTOM corrects container offsets automatically and offers a manual offset.",
        "scenarios": r["sync"]}, indent=1))
    (BENCH_RESULTS_PATH / "ablation.json").write_text(json.dumps({
        "classification": r["classification"], "device": r["device"], "scenario": main,
        "rows": [{"config": k, "mean_si_sdri": v["mean_si_sdri"], "per_speaker": v["si_sdri_per_speaker"], "note": NOTES[k]}
                 for k, v in r["ablation"][main].items()],
        "scenarios": r["ablation"]}, indent=1))
