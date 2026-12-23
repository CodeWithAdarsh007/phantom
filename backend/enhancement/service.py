"""DeepFilterNet3 speech enhancement via the official `deep-filter` v0.5.6 release binary.

The binary embeds the DeepFilterNet3 model (tract inference, CPU). It is called with an argument
list (no shell) on temporary WAV files; it makes no network calls (links only libSystem/libiconv).
DFN3 is a 48 kHz model: 16 kHz audio is upsampled for it and downsampled back, and the STFT/
lookahead delay is compensated (-D) so the result stays sample-aligned with the input.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from backend.config import MODELS_DIR, SAMPLE_RATE

BINARY = MODELS_DIR / "deepfilternet3" / "deep-filter"
BINARY_SHA256 = "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081"


def available() -> bool:
    return BINARY.is_file()


def enhance(audio: np.ndarray, rate: int = SAMPLE_RATE, atten_lim_db: float = 100.0,
            post_filter: bool = False) -> tuple[np.ndarray, float]:
    """Returns (enhanced audio at `rate`, wall-clock seconds)."""
    import soundfile as sf
    if not available():
        raise FileNotFoundError("DeepFilterNet3 binary not installed (python scripts/setup.py --all downloads it on macOS arm64).")
    started = time.perf_counter()
    x48 = resample_poly(np.asarray(audio, np.float64), 3, 1).astype(np.float32) if rate == 16000 else audio
    with tempfile.TemporaryDirectory(prefix="phantom-dfn-") as tmp:
        src = Path(tmp) / "in.wav"
        out_dir = Path(tmp) / "out"
        sf.write(str(src), np.clip(x48, -1, 1), 48000, subtype="PCM_16")
        cmd = [str(BINARY), "-D", "-a", f"{atten_lim_db:g}", "-o", str(out_dir), str(src)]
        if post_filter:
            cmd.insert(1, "--pf")
        proc = subprocess.run(cmd, capture_output=True, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError("deep-filter failed: " + proc.stderr.decode(errors="replace")[-300:])
        y, r = sf.read(str(out_dir / "in.wav"), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y16 = resample_poly(y.astype(np.float64), 1, 3).astype(np.float32) if rate == 16000 else y
    n = len(audio)
    if len(y16) < n:
        y16 = np.pad(y16, (0, n - len(y16)))
    return y16[:n], time.perf_counter() - started


def enhance_session(session_dir: Path, speaker_indices: list[int], atten_lim_db: float = 100.0) -> dict:
    from backend.media.io import read_wav, write_wav
    out = session_dir / "audio" / "enhanced"
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    for idx in speaker_indices:
        x, _ = read_wav(session_dir / "audio" / f"speaker_{idx:02d}.wav")
        y, secs = enhance(x, atten_lim_db=atten_lim_db)
        write_wav(out / f"speaker_{idx:02d}.wav", y)
        timings[str(idx)] = round(secs, 3)
    x, _ = read_wav(session_dir / "audio" / "original_mix.wav")
    y, secs = enhance(x, atten_lim_db=atten_lim_db)
    write_wav(out / "original_mix.wav", y)
    timings["original"] = round(secs, 3)
    info = {"available": True, "model": "DeepFilterNet3 (deep-filter 0.5.6)", "atten_lim_db": atten_lim_db,
            "order": "after extraction (per speaker); original mix also enhanced for A/B",
            "seconds": timings}
    (out / "enhancement.json").write_text(json.dumps(info, indent=1))
    return info
