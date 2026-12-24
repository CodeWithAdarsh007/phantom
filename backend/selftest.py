"""Quick offline self-test: required models verified, Falcon runs one real window, ffmpeg present,
and on Linux the EGL/GLES libraries MediaPipe needs for face tracking can be loaded.

python -m backend.selftest   (exit code 0 = ready). No network access.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time

import numpy as np

from backend import config


def main() -> int:
    ok = True
    spec = json.loads((config.ROOT / "configs" / "model_checksums.json").read_text())["models"]
    for name, m in spec.items():
        p = config.MODELS_DIR / m["file"]
        good = p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == m["sha256"]
        print(f"[{'ok' if good else ('--' if not m['required'] else 'XX')}] model {name}{'' if m['required'] else ' (optional)'}")
        ok &= good or not m["required"]
    for tool in ("ffmpeg", "ffprobe"):
        have = shutil.which(tool) is not None
        print(f"[{'ok' if have else 'XX'}] {tool}")
        ok &= have
    from backend.compat import linux_gl_problems, linux_gl_status
    for soname, state in linux_gl_status().items():  # Linux only; empty elsewhere
        print(f"[{'ok' if state == 'ok' else 'XX'}] {soname} (MediaPipe face tracking)")
    for problem in linux_gl_problems():
        print(f"     {problem}")
        ok = False
    if not ok:
        return 1
    from backend.separation.falcon import FalconExtractor
    t = time.perf_counter()
    fx = FalconExtractor.shared("auto")
    load = time.perf_counter() - t
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(32000) * 0.05).astype(np.float32)
    crops = rng.integers(0, 255, (50, 96, 96), dtype=np.uint8)
    fx.window(audio, crops)  # warm-up
    t = time.perf_counter()
    y = fx.window(audio, crops)
    ms = (time.perf_counter() - t) * 1000
    good = y.shape[-1] == 32000 and np.isfinite(y).all()
    print(f"[{'ok' if good else 'XX'}] Falcon on {fx.device.upper()}: load {load:.2f} s, one 2 s window {ms:.0f} ms (synthetic input)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
