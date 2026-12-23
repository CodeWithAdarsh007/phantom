"""TIGER-speech tiny: audio-only two-speaker separation baseline (no faces).

It cannot know which output belongs to which visible person, and always returns exactly two
sources. In the Benchmark Arena each reference speaker is paired with its best TIGER output —
an oracle assignment that flatters the baseline, and is labelled as such.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np

from backend.config import MODELS_DIR, ROOT

WEIGHTS = MODELS_DIR / "tiger_tiny" / "model.safetensors"
CONFIG = MODELS_DIR / "tiger_tiny" / "config.json"


class TigerSeparator:
    _inst = None
    _lock = threading.Lock()

    def __init__(self, device: str = "auto"):
        import torch
        from safetensors.torch import load_file
        from backend.third_party.tiger.tiger import TIGER
        cfg = json.loads(CONFIG.read_text())
        t = time.perf_counter()
        self.model = TIGER(**cfg)
        state = load_file(str(WEIGHTS))
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        from backend.devices import requested
        device = requested(device)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        try:
            self.model.to(device)
            self._run(np.zeros(16000, np.float32))
        except Exception:
            self.device = "cpu"
            self.model.to("cpu")
        self.load_seconds = time.perf_counter() - t
        self.params = sum(p.numel() for p in self.model.parameters())

    @classmethod
    def shared(cls) -> "TigerSeparator":
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._inst is not None

    def _run(self, x: np.ndarray) -> np.ndarray:
        import torch
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None, None].to(self.device)
            y = self.model(t)
        return y[0].float().cpu().numpy()

    def separate(self, mixture: np.ndarray, chunk_s: float = 10.0) -> tuple[list[np.ndarray], float]:
        """Returns ([source_a, source_b], seconds). Long inputs are split into chunks; output
        permutation is aligned across chunk borders by correlation on a 1 s overlap."""
        started = time.perf_counter()
        n = len(mixture)
        sr = 16000
        L = int(chunk_s * sr)
        ov = sr
        if n <= L:
            y = self._run(mixture)
            outs = [y[0][:n], y[1][:n]]
        else:
            outs = [np.zeros(n, np.float32), np.zeros(n, np.float32)]
            s = 0
            prev = None
            while s < n:
                a = max(0, s - ov)
                e = min(n, s + L)
                y = self._run(mixture[a:e])
                if prev is not None:
                    o0 = outs[0][a:s]
                    c_same = abs(np.dot(o0, y[0][: s - a])) + abs(np.dot(outs[1][a:s], y[1][: s - a]))
                    c_swap = abs(np.dot(o0, y[1][: s - a])) + abs(np.dot(outs[1][a:s], y[0][: s - a]))
                    if c_swap > c_same:
                        y = y[::-1]
                    ramp = np.linspace(0, 1, s - a, dtype=np.float32)
                    for k in range(2):
                        outs[k][a:s] = outs[k][a:s] * (1 - ramp) + y[k][: s - a] * ramp
                for k in range(2):
                    outs[k][s:e] = y[k][s - a:]
                prev = y
                s = e
        return outs, time.perf_counter() - started
