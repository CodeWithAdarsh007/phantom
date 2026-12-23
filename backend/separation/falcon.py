"""Falcon audio-visual target speaker extraction (pinned upstream code in backend/third_party/falcon).

One FalconRuntime (one copy of the weights) serves every target and every request; a lock serialises
GPU use. Offline clips are processed in causal chunks: each chunk is fed `context_seconds` of real
left context plus `chunk_seconds` of new audio, and only the new part is kept, joined with a 40 ms
crossfade. Clips no longer than chunk+context run as one pass, exactly like upstream infer_file.py.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

from backend.config import MODELS_DIR, SAMPLE_RATE, SAMPLES_PER_FRAME, VIDEO_FPS, ROOT
from backend.separation.base import Cancelled, ExtractionResult

_FALCON_DIR = ROOT / "backend" / "third_party" / "falcon"
if str(_FALCON_DIR) not in sys.path:
    sys.path.insert(0, str(_FALCON_DIR))

CHECKPOINT = MODELS_DIR / "falcon" / "falcon.pt"
FADE = 640  # 40 ms join crossfade between chunks


def _preprocess(crops: np.ndarray):
    import torch
    x = crops[:, 4:92, 4:92].astype(np.float32) / 255.0
    x = (x - 0.421) / 0.165
    return torch.from_numpy(np.ascontiguousarray(x))[None, None]


class FalconExtractor:
    name = "falcon"
    _instances: dict[str, "FalconExtractor"] = {}
    _guard = threading.Lock()

    def __init__(self, device: str = "auto"):
        from falcon_runtime import FalconRuntime  # vendored upstream module
        self.requested_device = device
        started = time.perf_counter()
        self.runtime = FalconRuntime("small", CHECKPOINT).load(device)
        self.load_seconds = time.perf_counter() - started
        self.device = self.runtime.device
        self.lock = self.runtime._lock

    @classmethod
    def shared(cls, device: str = "auto") -> "FalconExtractor":
        from backend.devices import requested
        device = requested(device)  # 'auto' honours PHANTOM_DEVICE
        with cls._guard:
            inst = cls._instances.get(device)
            if inst is None:
                inst = cls(device)
                cls._instances[device] = inst
            return inst

    @classmethod
    def loaded(cls) -> list["FalconExtractor"]:
        return list(cls._instances.values())

    @classmethod
    def unload_all(cls) -> None:
        with cls._guard:
            cls._instances.clear()
        try:
            import torch, gc
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def status(self) -> dict:
        s = self.runtime.status()
        s["load_seconds"] = round(self.load_seconds, 3)
        return s

    # ------------------------------------------------------------------ core
    def _run(self, audio: np.ndarray, crops: np.ndarray) -> np.ndarray:
        import torch
        rt = self.runtime
        with torch.inference_mode():
            wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0).to(rt.device)
            emb = rt.video_model(_preprocess(crops).to(rt.device))
            out = rt.audio_model(wav, emb)[0, 0].float().cpu().numpy()
        if out.shape[0] != audio.shape[0] or not np.isfinite(out).all():
            raise RuntimeError("Falcon produced invalid output; nothing was written.")
        return out

    def _release_cache(self) -> None:
        """Long chunks make the MPS allocator reserve ~6 GB (Falcon's own tensors are 47 MB). Releasing it
        after each extraction costs nothing measurable and returns the memory to the system."""
        if str(self.device).startswith("mps"):
            import torch
            torch.mps.empty_cache()

    def window(self, audio: np.ndarray, crops: np.ndarray) -> np.ndarray:
        """Single 2 s live window through the upstream runtime (validated shapes)."""
        return self.runtime.infer(np.asarray(audio, np.float32), np.asarray(crops, np.uint8))

    def window_batch(self, audio: np.ndarray, crops_list: list[np.ndarray]) -> list[np.ndarray]:
        """Several targets for the same 2 s window in one batched forward pass."""
        import torch
        rt = self.runtime
        with self.lock, torch.inference_mode():
            wav = torch.from_numpy(np.ascontiguousarray(audio, np.float32))[None].repeat(len(crops_list), 1).to(rt.device)
            mouth = torch.cat([_preprocess(c) for c in crops_list], 0).to(rt.device)
            out = rt.audio_model(wav, rt.video_model(mouth))[:, 0].float().cpu().numpy()
        return [o for o in out]

    def extract(self, mixture: np.ndarray, crops: np.ndarray, chunk_seconds: float = 8.0,
                context_seconds: float = 4.0, progress=None, cancel=None, label: str = "") -> ExtractionResult:
        """mixture: float32 16 kHz mono. crops: (K, 96, 96) uint8, slot k <-> samples [640k, 640k+640)."""
        n = mixture.shape[0]
        k = crops.shape[0]
        need = int(np.ceil(n / SAMPLES_PER_FRAME))
        if k < need:
            crops = np.concatenate([crops, np.repeat(crops[-1:], need - k, 0)], 0)
        crops = crops[:need]
        padded = np.zeros(need * SAMPLES_PER_FRAME, np.float32)
        padded[:n] = mixture
        chunk = max(1, int(round(chunk_seconds * VIDEO_FPS)))
        ctx = max(0, int(round(context_seconds * VIDEO_FPS)))
        windows: list[dict] = []
        out = np.zeros_like(padded)
        started = time.perf_counter()
        with self.lock:
            if need <= chunk + ctx:
                if cancel and cancel():
                    raise Cancelled()
                out = self._run(padded, crops)
                windows.append({"input": [0, padded.size], "kept": [0, padded.size]})
                if progress:
                    progress(1.0, f"{label} extracted (single pass)")
            else:
                starts = list(range(0, need, chunk))
                for ci, s in enumerate(starts):
                    if cancel and cancel():
                        raise Cancelled()
                    e = min(need, s + chunk)
                    i0 = max(0, s - ctx)
                    a0, a1 = i0 * SAMPLES_PER_FRAME, e * SAMPLES_PER_FRAME
                    pred = self._run(padded[a0:a1], crops[i0:e])
                    ks = s * SAMPLES_PER_FRAME
                    if ci == 0:
                        out[a0:a1] = pred
                    else:
                        fade_start = ks - FADE
                        new = pred[fade_start - a0:]
                        ramp = np.linspace(0, 1, FADE, dtype=np.float32)
                        out[fade_start:ks] = out[fade_start:ks] * (1 - ramp) + new[:FADE] * ramp
                        out[ks:a1] = new[FADE:]
                    windows.append({"input": [a0, a1], "kept": [ks, a1]})
                    if progress:
                        progress((ci + 1) / len(starts), f"{label} chunk {ci + 1}/{len(starts)}")
        self._release_cache()
        return ExtractionResult(audio=out[:n].astype(np.float32), backend="falcon", windows=windows,
                                inference_ms=(time.perf_counter() - started) * 1000, device=self.device)
