"""Inference-device selection shared by every PyTorch model in PHANTOM.

    auto  → CUDA if this PyTorch build can use an NVIDIA GPU, else Apple MPS, else CPU
    cuda / mps / cpu → exactly that device; loading fails loudly if it is unavailable

Models load through `backend/third_party/falcon/falcon_runtime.pick_device` (upstream code); `_pick` below
mirrors it for diagnostics without importing the model code. This module adds the `PHANTOM_DEVICE` environment override and a report for diagnostics.
Availability is not proof that a model runs: each model warms up on its device when it loads, and in
`auto` mode a failed warm-up falls back to the CPU (see `FalconRuntime.load`). The device a model really
uses is reported by the Model Stack page and `/api/models`.

ONNX Runtime (WeSpeaker), OpenCV DNN (YuNet), MediaPipe and faster-whisper always run on the CPU.
"""
from __future__ import annotations

import os

VALID = ("auto", "cuda", "mps", "cpu")


def requested(device: str | None = "auto") -> str:
    """The device to ask for: an explicit choice wins; 'auto' defers to PHANTOM_DEVICE, then to auto."""
    device = (device or "auto").strip().lower()
    if device not in VALID:
        raise ValueError(f"device must be one of {', '.join(VALID)}; got {device!r}")
    if device != "auto":
        return device
    env = os.environ.get("PHANTOM_DEVICE", "auto").strip().lower() or "auto"
    if env not in VALID:
        raise ValueError(f"PHANTOM_DEVICE must be one of {', '.join(VALID)}; got {env!r}")
    return env


def report() -> dict:
    """What this PyTorch build can see. No device names that could identify a person or machine."""
    import torch
    cuda = torch.cuda.is_available()
    mps_built = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built())
    mps = bool(mps_built and torch.backends.mps.is_available())
    out = {
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": cuda,
        "cuda_devices": torch.cuda.device_count() if cuda else 0,
        "cuda_gpu": torch.cuda.get_device_name(0) if cuda else None,
        "mps_built": mps_built,
        "mps_available": mps,
        "phantom_device_env": os.environ.get("PHANTOM_DEVICE") or None,
    }
    try:
        out["auto_choice"] = _pick(requested("auto"))
    except Exception as exc:  # noqa: BLE001
        out["auto_choice"] = None
        out["error"] = str(exc)
    return out


def _pick(req: str) -> str:
    """Same order and errors as falcon_runtime.pick_device."""
    import torch
    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if req == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable in this Python process")
    if req == "mps" and not mps:
        raise RuntimeError("Apple MPS is unavailable in this Python process")
    if req == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    return req
