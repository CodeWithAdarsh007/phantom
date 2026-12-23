"""Machine-readable model registry.

Static facts (repository, revision, licence, role) live in REGISTRY_SPEC. Everything measurable —
file size, SHA-256, parameter count — is computed from the files on disk by `build()` and written
to configs/model_registry.json. Runtime state (loaded, device) and measured latency/memory are
merged in at request time from the live process and artifacts/benchmarks/*.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from backend.config import BENCH_RESULTS_PATH, MODELS_DIR, REGISTRY_PATH

REGISTRY_SPEC = [
    {
        "id": "falcon", "name": "Falcon (AVTSE)", "version": "paper checkpoint, epoch 714",
        "repository": "https://github.com/JusperLee/Falcon", "code_revision": "398f92215b13476e5a11c9dd583dd6f8b32483b5",
        "checkpoint_url": "https://huggingface.co/JusperLee/Falcon/resolve/e50af93425c65dfabf15a7f6ea62991c5b632838/falcon.pt",
        "revision": "e50af93425c65dfabf15a7f6ea62991c5b632838", "files": ["falcon/falcon.pt"],
        "license": "Apache-2.0 (code and weights, per repository and model card)",
        "required": True, "role": "Audio-visual target speaker extraction: one pass per visible speaker, conditioned on that speaker's mouth crops.",
        "devices": ["mps", "cpu", "cuda (untested here)"],
        "limitations": ["Trained on LRS-style aligned crops; PHANTOM uses Studio-style geometric crops.",
                        "Needs the target's mouth visible; quality drops when the face is lost (crop is held).",
                        "Windowed inference, not a stateful streaming model."],
    },
    {
        "id": "face_landmarker", "name": "MediaPipe Face Landmarker", "version": "float16 v1 (tasks-vision 1.0.1 bundle)",
        "repository": "https://github.com/google-ai-edge/mediapipe",
        "checkpoint_url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "revision": "float16/1", "files": ["mediapipe/face_landmarker.task"], "license": "Apache-2.0",
        "required": True, "role": "478 facial landmarks per face: mouth corners, lips, face width, head pose for the mouth crop and overlays.",
        "devices": ["cpu (XNNPACK)"], "limitations": ["Its own BlazeFace short-range detector misses small faces; PHANTOM detects faces with YuNet first."],
    },
    {
        "id": "yunet", "name": "YuNet face detector", "version": "2023mar",
        "repository": "https://github.com/opencv/opencv_zoo", "revision": "48b10fa505aeb51fbd127fc60a5c660040e823b7",
        "checkpoint_url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "files": ["yunet/face_detection_yunet_2023mar.onnx"], "license": "MIT",
        "required": True, "role": "Full-frame multi-face detection, so several small faces in a wide laptop shot are all found.",
        "devices": ["cpu (OpenCV DNN)"], "limitations": ["Detection only; identity comes from the tracker, not from YuNet."],
    },
    {
        "id": "wespeaker", "name": "WeSpeaker ResNet34-LM", "version": "voxceleb_resnet34_LM (ONNX)",
        "repository": "https://github.com/wenet-e2e/wespeaker",
        "checkpoint_url": "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
        "revision": "f0c48c298fd835726c27956a5d617bad7115627e", "files": ["wespeaker_resnet34_lm/voxceleb_resnet34_LM.onnx"],
        "license": "CC-BY-4.0 (model card); trained on VoxCeleb2 dev",
        "required": False, "role": "Session-local voiceprints; verifies each extracted track segment by segment and flags MISMATCH / UNCERTAIN.",
        "devices": ["cpu (onnxruntime)"], "limitations": ["Verifies identity; cannot extract a voice.", "English-dominant training data."],
    },
    {
        "id": "deepfilternet3", "name": "DeepFilterNet3", "version": "deep-filter 0.5.6 (model embedded in binary)",
        "repository": "https://github.com/Rikorose/DeepFilterNet",
        "checkpoint_url": "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-aarch64-apple-darwin",
        "revision": "v0.5.6", "files": ["deepfilternet3/deep-filter"], "license": "MIT OR Apache-2.0",
        "required": False, "role": "Optional residual-noise suppression after extraction (A/B toggle).",
        "devices": ["cpu (tract)"], "limitations": ["Size shown is the whole executable incl. the embedded model.",
                                                     "Does not remove other voices; can dull speech."],
        "params_note": "embedded in the binary; not counted",
    },
    {
        "id": "tiger_tiny", "name": "TIGER-speech tiny", "version": "JusperLee/TIGER-speech-tiny",
        "repository": "https://github.com/JusperLee/TIGER",
        "checkpoint_url": "https://huggingface.co/JusperLee/TIGER-speech-tiny/resolve/63c431b0639a6cbe8b923a99ab2e809ee610ad33/model.safetensors",
        "revision": "63c431b0639a6cbe8b923a99ab2e809ee610ad33", "files": ["tiger_tiny/model.safetensors"], "license": "Apache-2.0",
        "required": False, "role": "Audio-only 2-speaker separation baseline for the Benchmark Arena (no faces).",
        "devices": ["cpu (MPS fails: non-divisible adaptive_avg_pool1d in the upstream model)"], "limitations": ["Always outputs 2 sources; cannot know which output is which person."],
    },
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _params(model_id: str, path: Path) -> tuple[int | None, int | None, str]:
    try:
        if model_id == "falcon":
            from backend.separation import falcon as _f  # puts the vendored runtime on sys.path
            from falcon_runtime import FalconRuntime
            rt = FalconRuntime("small", path).load("cpu")
            audio = sum(p.numel() for p in rt.audio_model.parameters())
            return rt.parameter_count, audio, ("nn.Module parameters after strict loading; the 11.19 M FRCNN lip encoder "
                                               "is frozen, the audio network is the trained part")
        if model_id in ("wespeaker", "yunet"):
            import onnx  # optional
            m = onnx.load(str(path))
            import numpy as np
            return int(sum(np.prod(t.dims) for t in m.graph.initializer)), None, "ONNX initializers"
        if model_id == "tiger_tiny":
            from safetensors import safe_open
            total = 0
            with safe_open(str(path), "np") as f:
                for k in f.keys():
                    total += int(f.get_tensor(k).size)
            return total, total, "safetensors tensors"
    except Exception as exc:  # noqa: BLE001
        return None, None, f"not verified ({type(exc).__name__})"
    return None, None, "not verified"


def build() -> dict:
    models = []
    for spec in REGISTRY_SPEC:
        entry = dict(spec)
        size = 0
        shas = {}
        present = True
        for rel in spec["files"]:
            p = MODELS_DIR / rel
            if p.is_file():
                size += p.stat().st_size
                shas[rel] = _sha256(p)
            else:
                present = False
        entry["installed"] = present
        entry["size_bytes"] = size if present else None
        entry["sha256"] = shas
        if present:
            total, trainable, note = _params(spec["id"], MODELS_DIR / spec["files"][0])
            entry["params_total"] = total
            entry["params_trainable"] = trainable
            entry["params_note"] = spec.get("params_note") or note
        models.append(entry)
    core = [m for m in models if m["required"] and m["installed"]]
    reg = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": models,
           "core_weight_bytes": sum(m["size_bytes"] for m in core),
           "all_weight_bytes": sum(m["size_bytes"] or 0 for m in models if m["installed"])}
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=1))
    return reg


def load() -> dict:
    if not REGISTRY_PATH.is_file():
        return build()
    return json.loads(REGISTRY_PATH.read_text())


def with_runtime() -> dict:
    reg = load()
    hw = {}
    p = BENCH_RESULTS_PATH / "hardware.json"
    if p.is_file():
        hw = json.loads(p.read_text()).get("models", {})
    from backend.separation.falcon import FalconExtractor
    loaded = {"falcon": [x.device for x in FalconExtractor.loaded()]}
    try:
        from backend.identity.embedder import SpeakerEmbedder
        if SpeakerEmbedder.is_loaded():
            loaded["wespeaker"] = ["cpu"]
    except Exception:
        pass
    try:
        from backend.separation.tiger import TigerSeparator
        if TigerSeparator.is_loaded():
            loaded["tiger_tiny"] = [TigerSeparator.shared().device]
    except Exception:
        pass
    for m in reg["models"]:
        m["loaded"] = bool(loaded.get(m["id"]))
        m["loaded_devices"] = loaded.get(m["id"], [])
        m["measured"] = hw.get(m["id"])
    return reg


if __name__ == "__main__":
    r = build()
    for m in r["models"]:
        print(m["id"], m["size_bytes"], m.get("params_total"), m.get("params_trainable"))
    print("core", r["core_weight_bytes"], "all", r["all_weight_bytes"])
