# Third-party notices

PHANTOM's own code is released under the [MIT licence](LICENSE). That licence covers only the code written
for PHANTOM. The components below keep their own licences, and nothing here relicenses them.

**Model weights are not in this repository.** `scripts/fetch_models.py` downloads each file from its
official source at a pinned revision, verified by SHA-256. Their licences apply to your copy. A per-model
summary, including the models ECHO runs for Fusion Studio, is in [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Models (downloaded by `scripts/fetch_models.py`, not stored in git)

| Component | Source (pinned) | Licence | Notes |
|---|---|---|---|
| Falcon AV target-speaker extraction (checkpoint `falcon.pt`) | huggingface.co/JusperLee/Falcon @ `e50af934…` | Apache-2.0 (repository and model card) | Li et al. |
| MediaPipe Face Landmarker (float16 v1) | storage.googleapis.com/mediapipe-models | Apache-2.0 | Google |
| MediaPipe Hand Landmarker (float16 v1) | storage.googleapis.com/mediapipe-models | Apache-2.0 | Google · Fusion Studio gesture selection (`--all`) |
| MediaPipe Selfie Multiclass 256×256 (float32 v1) | storage.googleapis.com/mediapipe-models | Apache-2.0 | Google · used only by the experiment generator (`--experiments`) |
| YuNet face detector 2023mar | github.com/opencv/opencv_zoo | MIT | Shiqi Yu et al. |
| WeSpeaker ResNet34-LM (VoxCeleb) ONNX | huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM @ `f0c48c29…` | **CC BY 4.0** — attribution: WeSpeaker project (Wang et al., 2023) | Trained on VoxCeleb |
| DeepFilterNet3 (`deep-filter` v0.5.6 aarch64 binary) | github.com/Rikorose/DeepFilterNet releases | MIT OR Apache-2.0 | Schröter et al. |
| TIGER-speech tiny | huggingface.co/JusperLee/TIGER-speech-tiny @ `63c431b0…` | Apache-2.0 (weights; the TIGER code is MIT) | Xu et al. |
| Whisper small (CTranslate2 conversion `Systran/faster-whisper-small`, tested at `536b0662…`) | huggingface.co/Systran/faster-whisper-small | MIT (OpenAI Whisper weights; Systran conversion) | Optional; only with `fetch_models.py --whisper` |

## Vendored source code (in this repository)

| Path | Upstream | Licence |
|---|---|---|
| `backend/third_party/falcon/` | Falcon Studio runtime and model code (JusperLee/Falcon @ `398f9221…`) | Apache-2.0 (`LICENSE` included) |
| `backend/third_party/falcon/configs/FalconBig.yml` | Falcon-Big model configuration (JusperLee/Falcon-Big, see `UPSTREAM.md`) | Apache-2.0 |
| `backend/third_party/tiger/` | JusperLee/TIGER @ `9f18d4a…` (subset; see `PROVENANCE.md` for every change) | MIT, Copyright (c) 2026 Kai Li (`LICENSE` included) |

## Python packages (installed from PyPI, pinned in `requirements-lock.txt`)

PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), OpenCV (Apache-2.0), MediaPipe
(Apache-2.0), ONNX and ONNX Runtime (Apache-2.0 / MIT), faster-whisper (MIT), CTranslate2 (MIT),
FastAPI (MIT), Starlette (BSD-3-Clause), Uvicorn (BSD-3-Clause), soundfile (BSD-3-Clause),
sounddevice (MIT), safetensors (Apache-2.0), einops (MIT), PyYAML (MIT), psutil (BSD-3-Clause),
huggingface_hub (Apache-2.0), certifi and tqdm (MPL-2.0, used unmodified). Every package in
`requirements-lock.txt` was checked: all are under permissive licences (MIT, BSD, Apache-2.0, PSF, MPL-2.0).
FFmpeg is not bundled; you install it yourself, under its own licence (LGPL/GPL depending on your build).

## Frontend packages (`frontend/package-lock.json`)

Vite (MIT), TypeScript (Apache-2.0), @fontsource/poppins and @fontsource/ibm-plex-mono (fonts under the
SIL Open Font License 1.1; packaging MIT).

## Benchmark data (fetched by `scripts/fetch_benchmark_sources.py`, never redistributed)

| Dataset | Licence | Use |
|---|---|---|
| GRID audio-visual sentence corpus (Cooke, Barker, Cunningham, Shao 2006), Zenodo record 3625687 | CC BY 4.0 | Faces and clean speech for the SYNTHETIC benchmark mixtures |
| ESC-50 (Piczak 2015) | **CC BY-NC 3.0** (non-commercial) | Keyboard-typing noise bed. Generated mixtures that contain it inherit the NC term. |
| Falcon project-page demo clips | research demo, no redistribution licence | Used locally once to validate the runtime against the authors' published output; not redistributed |

The generated benchmark media (`data/benchmarks/`) and the audio in `artifacts/benchmarks/audio/` are
excluded from git for these reasons.
