# Model registry

The machine-readable registry is `configs/model_registry.json`, rebuilt from the files on disk by
`python -m backend.registry` (sizes, SHA-256, parameter counts are measured, not typed in). Pinned
download URLs and expected hashes live in `configs/model_checksums.json`; `scripts/fetch_models.py`
refuses any file whose hash differs. The Model Stack page shows the same data plus what is loaded now.

| Model | Role in PHANTOM | Required | File size | Parameters | Device | Licence |
|---|---|---|---|---|---|---|
| **Falcon** (paper checkpoint, epoch 714) | Audio-visual target speaker extraction, one pass per face | yes | 47.2 MB | 11,724,385 (537,697 trainable audio net + 11,186,688 frozen FRCNN lip encoder) | MPS, CPU | Apache-2.0 |
| **MediaPipe Face Landmarker** float16 v1 | 478 landmarks per face → mouth crop geometry, lips, head pose | yes | 3.8 MB | not exposed by the `.task` bundle | CPU (XNNPACK) | Apache-2.0 |
| **YuNet** 2023mar | Full-frame multi-face detection (finds small faces the landmarker's own detector misses) | yes | 0.23 MB | 53,121 | CPU (OpenCV DNN) | MIT |
| **WeSpeaker ResNet34-LM** | Session voiceprints, per-segment identity verification | optional | 26.5 MB | 6,630,336 | CPU (ONNX Runtime) | CC BY 4.0 |
| **DeepFilterNet3** (`deep-filter` 0.5.6) | Optional residual-noise suppression (A/B) | optional | 27.9 MB (whole executable incl. embedded model) | not exposed | CPU | MIT / Apache-2.0 |
| **TIGER-speech tiny** | Audio-only 2-speaker baseline (Benchmark Arena) | optional | 0.49 MB | 102,116 | CPU only (fails on MPS) | Apache-2.0 |
| **MediaPipe Hand Landmarker** float16 v1 | Fusion Studio gesture selection: pointing and open-palm (EP.006) | optional (`--all`) | 7.8 MB | not exposed by the `.task` bundle | CPU (XNNPACK) | Apache-2.0 |
| Whisper small (faster-whisper, int8) | Optional transcription (the voice-command parser is text-only, not wired to audio yet) | optional | reused from local cache | ~244 M | CPU | MIT |
| MediaPipe Selfie Multiclass 256×256 float32 v1 | **Experiments only:** person masks for the controlled-composite generator (`backend/experiments`). Never loaded by inference; fetched with `fetch_models.py --experiments` | no | 16.4 MB | not exposed | CPU (XNNPACK) | Apache-2.0 |

**Core stack (required): 51,147,528 bytes (51.1 MB).** All six registry models: 106,041,142 bytes.

## How each model is loaded

| Model | Loader | Safety |
|---|---|---|
| Falcon | `backend/third_party/falcon/falcon_runtime.py` (vendored, imports audited) | `torch.load(weights_only=True)`, strict `load_state_dict`, revision pinned |
| TIGER | `backend/separation/tiger.py` | `safetensors.load_file` + strict keys; vendored code, see `third_party/tiger/PROVENANCE.md` |
| WeSpeaker, YuNet | ONNX Runtime / OpenCV DNN | no code execution from the file |
| MediaPipe | `mediapipe.tasks` | model bundle, no code |
| DeepFilterNet3 | official release binary run as a subprocess on temp WAV files | inspected before first use: links only libSystem and libiconv, no network strings; hash pinned |

## Validation against the authors' output

On the Falcon project page's "medium" demo (first 40 s, mixture = mean of the two `base.wav` channels),
PHANTOM's runtime produced audio with **SI-SDR 16.82 dB and correlation 0.99** against the authors'
published `falcon.wav`. CPU and MPS outputs agree to 108–118 dB SI-SDR (numerically equivalent).
Chunk sizes from 8+1 s to 16+4 s all scored 16.57–16.98 dB against the same reference.

## Why not other models

* **Falcon-Big** (JusperLee/Falcon-Big, Apache-2.0, 12.3 M parameters): evaluated in EP.006 and not adopted. It gave
  no measurable speech-recognition gain on extracted audio and skipped windows at a 4 s context
  ([EP006_ASR_RELIABILITY.md](EP006_ASR_RELIABILITY.md)). Its config is vendored for that evaluation only.
* **Speaker extraction without a face (PHANTOM LOCK)**: needs an audio-only target-speaker extraction
  model conditioned on an enrolment voiceprint (e.g. WeSep). Not included, because its licence is unclear; see
  `KNOWN_LIMITATIONS.md` and `artifacts/benchmarks/lock.json`.
