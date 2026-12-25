# EP.006 model manifest

Every model that runs in the EP.006 Fusion demonstration (PHANTOM + ECHO), measured from the files on the test
machine (Apple M4 MacBook Air, 16 GB). Sizes are bytes on disk, written in MB (10⁶ bytes). Parameter counts are
given only where they were counted from the weights or published by the authors; "not verified" means neither.
Licences are as declared by each publisher on 2026-12-25 (see [MODEL_LICENSES.md](../MODEL_LICENSES.md)).
No weights are stored in this repository or in ECHO's.

## On the command path (default configuration)

What runs between "someone speaks" and "ECHO acts", with Fusion Studio's defaults (mode B · ECHO, STABLE timing,
`whisper-small`), plus the hand model that mode C · GESTURE adds.

| Model | Variant / checkpoint | Job | Params | On disk | Precision | Runtime / device | Required | Licence (weights) |
|---|---|---|---|---|---|---|---|---|
| **Falcon** | paper checkpoint `falcon.pt` (JusperLee/Falcon @ `e50af934`) | audio-visual extraction of the selected face's voice | 11,724,385 (counted) | 47.2 MB (47,156,343 B) | fp32 | PyTorch, Apple GPU (MPS); CPU fallback | yes | Apache-2.0 |
| **MediaPipe Face Landmarker** | float16 v1 | 478 face landmarks → mouth crops | not published | 3.8 MB (3,758,596 B) | fp16 | MediaPipe Tasks, CPU | yes | Apache-2.0 |
| **YuNet** | 2023mar | face detection | 53,121 (counted) | 0.23 MB (232,589 B) | fp32 | OpenCV DNN, CPU | yes | MIT |
| **MediaPipe Hand Landmarker** | float16 v1 | pointing / raised-palm selection (gesture modes only) | not published | 7.8 MB (7,819,105 B) | fp16 | MediaPipe Tasks, CPU, ~12 Hz | for gestures | Apache-2.0 |
| **Whisper small** (in ECHO) | faster-whisper int8 conversion (Systran @ `536b0662`) | speech recognition of each finished utterance | ≈244 M (OpenAI) | 483.5 MB (`model.bin` 483,546,902 B) | int8 | CTranslate2, CPU | yes (Fusion default) | MIT |
| **Whistle** (in ECHO) | `whistle.cact` (Cactus @ `88cb00ee`) | interim captions while someone is still talking (never acts) | not verified | 16.9 MB | Cactus format | Cactus engine, CPU | yes (ECHO core) | Apache-2.0 |
| **Needle 3** (in ECHO) | `needle3.cact` (Cactus @ `d6c7d6a2`) | tool choice when ECHO's deterministic parser cannot read the transcript | not verified | 35.3 MB | Cactus format | Cactus engine, CPU | yes (ECHO core) | Apache-2.0 |

**Command-path total: 594.8 MB** of weights (PHANTOM 59.0 MB including the hand model, ECHO 535.8 MB). Whisper
small is 81 % of it. In the default mode B (no gestures), PHANTOM's part is 51.1 MB and the total 586.9 MB.

## Running alongside (part of ECHO, not on the command path)

| Model | Job | On disk | Device | Licence |
|---|---|---|---|---|
| Mirage (`mirage.cact`) | ECHO's own desk camera: object memory and missing-object alerts | 21.6 MB | CPU (Cactus) | not stated at the pinned revision; Apache-2.0 on the current card |
| Hima TTS Nano Hindi, MLX 8-bit (ECHO's default voice) | spoken replies | 165.5 MB | Apple GPU (MLX) | "other", no terms stated |
| Cactus engine `libcactus.dylib` 4.2.2 | runtime for Mirage, Whistle, Needle | 1.6 MB | CPU | Apache-2.0 |

## Optional alternatives (not added to the totals)

These replace or add to a default; they are never all loaded at once.

| Model | Replaces / adds | On disk | Device | When to use | Licence |
|---|---|---|---|---|---|
| Whisper large-v3-turbo, MLX fp16 (`mlx-community` @ `a4aaeec0`), ≈809 M params | replaces Whisper small for Fusion | 1,614 MB | Apple GPU | Hindi commands. It shares the GPU with Falcon and slows PHANTOM's playback (below) | not stated on the conversion's card; OpenAI's original is MIT |
| Whistle as the command recogniser | replaces Whisper small | (already installed) | CPU | comparison only: weakest on overlapped speech | Apache-2.0 |
| WeSpeaker ResNet34-LM, 6,630,336 params | adds consent-based voice-consistency check | 26.5 MB | CPU (ONNX Runtime) | optional enrolment panel | CC BY 4.0 |
| Kokoro-82M ONNX | replaces ECHO's voice | 94.5 MB | CPU | licence-clean voice | Apache-2.0 |

## Evaluated and not adopted

| Model | Why not |
|---|---|
| **Falcon-Big** (JusperLee/Falcon-Big @ `676a37c0`, 12.3 M params, 49.6 MB, Apache-2.0) | No measurable speech-recognition gain over the small checkpoint on the EP.006 GRID export ([ASR study](EP006_ASR_RELIABILITY.md)). Its config is vendored so the evaluation can be repeated (`backend/benchmarks/ep006_asr_export.py --big`); the live engine never loads it. |
| SyncNet (lip–audio sync scoring) | Weights offered for research use; terms for other use could not be confirmed. Not downloaded. |
| Speaker-conditioned extraction (e.g. WeSep) | Checkpoint licence unclear. Not downloaded. |

## Concurrency and contention

All of the command-path models are loaded at the same time during a Fusion session.

* **Apple GPU:** Falcon only, in the default configuration. ECHO's voice (Hima MLX) also uses it while ECHO speaks;
  PHANTOM is half-duplex then, so it is not routing.
* **CPU:** YuNet, both MediaPipe models, Whisper small (only while an utterance is transcribed), Whistle (interim
  captions), Needle (only when the parser fails).
* **Whisper turbo is opt-in because of GPU contention.** Measured in Chrome QA (synthetic, M4), with turbo
  transcribing alongside Falcon: Falcon p95 per window ~180 → ~690 ms, browser playback latency p95 ~0.9 → ~1.55 s,
  underruns 1 → 6–7 per 30 s. With Whisper small on the CPU, Falcon was unchanged (p95 179–186 ms, 1–2 underruns).
  Details and the re-run in [EP006_BENCHMARKS.md](EP006_BENCHMARKS.md).

## Footprint beyond the weights

| Item | Measured |
|---|---|
| PHANTOM Python environment (macOS, CPU+MPS PyTorch) | 1.3 GB |
| PHANTOM `frontend/node_modules` (build only) | 74 MB |
| ECHO Python environment (incl. the optional turbo packages) | 874 MB |
| PHANTOM live engine peak RSS, engine benchmark (2 s / 4 s context) | 824–844 MB / 949–953 MB |
| PHANTOM server RSS during a 300 s Fusion endurance run | 237–357 MB, flat |
| ECHO headless harness RSS after running the routing suite with every recogniser | ≈1.0 GB |

RSS is CPU-side resident memory; it does not include Apple GPU (unified) memory used by Metal.
