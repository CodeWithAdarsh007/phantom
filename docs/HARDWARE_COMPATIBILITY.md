# Hardware compatibility

Status levels:

* **Tested**: real inference on real hardware, by a maintainer, with numbers in this repo.
* **CI-verified (hosted runner)**: on a GitHub-hosted virtual machine, setup installs the pinned packages,
  downloads the real weights (SHA-256 checked) and the real-model and integration tests pass on the CPU.
  That proves the models load and run on that OS, **not** that it works on your PC, your camera or your GPU.
* **Automated tests only**: unit tests pass in CI on GitHub-hosted runners. That proves installation and
  platform-independent logic, **not** model inference quality or speed.
* **Experimental**: code paths exist and are expected to work, but nobody has confirmed it yet.
* **Untested**: no evidence either way.
* **Unsupported**: known not to work.

| OS | Hardware | Backend | Status | Evidence |
|---|---|---|---|---|
| macOS 27 | Apple M4, 16 GB | MPS | **Tested** | full test suite; fresh install from a clean clone; end-to-end upload → extraction; [benchmarks](BENCHMARKS.md) |
| macOS 27 | Apple M4, 16 GB | CPU | **Tested** | model tests and hardware benchmark on the CPU (`PHANTOM_DEVICE=cpu`) |
| macOS | Intel x86_64 | — | **Unsupported** | PyTorch 2.14, ONNX Runtime 1.32 and MediaPipe 1.5 have no x86_64 macOS wheels |
| Windows (Server 2025 runner) | x86_64, hosted VM | CPU | **CI-verified (hosted runner)** | unit tests + [real-model workflow](https://github.com/Tech-Side-Quest/phantom/actions/workflows/models.yml): 10 model/integration tests passed; Falcon 0.79 s load, 500 ms per 2 s window. Not yet confirmed on a real Windows 11 PC |
| Windows 11 | NVIDIA GPU | CUDA | **Experimental / untested** | — ([issue](https://github.com/Tech-Side-Quest/phantom/issues?q=label%3Awindows)) |
| Linux x86_64 (Ubuntu 26.04 runner) | x86_64, hosted VM | CPU | **CI-verified (hosted runner)** | unit tests + [real-model workflow](https://github.com/Tech-Side-Quest/phantom/actions/workflows/models.yml): 10 model/integration tests passed; Falcon 0.99 s load, 605 ms per 2 s window |
| Linux x86_64 | NVIDIA GPU | CUDA | **Experimental / untested** | — |
| Linux aarch64 | CPU | CPU | **Untested** | wheels exist for every pinned package |
| any | AMD ROCm, Intel XPU, DirectML | — | **Not supported** | not implemented; contributions welcome with evidence |

## Which device each model uses

| Model | Device |
|---|---|
| Falcon | the selected device: `auto` = CUDA → MPS → CPU, or `PHANTOM_DEVICE` / Settings |
| TIGER (benchmark only) | the selected device; falls back to CPU (it cannot run on MPS) |
| YuNet | CPU (OpenCV DNN) |
| MediaPipe Face Landmarker | CPU (XNNPACK) |
| WeSpeaker | CPU (ONNX Runtime) |
| Whisper (optional) | CPU (CTranslate2 int8) |
| DeepFilterNet3 (optional) | CPU (macOS arm64 binary) |

Selection rules:

* `auto` checks what this PyTorch build can actually use.
* Falcon then **runs a real warm-up window on that device before reporting ready**. If the warm-up fails in
  `auto` mode, Falcon falls back to the CPU and shows a warning. If you forced a device, it fails instead,
  so a forced device is never silently replaced.
* The device actually used is shown on the Model Stack page, in `/api/models`, in each session's
  `session.json` (`extraction.device`) and in `python scripts/doctor.py --deep`.

`torch.cuda.is_available()` returning `True` is **not** proof that PHANTOM works on CUDA. Only a
completed `doctor.py --deep` run plus a processed video is evidence.

## CPU-only machines

Offline extraction (Video Lab) works on a CPU: about 0.5–0.6 s of compute per 2 s window per speaker on the
hosted runners. **Live Studio is not real-time on a CPU**: in MAX mode with three speakers a hop took about
3.5 s against a 0.5 s budget, so the engine drops to fewer speakers and the output lags. Use ECO with one
speaker, or an Apple Silicon / NVIDIA GPU, for live mode.

## Reporting your hardware

Use the [hardware compatibility report](https://github.com/Tech-Side-Quest/phantom/issues/new?template=hardware_report.yml)
issue template. Please include:

1. the output of `python scripts/doctor.py --deep`;
2. a real upload processed in Video Lab, for example the synthetic GRID clip from the README, with the
   processing time shown on the session and `extraction.device` from its `session.json`;
3. any errors from `runtime/server.log`. Check it for personal information before you paste it.

A configuration moves to **Tested** after a report like that has been reproduced.
