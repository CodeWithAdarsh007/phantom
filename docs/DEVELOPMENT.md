# Development guide

This guide is for a developer who has just cloned PHANTOM. It covers how a request becomes extracted
voices, where each piece lives, and how to change things safely. For the deeper reasoning behind specific
choices, see [ARCHITECTURE.md](ARCHITECTURE.md) and [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md).

## Set up a development environment

```bash
python3 scripts/setup.py --all                       # Windows: py scripts\setup.py --all
.venv/bin/python -m pip install -r requirements-dev.txt   # pytest, httpx
python3 scripts/start.py                             # backend + built dashboard on :8790
cd frontend && npm run dev                           # optional: Vite dev server on :5179 with hot reload,
                                                     # proxies /api and /ws to :8790
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python`.

## The shape of the system

PHANTOM is a single local process. A FastAPI server (`backend/main.py` → `backend/api/app.py`) binds to
`127.0.0.1`, serves the static dashboard from `frontend/dist`, and runs every model in-process. The
browser and server talk over JSON/HTTP and one binary WebSocket for live mode. Nothing else listens.

```
frontend/src/pages/*.ts  ──HTTP──▶  backend/api/app.py ──▶ backend/jobs.py (1 worker thread)
frontend/src/audio/mixer.ts                              └─▶ backend/pipeline.py (offline)
frontend/src/pages/live.ts ══WS══▶ backend/streaming/live.py (live)
```

## Request walkthrough: uploading a video

| Step | Where | What happens |
|---|---|---|
| Upload | `api/app.py` `POST /api/sessions` | Checks the file type and size (≤ 4 GB), streams it to `data/uploads/`, builds `ProcessingSettings` (`backend/config.py`) |
| Session | `pipeline.create_session` | Hashes the input; the cache key (`pipeline.cache_key`) is input hash + every setting + model revisions. Writes `data/sessions/<id>/session.json`. A cache hit returns immediately |
| Queue | `jobs.py` | One worker thread, bounded queue, progress records and a cancel flag checked by every stage |
| Probe | `media/io.py` | `ffprobe` → duration, streams, rotation, variable frame rate, **audio start − video start** offset. Bad files fail here with a readable `MediaError` |
| Decode | `media/io.py` | `ffmpeg` → 16 kHz mono float32 (mix or chosen channel) |
| Preview | `pipeline.aligned_preview` | H.264 preview whose t = 0 is the first audio sample, so the browser can follow the audio clock |
| Faces | `vision/analyze.py`, `vision/landmarks.py` | Slot grid on the **audio** timeline (25 slots/s, 640 samples each). YuNet finds faces → MediaPipe landmarks per face crop → mouth-crop geometry → 96×96 grayscale crops |
| Tracking | `tracking/tracker.py` | Hungarian assignment on position + appearance, OCCLUDED/LOST grace, re-acquisition, offline merge of fragmented tracklets. Speakers are numbered left to right |
| Extraction | `separation/falcon.py` | One Falcon pass per speaker with shared weights: 8 s kept + 4 s causal left context, 40 ms crossfade |
| Derive | `pipeline.py`, `identity/` | Residual, waveform peaks, activity, cross-track similarity, WeSpeaker voiceprints and per-3 s verification (`identity/state_machine.py`); optional DeepFilterNet3 (`enhancement/service.py`) |
| Outputs | `data/sessions/<id>/` | `audio/speaker_NN.wav`, `analysis/*.json`, `embeddings/`, `session.json` |

The browser then loads every track into **`frontend/src/audio/mixer.ts`**:

* One Web Audio source per track, all started on the same clock, each with its own gain.
* An equal-power crossfade to the original mixture, and a −1 dBFS limiter.
* The audio clock is master, and the `<video>` follows it.
* Fader moves never re-run a model.

**Export** (`backend/mixing/mixer.py`) renders the same gain rules in NumPy and can mux the result onto
the original video. Its sync is tested in `tests/unit/test_av_export_sync.py`.

## Live mode

`backend/streaming/live.py`, `frontend/src/pages/live.ts` and `frontend/public/capture-worklet.js`:

* The browser captures the camera and mic. It sends 20 ms PCM chunks and JPEG frames time-stamped on the
  audio clock.
* A vision thread tracks faces. Every 0.5 s an inference thread runs Falcon on the last 2–4 s for each
  selected face, and the newest 0.5 s streams back.
* This is windowed inference, so the UI must say **BUFFERED**. Message formats are documented in
  [ARCHITECTURE.md](ARCHITECTURE.md).

## Models: lifecycle and safety

* **Download.** `scripts/fetch_models.py` reads `configs/model_checksums.json` (URL at a pinned revision,
  byte size, SHA-256). It downloads to a temp file and only moves it into place when the hash matches.
* **Registry.** `python -m backend.registry` writes `configs/model_registry.json` with sizes, hashes and
  parameter counts measured from the files. The Model Stack page shows it plus the live load state.
* **Loading.**
  * Models load lazily and are shared (`FalconExtractor.shared(device)`, one instance per device).
  * PyTorch checkpoints use `torch.load(weights_only=True)` with strict keys; TIGER uses `safetensors`.
  * The other models are ONNX or MediaPipe bundles.
  * `HF_HUB_OFFLINE=1` at runtime: nothing is downloaded while the app runs.
* **Unloading.** `FalconExtractor.unload_all()` clears instances and the MPS/CUDA caches. After each
  extraction, Falcon releases MPS cache memory (long chunks otherwise reserve ~6 GB).

## Hardware selection

* `backend/devices.py` resolves the requested device: an explicit argument wins, `auto` defers to
  `PHANTOM_DEVICE`, then to automatic selection.
* The loader is `backend/third_party/falcon/falcon_runtime.py` (`pick_device` + `FalconRuntime.load`). It
  picks CUDA → MPS → CPU and runs a warm-up on that device. In `auto` mode a failed warm-up falls back to
  the CPU with a `warning`; a forced device raises instead.
* Where the device is used:
  * `separation/falcon.py`: offline and live extraction;
  * `separation/tiger.py`: benchmark baseline;
  * `api/app.py`: upload form and `/api/status`;
  * `streaming/live.py`;
  * `frontend/src/pages/settings.ts`: the device selector.

### Adding or adapting a hardware backend

1. **Prove the model runs first.** Load Falcon on the device, run `falcon_runtime.FalconRuntime.infer` on a
   real window, and compare the output against the CPU (`tests/model/test_models_real.py` shows how). A
   backend that only passes `is_available()` is not a backend.
2. **Add the device name** in three places, keeping the error messages explicit:
   * `backend/devices.py` (`VALID`, `_pick`, `report`);
   * `api/app.py` (upload validation);
   * the Settings selector.
3. **Put the auto-selection order** in `pick_device`. That file is vendored upstream code, so record the
   change in `backend/third_party/falcon/UPSTREAM.md`.
4. **Handle unsupported operators** with a documented CPU fallback for that op only. Upstream already does
   this for STFT on MPS. Never silently move the whole model.
5. **Free memory** in `FalconExtractor.unload_all` / `_release_cache`.
6. **Measure:** run `python scripts/doctor.py --deep`, process a real clip, and run `python -m
   backend.benchmarks.hardware`. Report the numbers in [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md)
   with the exact hardware, driver and versions.
7. **Add a unit test** for the selection logic that runs without the hardware (see `tests/unit/test_platform.py`).

## Platform-independent vs OS-specific code

| Code | Platform |
|---|---|
| `pipeline.py`, `media/`, `vision/`, `tracking/`, `separation/`, `identity/`, `mixing/`, `storage/`, `api/` | Platform-independent: pathlib paths, `subprocess` argument lists (no shell), FFmpeg found on PATH |
| `scripts/*.py` | Cross-platform Python (stdlib only at import time; they re-run themselves in `.venv`) |
| Camera and microphone | **In the browser** (`getUserMedia`, AudioWorklet), so the backend has no OS capture code |
| `api/app.py` `/api/devices` | Lists server audio devices via `sounddevice` (PortAudio). Informational only |
| `enhancement/service.py` | Runs the DeepFilterNet3 **macOS arm64** binary; other platforms report it unavailable |
| `benchmarks/hardware.py` | Uses macOS `sysctl`/`pmset` for chip and thermal info when present; falls back elsewhere |
| `scripts/stop.py` | `psutil` terminate/kill (SIGTERM/SIGKILL on POSIX, TerminateProcess on Windows) |

## Sessions and storage

`backend/storage/sessions.py` owns `data/sessions/<id>/`. IDs are validated (no traversal), and files are
served only through allow-listed routes. Deleting a session or its derived data (crops, voiceprints,
transcripts) goes through `store.delete` / `store.delete_derived`. `PHANTOM_DATA_DIR` moves the whole
data folder; the tests use this.

## Error handling conventions

* Media problems raise `MediaError` with a message a user can act on. The API returns 4xx with `detail`.
* Model output is validated (finite, right length) before anything is written: "nothing was written" beats
  a corrupt WAV.
* Long jobs report progress per stage and honour cancel (`separation/base.Cancelled`).
* Never swallow an error to make a number look good. If something was not measured, show "—".

## Tests

| Folder | Needs | Run |
|---|---|---|
| `tests/unit/` | nothing (no weights) | `.venv/bin/python -m pytest tests/unit -q` |
| `tests/model/` | weights (`setup.py --all`), some tests need benchmark data | `.venv/bin/python -m pytest tests/model -q` |
| `tests/integration/` | weights + `fetch_benchmark_sources.py` + `python -m backend.benchmarks.generator S01_one_speaker S02_two_speakers S03_three_speakers` | `.venv/bin/python -m pytest tests/integration -q` |
| `tests/browser/` | Playwright 1.49 + Chrome in a separate venv | `python tests/browser/qa_screenshots.py` |

* Model and integration tests **skip** when their inputs are missing. Read the skip reasons:
  `pytest -rs`.
* Tests always run against a temporary data directory, never your `data/`.
* Frontend: `cd frontend && npm run build` (type-check + build).

## Benchmarks and experiments

* **Benchmarks.** `backend/benchmarks/` generates SYNTHETIC scenarios from GRID + ESC-50 and writes
  `artifacts/benchmarks/*.json`; the Benchmark Arena reads those files. See [BENCHMARKS.md](BENCHMARKS.md).
* **Experiments.** `backend/experiments/` builds controlled composites from separately recorded takes.
  It is **never imported by inference**, and `tests/unit/test_experiment_isolation.py` enforces that. See
  [EXPERIMENTS.md](EXPERIMENTS.md).
