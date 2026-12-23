# AGENTS.md: guide for AI coding agents (and humans in a hurry)

## What this project is

PHANTOM is a local audio-visual target-speaker extraction app:

* It finds faces in a video or webcam feed and tracks their mouths.
* Falcon (an audio-visual model) extracts each person's voice from the mixed audio.
* A browser mixer gives each voice its own fader, mute and solo.
* Backend: Python 3.11 + FastAPI, one process bound to `127.0.0.1`. Frontend: vanilla TypeScript + Vite.
* It is tested on Apple Silicon (MPS). Windows, Linux and CUDA are unverified, which is where help is needed.

## Commands

```bash
python3 scripts/setup.py [--all] [--torch cpu|cuda]   # idempotent; .venv, models (SHA-256), frontend, self-test
python3 scripts/start.py | stop.py | doctor.py [--deep]
.venv/bin/python -m pytest tests/unit -q              # no weights needed, ~20 s
.venv/bin/python -m pytest -q -rs                     # everything; model/integration tests skip without inputs
cd frontend && npm run build                          # tsc --noEmit + vite build
```

On Windows, use `py scripts\…` and `.venv\Scripts\python`. Before running real-model integration tests:
`python scripts/fetch_benchmark_sources.py && .venv/bin/python -m backend.benchmarks.generator S01_one_speaker S02_two_speakers S03_three_speakers`.

## Map

| Path | What |
|---|---|
| `backend/api/app.py` | every HTTP/WebSocket route, upload validation, local-only middleware |
| `backend/pipeline.py` | offline pipeline: probe → decode → faces → tracking → Falcon per face → derive |
| `backend/media/io.py` | ffprobe/ffmpeg wrappers (argument lists, never a shell) |
| `backend/vision/`, `backend/tracking/` | YuNet + MediaPipe mouth crops; multi-face tracker |
| `backend/separation/falcon.py` | Falcon wrapper: chunking, batching, memory release |
| `backend/devices.py` | `PHANTOM_DEVICE` override and the device report |
| `backend/third_party/falcon/` | **vendored upstream code, byte-identical** (Apache-2.0); see `UPSTREAM.md` |
| `backend/third_party/tiger/` | vendored TIGER subset (MIT); changes listed in `PROVENANCE.md` |
| `backend/streaming/live.py` | live engine (windowed inference over a WebSocket) |
| `backend/identity/` | WeSpeaker voiceprints + identity state machine |
| `backend/experiments/` | controlled-composite generator/evaluator: **must never be imported by inference** |
| `frontend/src/pages/*.ts` | one file per dashboard page; `frontend/src/audio/mixer.ts` is the Web Audio mixer |
| `configs/model_checksums.json` | pinned model URLs, sizes, SHA-256 |
| `scripts/` | cross-platform Python entry points (stdlib-only at import time) |
| `docs/` | architecture, development guide, install guides, benchmarks, limitations |

## Rules: please follow them

1. **No fabricated results.** Every number in the UI or docs must come from a file the code wrote
   (`session.json`, `artifacts/benchmarks/*.json`, the registry). If something was not measured, write
   "not measured". Never present simulated, mocked or CI-runner results as real-hardware inference.
2. **Hardware claims need evidence.**
   * `torch.cuda.is_available()` is not proof. A backend counts as working only after
     `python scripts/doctor.py --deep` and a processed video on that device.
   * Keep the explicit-device-fails-loudly / auto-falls-back-to-CPU behaviour.
3. **Platform-neutral code.**
   * Use `pathlib`, and `subprocess` with argument lists (no `shell=True`).
   * No hardcoded user paths. Find executables on PATH.
   * Capture stays in the browser.
   * `tests/unit/test_platform.py` checks some of this.
4. **Local and private.**
   * No network calls at runtime, no telemetry, no CDN assets. The server binds only to `127.0.0.1`.
   * Never commit recordings, `data/`, voiceprints, transcripts, `.env` files or tokens.
   * Test fixtures must be synthetic or openly licensed.
5. **Model licences.**
   * Never commit model weights.
   * A new model needs: an official source pinned to a revision, an entry in `configs/model_checksums.json`
     (size + SHA-256), a licence check for **both the code and the weights**, and rows in
     `THIRD_PARTY_NOTICES.md` and `docs/MODEL_REGISTRY.md`.
   * Load PyTorch checkpoints with `weights_only=True` (or safetensors) and strict keys.
6. **Vendored code.** Keep the upstream licence files. Record any change in `UPSTREAM.md`/`PROVENANCE.md`.
7. **Honest UI.** Buffered live output is labelled BUFFERED. Synthetic data is labelled SYNTHETIC.
   Controlled composites are labelled CONTROLLED COMPOSITE.
8. **Keep the design.** The neo-brutalist tokens in `frontend/src/styles/tokens.css` stay: lime `#D7FF38`,
   black `#181818`, concrete `#EAECE7`, blue `#76B8FF`, violet `#C3AEFF`, Poppins + IBM Plex Mono, hard shadows.

## Diagnosing a Windows or Linux problem

1. Ask for, or run, `python scripts/doctor.py --json`. It shows the OS, Python, the torch build
   (`torch_cuda_build`), MPS/CUDA availability, the auto choice, FFmpeg, model hashes and the port.
2. **Install failures:** usually the Python version (must be 3.11), a missing FFmpeg/Node/libGL, or
   `uvloop` (excluded on Windows by a marker in `requirements-lock.txt`).
3. **Runtime failures:** read `runtime/server.log`. Device problems show up as the Falcon warm-up warning.
   Path problems should be fixed with `pathlib`, never with an OS-specific string.
4. **Reproduce in a unit test** where possible. Mock `torch.cuda.is_available` etc. as in
   `tests/unit/test_platform.py`.

## Definition of done

* Unit tests pass. Model/integration tests pass, or skip with a stated reason, wherever you touched model
  code: run them if you have the weights.
* `cd frontend && npm run build` passes if you touched the frontend.
* Docs are updated in the same change: README tables, `docs/HARDWARE_COMPATIBILITY.md`, `CHANGELOG.md`.
* The pull request says **what was tested on which hardware**, and what was not.
* No secrets, personal paths or recordings are in the diff.
