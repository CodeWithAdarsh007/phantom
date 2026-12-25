# Install on macOS (Apple Silicon)

This is the tested platform (Apple M4, 16 GB). Intel Macs are not supported: PyTorch 2.14, ONNX Runtime and
MediaPipe publish no x86_64 macOS wheels.

## Requirements

| | |
|---|---|
| macOS | Apple Silicon (M1 or newer) |
| Python | 3.11 (the only tested version) |
| FFmpeg | `ffmpeg` and `ffprobe` on your PATH |
| Node.js | 22 LTS or newer (tested with 24): only to build the dashboard |
| Disk | about 1.5 GB: Python environment 1.3 GB, core models 51 MB (106 MB with `--all`), node_modules 75 MB |
| RAM | 8 GB minimum; 16 GB recommended |
| Browser | Chrome (tested). Safari and Firefox are untested |

## Steps

```bash
brew install python@3.11 ffmpeg node        # skip any you already have
git clone https://github.com/Tech-Side-Quest/phantom.git
cd phantom
python3 scripts/setup.py                    # add --all for the optional models (~63 MB)
python3 scripts/start.py --open             # → http://127.0.0.1:8790
```

* `setup.py` finds Python 3.11 even if `python3` is a different version.
* Everything is installed into the project folder: `.venv/`, `models/` and `frontend/node_modules/`.
  Nothing is installed globally and no administrator rights are needed.
* Rerunning setup is safe. Models that already match their SHA-256 are not downloaded again.

## Stop, diagnose, update

```bash
python3 scripts/stop.py                     # stops only the server started from this folder
python3 scripts/doctor.py                   # environment report (add --deep to run Falcon once)
git pull && python3 scripts/setup.py        # update
```

## Optional extras

```bash
.venv/bin/python scripts/fetch_models.py --whisper       # transcripts: Whisper small, ~480 MB
python3 scripts/fetch_benchmark_sources.py                # GRID + ESC-50 clips for the benchmarks, ~26 MB
python3 scripts/benchmark.py quick                        # rebuild the benchmark numbers
```

Uninstall by deleting the folder. Whisper, if you fetched it, lives in `~/.cache/huggingface`.
