# Install on Linux

> **Status: untested on real hardware.** Only the unit tests have run, in CI on a hosted Ubuntu runner.
> Reports from real machines are welcome, especially NVIDIA GPUs:
> [hardware report](https://github.com/Tech-Side-Quest/phantom/issues/new?template=hardware_report.yml).

## Requirements

| | |
|---|---|
| Distribution | any glibc distribution with manylinux_2_28 support (Ubuntu 22.04+, Debian 12+, Fedora 38+) |
| CPU | x86_64 (aarch64 wheels exist for every dependency but are untested) |
| Python | 3.11 with `venv` |
| System packages | FFmpeg; `libgl1` and `libglib2.0-0` (OpenCV); `libegl1` and `libgles2` (MediaPipe); `libportaudio2` (optional: server-side audio device list) |
| Node.js | 22 LTS or newer: only to build the dashboard |
| Disk | about 2 GB with CPU PyTorch, or about 6–7 GB with CUDA PyTorch |
| GPU (optional) | NVIDIA with a driver that supports CUDA 12.6 |

## Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y git ffmpeg libgl1 libegl1 libgles2 libglib2.0-0 libportaudio2
# Python 3.11: Ubuntu 22.04 → sudo apt install python3.11 python3.11-venv
#              Ubuntu 24.04+ → use uv (https://docs.astral.sh/uv/) or the deadsnakes PPA
# Node.js 22+: https://nodejs.org or your distribution's nodejs package (check: node --version)

git clone https://github.com/Tech-Side-Quest/phantom.git
cd phantom
python3 scripts/setup.py               # CPU PyTorch
python3 scripts/setup.py --torch cuda  # or: NVIDIA GPU, CUDA 12.6 wheels (experimental)
python3 scripts/start.py               # → http://127.0.0.1:8790
python3 scripts/stop.py
python3 scripts/doctor.py --deep
```

On Fedora, use `sudo dnf install ffmpeg mesa-libGL mesa-libEGL mesa-libGLES glib2 portaudio python3.11 nodejs`; FFmpeg comes
from RPM Fusion.

## Notes

* If `libegl1`/`libgles2` are missing, setup's self-test and `python3 scripts/doctor.py` now say so
  (with the apt command) instead of passing and letting the first video fail at face tracking.
* Setup never needs `sudo` and never installs Python packages globally: everything goes into `.venv/`.
* `PHANTOM_DEVICE=cpu python3 scripts/start.py` forces the CPU. `PHANTOM_DEVICE=cuda` fails loudly if CUDA
  cannot run Falcon.
* Without `--torch cuda`, setup installs the CPU build on purpose. The default PyPI wheel on Linux pulls
  about 3 GB of CUDA libraries.
* DeepFilterNet3 noise suppression is macOS-only for now (setup downloads only that binary).
* Camera and microphone are captured by the browser. On a headless server, run PHANTOM there and open it
  through an SSH tunnel (`ssh -L 8790:127.0.0.1:8790 host`). Never expose the port publicly: PHANTOM has no login.
