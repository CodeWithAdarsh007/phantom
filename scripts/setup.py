#!/usr/bin/env python3
"""PHANTOM setup for macOS, Linux and Windows. Safe to rerun; changes nothing outside this folder.

    python scripts/setup.py                  # core models (~51 MB), CPU PyTorch on Linux/Windows
    python scripts/setup.py --torch cuda     # Linux/Windows with an NVIDIA GPU (PyTorch CUDA 12.6 wheels)
    python scripts/setup.py --all            # + optional models (~63 MB more)

Steps:
1. Check the tools.
2. Create .venv with Python 3.11.
3. Install the pinned packages.
4. Download the models, each checked against its pinned SHA-256.
5. Build the frontend.
6. Run the offline self-test.

No administrator rights are needed. Nothing is installed globally.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
TORCH_VERSION = "2.14.1"
TORCH_INDEX = {"cpu": "https://download.pytorch.org/whl/cpu",
               "cuda": "https://download.pytorch.org/whl/cu126",
               "cuda130": "https://download.pytorch.org/whl/cu130"}

HINTS = {
    "ffmpeg": {"darwin": "brew install ffmpeg", "linux": "sudo apt install ffmpeg   (Fedora: sudo dnf install ffmpeg)",
               "win32": "winget install Gyan.FFmpeg   (then open a new terminal)"},
    "node": {"darwin": "brew install node", "linux": "install Node.js 20+ from https://nodejs.org or your package manager",
             "win32": "winget install OpenJS.NodeJS.LTS   (then open a new terminal)"},
    "python": {"darwin": "brew install python@3.11", "linux": "sudo apt install python3.11 python3.11-venv  (or use uv / pyenv)",
               "win32": "winget install Python.Python.3.11"},
}


def plat() -> str:
    return "win32" if WINDOWS else ("darwin" if sys.platform == "darwin" else "linux")


def say(msg: str) -> None:
    print(f"\n== {msg}", flush=True)


def run(cmd: list[str], **kw) -> None:
    print("   $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_python311() -> list[str] | None:
    if sys.version_info[:2] == (3, 11):
        return [sys.executable]
    cands = [["py", "-3.11"]] if WINDOWS else [["python3.11"]]
    for c in cands:
        if shutil.which(c[0]):
            try:
                out = subprocess.run(c + ["-c", "import sys; print(sys.version_info[:2] == (3, 11))"],
                                     capture_output=True, text=True, timeout=30).stdout.strip()
            except Exception:  # noqa: BLE001
                continue
            if out == "True":
                return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch", choices=["auto", "cpu", "cuda", "cuda130"], default="auto",
                    help="PyTorch build. auto = the default macOS wheel (MPS) on macOS, CPU wheels on Linux/Windows")
    ap.add_argument("--all", action="store_true", help="also download the optional models (~63 MB)")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--skip-frontend", action="store_true", help="skip npm (e.g. if you only run tests)")
    ap.add_argument("--skip-selftest", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    p = plat()

    say(f"System: {platform.system()} {platform.machine()}, this Python {platform.python_version()}")
    if p == "darwin" and platform.machine() != "arm64":
        print("Intel Macs are not supported: PyTorch 2.14, ONNX Runtime and MediaPipe publish no x86_64 macOS wheels.")
        return 1

    say("Checking tools")
    missing = []
    for tool, hint in (("ffmpeg", "ffmpeg"), ("ffprobe", "ffmpeg"), ("node", "node"), ("npm", "node")):
        if tool in ("node", "npm") and a.skip_frontend:
            continue
        found = shutil.which(tool)
        print(f"   {'ok     ' if found else 'MISSING'} {tool}")
        if not found:
            missing.append(f"{tool}: {HINTS[hint][p]}")
    if missing:
        print("\nInstall the missing tools, open a new terminal, and rerun this script:")
        for m in dict.fromkeys(missing):
            print("   " + m)
        return 1

    say("Python environment (.venv, Python 3.11)")
    if VENV_PY.exists():
        print("   .venv exists; reusing it")
    else:
        py = find_python311()
        if not py:
            print(f"Python 3.11 was not found. Install it: {HINTS['python'][p]}")
            print("(PHANTOM pins packages tested on Python 3.11; other versions are untested.)")
            return 1
        run(py + ["-m", "venv", str(VENV)])
    run([VENV_PY, "-m", "pip", "install", "--upgrade", "pip"])

    say("Python packages (pinned)")
    choice = a.torch
    if choice == "auto":
        choice = "default" if p == "darwin" else "cpu"
    if choice != "default":
        if p == "darwin":
            print("   --torch cpu/cuda only applies to Linux and Windows; macOS uses the default wheel.")
        else:
            print(f"   PyTorch {TORCH_VERSION} from {TORCH_INDEX[choice]}"
                  + ("  (CUDA wheels are about 2.5–3 GB)" if choice.startswith("cuda") else ""))
            run([VENV_PY, "-m", "pip", "install", f"torch=={TORCH_VERSION}", "--index-url", TORCH_INDEX[choice]])
    run([VENV_PY, "-m", "pip", "install", "-r", "requirements-lock.txt"])

    if not a.skip_models:
        say("Models (pinned URLs, SHA-256 verified)")
        print("   core: Falcon 47.2 MB + MediaPipe Face Landmarker 3.8 MB + YuNet 0.23 MB = 51.1 MB")
        if a.all:
            print("   optional: WeSpeaker 26.5 MB, TIGER-speech tiny 0.5 MB, DeepFilterNet3 27.9 MB (macOS arm64 only)")
        else:
            print("   optional models are skipped; add --all to fetch them (~63 MB)")
        run([VENV_PY, "scripts/fetch_models.py"] + (["--all"] if a.all else []))

    if not a.skip_frontend:
        say("Frontend build")
        npm = shutil.which("npm")
        run([npm, "ci", "--no-audit", "--no-fund"], cwd=ROOT / "frontend")
        run([npm, "run", "build"], cwd=ROOT / "frontend")

    say("Model registry")
    run([VENV_PY, "-m", "backend.registry"], stdout=subprocess.DEVNULL)

    if not a.skip_selftest and not a.skip_models:
        say("Self-test (offline)")
        run([VENV_PY, "-m", "backend.selftest"])

    say("Done. Start PHANTOM with:  python scripts/start.py   (diagnostics: python scripts/doctor.py)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"\nSetup stopped: a step failed with exit code {exc.returncode}. Fix the error above and rerun; "
              "finished steps are skipped or repeated safely. For help: python scripts/doctor.py")
        raise SystemExit(1)
