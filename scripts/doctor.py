#!/usr/bin/env python3
"""PHANTOM diagnostics: paste the output into a GitHub issue.

    python scripts/doctor.py          # quick checks (a few seconds)
    python scripts/doctor.py --deep   # also loads Falcon and runs one real 2 s window on the selected device
    python scripts/doctor.py --json   # machine-readable

Privacy: prints no usernames, host names, file paths, IP addresses or audio-device names. Paths are shown
relative to the repository. Review the output before posting it anyway.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PACKAGES = ["torch", "numpy", "mediapipe", "cv2", "onnxruntime", "fastapi", "uvicorn", "soundfile", "sounddevice",
            "psutil", "faster_whisper"]


def _ver(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=15)
        return (out.stdout or out.stderr).strip().splitlines()[0][:80]
    except Exception as exc:  # noqa: BLE001
        return f"error: {type(exc).__name__}"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _port(port: int) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return "free"
        except OSError:
            pass
    pidf = ROOT / "runtime" / "phantom.port"
    if pidf.exists() and pidf.read_text().strip() == str(port):
        return "in use by PHANTOM"
    return "in use by another program (PHANTOM will pick the next free port)"


def collect(deep: bool) -> dict:
    r: dict = {"phantom": {}, "system": {}, "python": {}, "torch": {}, "tools": {}, "system_libraries": {},
               "models": {}, "frontend": {}, "ports": {}, "audio_video": {}, "problems": []}
    r["system"] = {"os": platform.system(), "os_release": platform.release(), "machine": platform.machine(),
                   "cpu_count": os.cpu_count()}
    try:
        import psutil
        r["system"]["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        r["system"]["ram_available_gb"] = round(psutil.virtual_memory().available / 1e9, 1)
        r["system"]["disk_free_gb"] = round(psutil.disk_usage(str(ROOT)).free / 1e9, 1)
    except Exception:  # noqa: BLE001
        r["system"]["ram_gb"] = None
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        rev = ""
    r["phantom"] = {"git_commit": rev or None, "venv": VENV_PY.exists(),
                    "running_in_venv": Path(sys.prefix).resolve() == VENV.resolve()}
    r["python"] = {"version": platform.python_version(), "implementation": platform.python_implementation(),
                   "tested_version": "3.11"}
    if sys.version_info[:2] != (3, 11):
        r["problems"].append(f"Python {platform.python_version()} is untested; PHANTOM is pinned and tested on 3.11")
    pk = {}
    sys.path.insert(0, str(ROOT))
    try:
        from backend.compat import guard_sounddevice
        guard_sounddevice()
    except Exception:  # noqa: BLE001
        pass
    for name in PACKAGES:
        if name == "faster_whisper":  # importing it loads PyAV, whose FFmpeg dylibs clash with OpenCV's on macOS
            try:
                from importlib.metadata import version
                pk[name] = version("faster-whisper")
            except Exception:  # noqa: BLE001
                pk[name] = None
            continue
        try:
            m = importlib.import_module(name)
            pk[name] = getattr(m, "__version__", "installed")
        except Exception as exc:  # noqa: BLE001
            pk[name] = None if isinstance(exc, ImportError) else f"import error: {str(exc).splitlines()[0][:120]}"
    r["python"]["packages"] = pk
    for req in ("torch", "numpy", "mediapipe", "cv2", "onnxruntime", "fastapi"):
        if not pk.get(req) or str(pk[req]).startswith("import error"):
            r["problems"].append(f"Python package '{req}' missing or broken: run python scripts/setup.py")

    if pk.get("torch") and not str(pk["torch"]).startswith("import error"):
        sys.path.insert(0, str(ROOT))
        from backend.devices import report
        r["torch"] = report()

    try:  # Linux only: MediaPipe dlopens libEGL/libGLESv2 at first face tracking, not at import time
        from backend.compat import linux_gl_problems, linux_gl_status
        r["system_libraries"] = linux_gl_status()
        r["problems"] += linux_gl_problems()
    except Exception:  # noqa: BLE001
        r["system_libraries"] = {}
    r["tools"] = {"ffmpeg": _ver(["ffmpeg", "-version"]), "ffprobe": _ver(["ffprobe", "-version"]),
                  "node": _ver(["node", "--version"]), "npm": _ver(["npm", "--version"])}
    if not r["tools"]["ffmpeg"] or not r["tools"]["ffprobe"]:
        r["problems"].append("ffmpeg/ffprobe not found on PATH (see docs/TROUBLESHOOTING.md)")

    spec = json.loads((ROOT / "configs" / "model_checksums.json").read_text())["models"]
    for name, m in spec.items():
        p = ROOT / "models" / m["file"]
        state = "missing" if not p.exists() else ("ok" if _sha(p) == m["sha256"] else "BAD HASH")
        r["models"][name] = {"required": m["required"], "state": state, "mb": round(m["bytes"] / 1e6, 2)}
        if m["required"] and state != "ok":
            r["problems"].append(f"required model '{name}' is {state}: run python scripts/fetch_models.py")

    dist = ROOT / "frontend" / "dist" / "index.html"
    r["frontend"] = {"built": dist.exists(), "node_modules": (ROOT / "frontend" / "node_modules").exists()}
    if not dist.exists():
        r["problems"].append("frontend not built: cd frontend && npm ci && npm run build")

    port = int(os.environ.get("PHANTOM_PORT", "8790"))
    r["ports"] = {str(port): _port(port)}

    av: dict = {"camera": "captured by the browser (Live Studio lists cameras after you allow access)",
                "microphone": "captured by the browser (Live Studio lists microphones after you allow access)"}
    if pk.get("sounddevice") and not str(pk["sounddevice"]).startswith("import error"):
        try:
            import sounddevice as sd
            devs = sd.query_devices()
            av["server_audio_inputs"] = sum(1 for d in devs if d["max_input_channels"] > 0)
            av["server_audio_outputs"] = sum(1 for d in devs if d["max_output_channels"] > 0)
        except Exception as exc:  # noqa: BLE001
            av["server_audio"] = f"unavailable ({type(exc).__name__}); only needed for routing info, not for capture"
    r["audio_video"] = av

    if deep and r["torch"] and r["models"].get("falcon", {}).get("state") == "ok":
        import numpy as np
        from backend.separation.falcon import FalconExtractor
        t = time.perf_counter()
        try:
            fx = FalconExtractor.shared("auto")
            load = time.perf_counter() - t
            a = (np.random.default_rng(0).standard_normal(32000) * 0.05).astype(np.float32)
            c = np.full((50, 96, 96), 107, np.uint8)
            fx.window(a, c)
            t = time.perf_counter()
            for _ in range(3):
                fx.window(a, c)
            r["falcon_smoke"] = {"device_used": fx.device, "load_s": round(load, 2),
                                 "ms_per_2s_window": round((time.perf_counter() - t) / 3 * 1000, 1),
                                 "warning": getattr(fx.runtime, "warning", None),
                                 "note": "synthetic input; checks that the model runs, not separation quality"}
        except Exception as exc:  # noqa: BLE001
            r["falcon_smoke"] = {"error": str(exc).splitlines()[0][:300]}
            r["problems"].append("Falcon failed to run: " + r["falcon_smoke"]["error"])
    return r


def _scrub(text: str) -> str:
    for s in {str(ROOT), str(Path.home()), os.environ.get("USER", ""), os.environ.get("USERNAME", ""),
              socket.gethostname()}:
        if s and len(s) > 2:
            text = text.replace(s, "<redacted>")
    return text


def main() -> int:
    deep, as_json = "--deep" in sys.argv, "--json" in sys.argv
    if VENV_PY.exists() and Path(sys.prefix).resolve() != VENV.resolve():
        return subprocess.call([str(VENV_PY), *sys.argv])
    r = collect(deep)
    if as_json:
        print(_scrub(json.dumps(r, indent=1)))
        return 1 if r["problems"] else 0
    lines = ["PHANTOM doctor", "=============="]
    for sec in ("phantom", "system", "python", "torch", "tools", "system_libraries", "models", "frontend", "ports",
                "audio_video",
                "falcon_smoke"):
        if sec not in r or not r[sec]:
            continue
        lines.append(f"\n[{sec}]")
        for k, v in r[sec].items():
            if isinstance(v, dict):
                v = ", ".join(f"{a}={b}" for a, b in v.items())
            lines.append(f"  {k:22s} {v}")
    lines.append("\n[result]")
    lines += [f"  PROBLEM: {p}" for p in r["problems"]] or ["  no problems found"]
    print(_scrub("\n".join(lines)))
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
