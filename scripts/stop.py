#!/usr/bin/env python3
"""Stop the PHANTOM server started from this folder.

Only the process whose PID is in runtime/phantom.pid is signalled, and only if its command line is this
project's `backend.main` and its working directory is this folder. Nothing else is ever terminated.
"""
from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv import ROOT, ensure_venv  # noqa: E402


def main() -> int:
    ensure_venv()
    import psutil
    run = ROOT / "runtime"
    pidf, portf = run / "phantom.pid", run / "phantom.port"
    if not pidf.exists():
        print("PHANTOM is not running (no PID file).")
        return 0
    try:
        proc = psutil.Process(int(pidf.read_text().strip()))
        cmd = " ".join(proc.cmdline())
        cwd = Path(proc.cwd()).resolve()
    except (ValueError, psutil.NoSuchProcess):
        print("Stale PID file removed.")
        pidf.unlink(missing_ok=True); portf.unlink(missing_ok=True)
        return 0
    except psutil.AccessDenied:
        print("Cannot inspect the PID in runtime/phantom.pid; not touching it.")
        return 1
    if "backend.main" not in cmd or cwd != ROOT.resolve():
        print(f"PID {proc.pid} is not this PHANTOM server. Not touching it; removing the stale PID file.")
        pidf.unlink(missing_ok=True); portf.unlink(missing_ok=True)
        return 1
    proc.terminate()
    try:
        proc.wait(timeout=10)
        print("PHANTOM stopped.")
    except psutil.TimeoutExpired:
        print(f"PHANTOM did not exit within 10 s; killing PID {proc.pid} (this project's server only).")
        proc.kill()
    pidf.unlink(missing_ok=True); portf.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
