#!/usr/bin/env python3
"""Start PHANTOM on 127.0.0.1 (default port 8790) in the background and print its URL.

    python scripts/start.py              # background; log in runtime/server.log
    python scripts/start.py --open       # also open the dashboard in your browser
    python scripts/start.py --foreground # run in this terminal (Ctrl+C stops it)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv import ROOT, ensure_venv  # noqa: E402

RUN = ROOT / "runtime"


def healthy(port: str) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    ensure_venv()
    import psutil
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=os.environ.get("PHANTOM_PORT", "8790"))
    ap.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    ap.add_argument("--foreground", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    RUN.mkdir(exist_ok=True)
    pidf, portf = RUN / "phantom.pid", RUN / "phantom.port"
    if pidf.exists() and portf.exists():
        try:
            if psutil.pid_exists(int(pidf.read_text())) and healthy(portf.read_text().strip()):
                print(f"PHANTOM is already running: http://127.0.0.1:{portf.read_text().strip()}")
                return 0
        except ValueError:
            pass
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        print("The frontend is not built. Run: python scripts/setup.py   (or: cd frontend && npm ci && npm run build)")
        return 1
    cmd = [sys.executable, "-m", "backend.main", "--port", str(a.port)]
    if a.foreground:
        return subprocess.call(cmd, env={**os.environ, "PYTHONUTF8": "1"})
    portf.unlink(missing_ok=True)
    log = open(RUN / "server.log", "ab")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} if os.name == "nt" \
        else {"start_new_session": True}
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT, env=env, **kw)
    for _ in range(120):
        if proc.poll() is not None:
            break
        if portf.exists() and healthy(p := portf.read_text().strip()):
            if p != str(a.port):
                print(f"Port {a.port} was busy; using {p}.")
            url = f"http://127.0.0.1:{p}"
            print(f"PHANTOM running: {url}   (log: runtime/server.log · stop: python scripts/stop.py)")
            if a.open:
                webbrowser.open(url)
            return 0
        time.sleep(0.5)
    print("PHANTOM did not become healthy within 60 s. Last log lines:")
    print("\n".join((RUN / "server.log").read_text(errors="replace").splitlines()[-20:]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
