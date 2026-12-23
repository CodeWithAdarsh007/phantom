"""Helper for the scripts: re-run the calling script with the project's .venv Python when needed."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_venv() -> None:
    """Re-execute the current script inside .venv (so `python scripts/x.py` works from any Python)."""
    if Path(sys.prefix).resolve() == (ROOT / ".venv").resolve():
        return
    if not VENV_PY.exists():
        try:  # already inside some other prepared environment (CI, conda, your own venv)
            import fastapi, psutil, torch  # noqa: F401
            return
        except ImportError:
            print("PHANTOM is not set up yet. Run:  python scripts/setup.py")
            raise SystemExit(1)
    raise SystemExit(subprocess.call([str(VENV_PY), *sys.argv]))
