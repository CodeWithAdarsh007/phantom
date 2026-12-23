#!/usr/bin/env python3
"""Regenerate the SYNTHETIC benchmark data and every results file in artifacts/benchmarks/.

Needs the benchmark sources (python scripts/fetch_benchmark_sources.py, ~26 MB from the official GRID and
ESC-50 hosts) and the optional models (python scripts/setup.py --all).

    python scripts/benchmark.py          all suites (~25 min on an Apple M4, incl. a 10 min sustained live run)
    python scripts/benchmark.py quick    scenarios + baselines only
"""
from __future__ import annotations

import subprocess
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
    py = [sys.executable, "-m"]
    steps = [] if (ROOT / "data" / "benchmarks" / "S01_one_speaker").is_dir() else ["backend.benchmarks.generator"]
    steps += ["backend.benchmarks.runner", "backend.benchmarks.baselines"]
    if "quick" not in sys.argv[1:]:
        steps += ["backend.benchmarks.ablation", "backend.benchmarks.live_bench", "backend.benchmarks.hardware"]
    for s in steps:
        print(f"\n== {s}", flush=True)
        subprocess.run(py + [s], cwd=ROOT, check=True)
    print("Results: artifacts/benchmarks/*.json (also shown in the Benchmark Arena page)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
