# CLAUDE.md

Read [AGENTS.md](AGENTS.md): it is the shared guide for every coding agent and applies to Claude Code in full.

Claude-specific notes:

* Run commands with the project venv (`.venv/bin/python`, or `.venv\Scripts\python` on Windows), not the
  system Python.
* Before you claim a hardware backend works, show the `python scripts/doctor.py --deep` output from that
  machine. Hosted CI runners have no GPU.
* Do not start long benchmarks (`scripts/benchmark.py` without `quick`, ~25 min) unless asked.
* Stop only the PHANTOM server you started (`python scripts/stop.py`). Never kill other processes.
