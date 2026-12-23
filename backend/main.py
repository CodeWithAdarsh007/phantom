"""Entry point: python -m backend.main [--port 8790]. Binds to 127.0.0.1 only."""
from __future__ import annotations

import argparse
import logging
import socket

from backend import config


def free_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 30)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # Same option uvicorn uses: connections left in TIME_WAIT by a just-stopped PHANTOM (browser
            # keep-alive) must not make the port look busy. A live listener still makes bind() fail.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((config.HOST, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port in {preferred}-{preferred + 29}")


def main():
    p = argparse.ArgumentParser(description="PHANTOM local server")
    p.add_argument("--port", type=int, default=config.PORT)
    p.add_argument("--strict-port", action="store_true", help="fail instead of choosing the next free port")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    port = args.port if args.strict_port else free_port(args.port)
    config.PORT = port
    # PID + port files let scripts/start.py, stop.py and doctor.py find *this* server and nothing else.
    import atexit
    import os
    run = config.ROOT / "runtime"
    run.mkdir(exist_ok=True)
    (run / "phantom.pid").write_text(str(os.getpid()))
    (run / "phantom.port").write_text(str(port))

    def _cleanup():
        for name in ("phantom.pid", "phantom.port"):
            f = run / name
            try:
                if name != "phantom.pid" or f.read_text().strip() == str(os.getpid()):
                    f.unlink()
            except OSError:
                pass
    atexit.register(_cleanup)
    import uvicorn
    from backend.api.app import create_app
    print(f"PHANTOM listening on http://{config.HOST}:{port}", flush=True)
    uvicorn.run(create_app(), host=config.HOST, port=port, log_level="warning", ws_max_size=8 * 1024 * 1024)


if __name__ == "__main__":
    main()
