"""Send an experiment's input clip through PHANTOM's ordinary HTTP upload, and measure the run.

Only ``input/composite.mov`` is uploaded, with the same form fields the Video Lab sends. The server never
receives a path, an experiment id or anything from references/. While the job runs, the server process's
resident memory is sampled at 10 Hz (psutil, by PID) for the peak figure.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from backend import config


def _multipart(fields: dict, file_field: str, file_path: Path) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'
                 f'Content-Type: video/quicktime\r\n\r\n'.encode() + file_path.read_bytes() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def submit(exp_dir: Path, base: str | None = None, name: str | None = None, poll_s: float = 0.1) -> dict:
    import psutil
    base = base or f"http://127.0.0.1:{(config.ROOT / 'runtime' / 'phantom.port').read_text().strip()}"
    pid = int((config.ROOT / "runtime" / "phantom.pid").read_text().strip())
    proc = psutil.Process(pid)
    meta = json.loads((exp_dir / "experiment.json").read_text())
    clip = exp_dir / meta["output"]["input_file"]
    body, ctype = _multipart({"name": name or f"CONTROLLED COMPOSITE · {meta['name']}", "max_speakers": "3",
                              "enhancement": "false", "av_offset_ms": "0", "device": "auto", "audio_channel": "mix"}, "file", clip)
    rss = {"peak": proc.memory_info().rss, "start": proc.memory_info().rss}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                rss["peak"] = max(rss["peak"], proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(poll_s)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    req = urllib.request.Request(base + "/api/sessions", data=body, method="POST", headers={"Content-Type": ctype, "Origin": base})
    with urllib.request.urlopen(req, timeout=600) as r:
        up = json.loads(r.read())
    t_up = time.perf_counter() - t0
    sid = up["session"]["id"]
    job = up.get("job")
    status = "cached" if up.get("cache_hit") else None
    while job and status is None:
        time.sleep(0.5)
        with urllib.request.urlopen(base + f"/api/jobs/{job['id']}", timeout=30) as r:
            j = json.loads(r.read())
        if j["status"] in ("done", "failed", "cancelled"):
            status = j["status"]
            job = j
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    with urllib.request.urlopen(base + f"/api/sessions/{sid}", timeout=30) as r:
        sess = json.loads(r.read())
    run = {"session": sid, "status": status, "cache_hit": bool(up.get("cache_hit")), "upload_seconds": round(t_up, 2),
           "wall_seconds_upload_to_ready": round(wall, 2),
           "server_rss_mb_before": round(rss["start"] / 2 ** 20, 1), "server_rss_mb_peak": round(rss["peak"] / 2 ** 20, 1),
           "rss_sampling": f"{poll_s * 1000:.0f} ms, psutil on the server PID (CPU-side resident memory; MPS driver memory not included)",
           "job": job}
    meta["session"] = sid
    meta["status"] = "processed" if status == "done" else f"processing {status}"
    meta["run"] = run
    (exp_dir / "experiment.json").write_text(json.dumps(meta, indent=1))
    return {"run": run, "session": sess}


if __name__ == "__main__":
    import sys
    out = submit(Path(sys.argv[1]))
    print(json.dumps(out["run"], indent=1))
