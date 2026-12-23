#!/usr/bin/env python3
"""Fetch the public research clips the SYNTHETIC benchmarks are built from (~26 MB transferred).

  * GRID audio-visual corpus (Cooke et al. 2006), CC BY 4.0, Zenodo record 3625687. Only the listed
    clips are read out of the per-speaker zip files with HTTP range requests (no full 1 GB downloads).
  * ESC-50 (Piczak 2015), CC BY-NC 3.0: six keyboard-typing and two vacuum clips, used as noise beds.

Files go to data/benchmark_sources/ (gitignored) and are never redistributed with PHANTOM.
Then run:  python -m backend.benchmarks.generator
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "benchmark_sources"
GRID_ZIP = "https://zenodo.org/records/3625687/files/{spk}.zip"
GRID_CLIPS = {
 "s1": [
  "bbaf2n.mpg",
  "bgbn9s.mpg",
  "brwa4p.mpg",
  "lbaq5s.mpg",
  "lgif1s.mpg",
  "lrwl5s.mpg",
  "pbap1a.mpg",
  "pgby5s.mpg",
  "prwd4n.mpg",
  "sbaa7a.mpg",
  "sgbj3a.mpg",
  "srin5s.mpg"
 ],
 "s11": [
  "bbae2n.mpg",
  "lbap4n.mpg",
  "pbab3a.mpg",
  "pwwx2n.mpg"
 ],
 "s2": [
  "bbaf1n.mpg",
  "bgbn7n.mpg",
  "brwa2s.mpg",
  "lbaq4s.mpg",
  "lgbz9n.mpg",
  "lrwl4s.mpg",
  "pbao8s.mpg",
  "pgby3n.mpg",
  "priv6a.mpg",
  "sbaa5p.mpg",
  "sgbj2a.mpg",
  "srin4s.mpg"
 ],
 "s20": [
  "bbad3n.mpg",
  "bgbf8a.mpg",
  "briq6a.mpg",
  "bwwz7p.mpg",
  "lgbe1p.mpg",
  "lrii3n.mpg",
  "lwwk4a.mpg",
  "pgav2s.mpg",
  "pria3n.mpg",
  "pwwc4a.mpg",
  "sgan2s.mpg",
  "srif3p.mpg"
 ],
 "s3": [
  "bbaf1s.mpg",
  "lbaq4p.mpg",
  "pbao8p.mpg",
  "sbag6n.mpg"
 ],
 "s4": [
  "bbae9n.mpg",
  "bgbh3p.mpg",
  "briz6a.mpg",
  "lbaq2s.mpg",
  "lgbz7n.mpg",
  "lrwl1n.mpg",
  "pbai4a.mpg",
  "pgbq9p.mpg",
  "priv2s.mpg",
  "sbaa1n.mpg",
  "sgbi9p.mpg",
  "srin2s.mpg"
 ],
 "s7": [
  "bbae6n.mpg",
  "lbaq1a.mpg",
  "pbai1a.mpg",
  "sbaa1a.mpg"
 ]
}
ESC50_RAW = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{name}"
ESC50_META = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
ESC50_CLIPS = ["1-100210-A-36.wav", "1-100210-B-36.wav", "1-137-A-32.wav", "1-53501-A-32.wav", "1-61212-A-32.wav", "1-62594-A-32.wav", "1-79711-A-32.wav", "1-84393-A-32.wav"]
UA = {"User-Agent": "phantom-benchmark-fetch"}


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP Range requests."""

    def __init__(self, url: str):
        self.url, self.pos, self.fetched = url, 0, 0
        self.size = int(_fetch(urllib.request.Request(url, method="HEAD", headers=UA))[1]["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"})
        data = _fetch(req)[0]
        b[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def _fetch(req: urllib.request.Request, attempts: int = 6) -> tuple:
    """GET/HEAD with retries: the public hosts (Zenodo, GitHub) occasionally time out mid-transfer."""
    import time
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read(), r.headers
        except (TimeoutError, OSError) as exc:
            if i == attempts - 1:
                raise
            wait = 2 ** i
            print(f"  network error ({type(exc).__name__}); retrying in {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def get(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_fetch(urllib.request.Request(url, headers=UA))[0])


def main() -> int:
    for spk, names in GRID_CLIPS.items():
        d = OUT / "grid" / spk
        missing = [n for n in names if not (d / n).is_file()]
        if not missing:
            print(f"GRID {spk}: {len(names)} clips present")
            continue
        f = HTTPRangeFile(GRID_ZIP.format(spk=spk))
        z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
        index = {Path(x).name: x for x in z.namelist() if x.endswith(".mpg") and not x.startswith("__MACOSX")}
        d.mkdir(parents=True, exist_ok=True)
        for n in missing:  # each clip is saved as soon as it is read, so a rerun resumes
            (d / n).write_bytes(z.read(index[n]))
        print(f"GRID {spk}: fetched {len(missing)} clips ({f.fetched / 1e6:.1f} MB transferred)")
    for n in ESC50_CLIPS:
        get(ESC50_RAW.format(name=n), OUT / "esc50" / n)
    get(ESC50_META, OUT / "esc50" / "esc50_meta.csv")
    print(f"ESC-50: {len(ESC50_CLIPS)} clips present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
