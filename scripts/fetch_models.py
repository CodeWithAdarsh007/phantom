#!/usr/bin/env python3
"""Download PHANTOM's model files from their pinned URLs and verify each SHA-256.

  python scripts/fetch_models.py            # core models only (~51 MB): Falcon, face landmarker, YuNet
  python scripts/fetch_models.py --all      # + optional WeSpeaker, DeepFilterNet3 (macOS arm64), TIGER, hand landmarker (~63 MB)
  python scripts/fetch_models.py --verify   # check what is on disk, download nothing
  python scripts/fetch_models.py --whisper  # optional transcripts: Whisper small (~480 MB, Hugging Face cache)

Nothing is executed from the downloads. A file whose hash does not match is deleted, never used.
Uses only the Python standard library, except --whisper (huggingface_hub, installed by setup).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import urllib.request
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs" / "model_checksums.json").read_text())["models"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, m: dict) -> bool:
    dest = ROOT / "models" / m["file"]
    if dest.is_file() and sha256(dest) == m["sha256"]:
        print(f"  ok        {name:16s} {m['bytes'] / 1e6:6.1f} MB (already present, hash verified)")
        return True
    if m.get("platform") == "darwin-arm64" and not (sys.platform == "darwin" and platform.machine() == "arm64"):
        print(f"  skipped   {name:16s} prebuilt binary is macOS arm64 only (see docs/MODEL_REGISTRY.md)")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  download  {name:16s} {m['bytes'] / 1e6:6.1f} MB  {m['url']}")
    req = urllib.request.Request(m["url"], headers={"User-Agent": "phantom-setup"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            print(f"\r            {got / 1e6:6.1f} / {m['bytes'] / 1e6:.1f} MB", end="", flush=True)
    print()
    h = sha256(tmp)
    if h != m["sha256"]:
        tmp.unlink(missing_ok=True)
        print(f"  FAILED    {name}: SHA-256 {h[:16]}… does not match the pinned {m['sha256'][:16]}… — file discarded")
        return False
    tmp.replace(dest)
    if m.get("executable"):
        os.chmod(dest, 0o755)
    print(f"  verified  {name}")
    return True


WHISPER_REPO = "Systran/faster-whisper-small"
WHISPER_TESTED_REVISION = "536b0662742c02347bc0e980a01041f333bce120"  # MIT; the revision PHANTOM was tested with
WHISPER_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def fetch_whisper() -> bool:
    """faster-whisper loads 'small' from the Hugging Face cache by its main branch, offline. Fetch it once."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download
    print(f"  fetching  whisper-small ({WHISPER_REPO}, ~480 MB, MIT) into the Hugging Face cache")
    path = snapshot_download(WHISPER_REPO, allow_patterns=WHISPER_FILES)
    rev = Path(path).name
    print(f"  ok        whisper-small at revision {rev[:12]}"
          + ("" if rev == WHISPER_TESTED_REVISION else f" (PHANTOM was tested with {WHISPER_TESTED_REVISION[:12]})"))
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="include optional models")
    ap.add_argument("--verify", action="store_true", help="only verify files on disk")
    ap.add_argument("--experiments", action="store_true",
                    help="also fetch the person segmenter used by the controlled-composite generator")
    ap.add_argument("--whisper", action="store_true", help="also fetch Whisper small for transcripts (~480 MB)")
    a = ap.parse_args()
    bad = 0
    if a.whisper and not a.verify:
        try:
            fetch_whisper()
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED    whisper-small: {exc}")
    for name, m in SPEC.items():
        exp = m.get("group") == "experiments"
        if exp and not a.experiments and not (a.verify and (ROOT / "models" / m["file"]).exists()):
            continue
        if not exp and not m["required"] and not a.all and not a.verify:
            continue
        if a.verify:
            p = ROOT / "models" / m["file"]
            ok = p.is_file() and sha256(p) == m["sha256"]
            print(f"  {'ok' if ok else ('MISSING' if not p.exists() else 'BAD HASH'):9s} {name:16s} {'required' if m['required'] else 'optional'}")
            bad += (not ok) and m["required"]
            continue
        try:
            bad += (not fetch(name, m)) and m["required"]
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED    {name}: {exc}")
            bad += m["required"]
    if bad:
        print(f"{bad} required model file(s) missing or invalid.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
