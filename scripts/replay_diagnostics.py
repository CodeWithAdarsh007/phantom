"""Replay saved Fusion diagnostics through every speech backend ECHO has installed. Transcription only:
nothing is routed, no tool runs. Writes <dir>/replay.json and prints one line per utterance and backend.

    .venv/bin/python scripts/replay_diagnostics.py                      # latest data/diagnostics/<session>
    .venv/bin/python scripts/replay_diagnostics.py data/diagnostics/<session> [--echo http://127.0.0.1:8765]

Reading the result (per utterance):
  asr_input wrong on every backend, raw_mic right      -> extraction removed or damaged the words
  asr_input right on one backend, wrong on another     -> speech recognition
  asr_input starts mid-word / misses "Echo"            -> segmentation (listen to the WAV)
  transcript right but ECHO chose no / the wrong tool  -> command interpretation (see the saved ECHO trace)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from backend.fusion.diagnostics import ROOT as DIAG_ROOT  # noqa: E402
from backend.fusion.echo_client import EchoClient  # noqa: E402


def main():
    argv = sys.argv[1:]
    url = None
    if "--echo" in argv:
        k = argv.index("--echo")
        url = argv[k + 1]
        del argv[k:k + 2]
    if argv:
        d = Path(argv[0])
    else:
        dirs = sorted((p for p in DIAG_ROOT.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime) if DIAG_ROOT.is_dir() else []
        if not dirs:
            sys.exit(f"no diagnostics under {DIAG_ROOT} (switch DIAGNOSTICS on in Fusion Studio first)")
        d = dirs[-1]
    echo = EchoClient(url)
    backends = [b["name"] for b in echo.state().get("asr_backends") or [{"name": "whistle"}]]
    out = []
    for meta_p in sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime):
        if meta_p.name == "replay.json":
            continue
        meta = json.loads(meta_p.read_text())
        e = meta.get("echo") or {}
        rec = {"uid": meta["uid"], "epoch": meta["epoch"], "track": meta["track"], "seconds": meta["seconds"],
               "original": {k: e.get(k) for k in ("stt_model", "transcript", "routed", "reason", "tool")}, "replay": []}
        print(f"\n{meta['uid']}  face #{meta['track']} epoch {meta['epoch']}  {meta['seconds']} s  "
              f"original {e.get('stt_model')}: {e.get('transcript')!r} -> {e.get('tool') or e.get('reason')}")
        for audio in ("asr_input", "raw_mic"):
            f = (meta.get("files") or {}).get(audio)
            if not f or not (d / f).is_file():
                continue
            x = sf.read(d / f, dtype="float32")[0]
            for be in backends:
                for _ in range(50):
                    r = echo.transcribe(x, asr=be)
                    if not r.get("busy"):
                        break
                    time.sleep(0.1)
                rec["replay"].append({"audio": audio, "backend": be, "text": r.get("text"), "ms": r.get("ms"), "error": r.get("error")})
                print(f"   {audio:9} {be:15} {r.get('ms', 0) or 0:7.0f} ms  {r.get('text') or r.get('error')!r}")
        out.append(rec)
    (d / "replay.json").write_text(json.dumps({"dir": str(d), "backends": backends, "items": out}, indent=1, ensure_ascii=False))
    print(f"\n{len(out)} utterances -> {d / 'replay.json'}")


if __name__ == "__main__":
    main()
