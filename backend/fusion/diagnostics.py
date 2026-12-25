"""Fusion diagnostic recording (EP.006 ASR / command-reliability study). OFF by default.

When the user switches it on in Fusion Studio, every final utterance of the selected person is saved locally:

  <dir>/<uid>_asr_input.wav     the exact waveform sent to speech recognition (PHANTOM-extracted, 16 kHz float)
  <dir>/<uid>_raw_mic.wav       the unprocessed microphone over the same samples (every voice in the room)
  <dir>/<uid>.json              selected face, epoch, segmentation, transcript, wake-word result, ECHO's trace
                                (recognised text, router, tool, decision, rejection reason), the tool's actual
                                result, latencies
  <dir>/events.jsonl            discarded utterances (reason, length) and setting changes

Nothing is written while it is off, and switching it off (or END SESSION) stops writing; files already saved
stay where they are until the user deletes them (the folder is shown in the dashboard). <dir> is under
data/diagnostics/, which git ignores. These are recordings of people: keep them private.

The saved WAVs can be replayed through every installed ASR backend (Fusion Studio "replay", or
scripts/replay_diagnostics.py), which separates extraction, segmentation and recognition errors.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.config import DATA_DIR, SAMPLE_RATE

ROOT = DATA_DIR / "diagnostics"
UID_RX = re.compile(r"[0-9a-f]{1,32}")


class DiagRecorder:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.dir: Path | None = None
        self.count = 0
        self.last_uid: str | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.dir is not None

    def start(self, session: str | None) -> Path:
        with self._lock:
            if self.dir is None:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                self.dir = self.root / f"{stamp}_{session or 'nosession'}"
                self.dir.mkdir(parents=True, exist_ok=True)
                self.count = 0
            return self.dir

    def stop(self) -> Path | None:
        with self._lock:
            d, self.dir = self.dir, None
            return d

    def _event(self, obj: dict):
        if self.dir is None:
            return
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), **obj}) + "\n")

    def discard(self, ev: dict):
        with self._lock:
            self._event({"event": "discard", **{k: ev.get(k) for k in ("uid", "epoch", "track", "reason")}})

    def note(self, **kw):
        with self._lock:
            self._event({"event": "note", **kw})

    def final(self, ev: dict, raw: np.ndarray | None, settings: dict):
        """Called when the segmenter closes an utterance, before it is sent anywhere."""
        with self._lock:
            if self.dir is None:
                return
            uid = ev["uid"]
            sf.write(self.dir / f"{uid}_asr_input.wav", np.asarray(ev["pcm"], np.float32), SAMPLE_RATE, subtype="FLOAT")
            if raw is not None:
                sf.write(self.dir / f"{uid}_raw_mic.wav", np.asarray(raw, np.float32), SAMPLE_RATE, subtype="FLOAT")
            meta = {"uid": uid, "saved_at": time.time(), "session": ev.get("session"), "epoch": ev["epoch"],
                    "track": ev["track"], "start_sample": ev["start_sample"], "end_sample": ev["end_sample"],
                    "seconds": round(len(ev["pcm"]) / SAMPLE_RATE, 2), "voiced_s": ev.get("voiced_s"), "why_closed": ev.get("why"),
                    "rms": round(float(np.sqrt(np.mean(np.square(ev["pcm"])))) if len(ev["pcm"]) else 0.0, 5),
                    "peak": round(float(np.max(np.abs(ev["pcm"]))) if len(ev["pcm"]) else 0.0, 4),
                    "settings": {k: settings.get(k) for k in ("asr", "asr_backend", "half_duplex")},
                    "files": {"asr_input": f"{uid}_asr_input.wav", "raw_mic": f"{uid}_raw_mic.wav" if raw is not None else None}}
            (self.dir / f"{uid}.json").write_text(json.dumps(meta, indent=1))
            self.count += 1
            self.last_uid = uid

    def result(self, uid: str, out: dict):
        """ECHO's answer for that utterance (or why it was not sent)."""
        with self._lock:
            if self.dir is None:
                return
            p = self.dir / f"{uid}.json"
            if not p.is_file():
                return
            meta = json.loads(p.read_text())
            meta["echo"] = {k: out.get(k) for k in ("sent", "routed", "reason", "ignored", "transcript", "stt_model", "tool", "ok",
                                                   "reply", "result", "trace", "latency")}
            p.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))

    def load(self, uid: str | None = None) -> tuple[dict, np.ndarray, np.ndarray | None] | None:
        """(meta, asr_input, raw_mic) of a saved utterance (default: the last one) in the current or latest folder."""
        d = self.dir or self.latest_dir()
        if d is None:
            return None
        uid = uid or self.last_uid
        if uid is not None and not UID_RX.fullmatch(str(uid)):
            return None  # utterance ids are short hex strings; anything else (e.g. "../x") is not a saved utterance
        if uid is None:
            metas = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime)
            if not metas:
                return None
            uid = metas[-1].stem
        p = d / f"{uid}.json"
        if not p.is_file():
            return None
        meta = json.loads(p.read_text())
        x = sf.read(d / meta["files"]["asr_input"], dtype="float32")[0]
        raw = sf.read(d / meta["files"]["raw_mic"], dtype="float32")[0] if meta["files"].get("raw_mic") else None
        return meta, x, raw

    def latest_dir(self) -> Path | None:
        if not self.root.is_dir():
            return None
        dirs = sorted((p for p in self.root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        return dirs[-1] if dirs else None

    def public(self) -> dict:
        return {"active": self.active, "dir": str(self.dir) if self.dir else None, "count": self.count, "last_uid": self.last_uid}
