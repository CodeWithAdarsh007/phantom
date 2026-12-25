"""Loopback HTTP client for ECHO's PHANTOM bridge.

ECHO runs separately (project-echo, ``./start.sh``, http://127.0.0.1:8765). Only loopback addresses are
accepted: participant audio and transcripts never leave this machine through this client.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

import numpy as np

DEFAULT_URL = "http://127.0.0.1:8765"


class EchoUnavailable(RuntimeError):
    pass


class EchoClient:
    def __init__(self, base_url: str | None = None):
        url = (base_url or os.environ.get("PHANTOM_ECHO_URL") or DEFAULT_URL).rstrip("/")
        host = urlparse(url).hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("ECHO must be a loopback address: PHANTOM never sends participant audio off this machine")
        self.base = url
        self.last_error: str | None = None
        self.last_ok: float | None = None

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 2.0) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  loopback only (checked above)
                out = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode(errors="replace")
            self.last_error = f"HTTP {exc.code}: {detail}"
            raise EchoUnavailable(self.last_error) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise EchoUnavailable(self.last_error) from exc
        self.last_ok, self.last_error = time.time(), None
        return out

    @staticmethod
    def _pcm(x: np.ndarray) -> str:
        return base64.b64encode(np.asarray(x, "<f4").tobytes()).decode()

    def attention(self, session: str, epoch: int, track: int | None, method: str | None, state: str) -> dict:
        return self._call("POST", "/api/phantom/attention",
                          {"session": session, "epoch": epoch, "track": track, "method": method, "state": state})

    def utterance(self, session: str, epoch: int, track: int, pcm: np.ndarray, uid: str, **options) -> dict:
        """options: allow_discord (bool, default off for the demo), asr (backend name), diagnostic (bool)."""
        return self._call("POST", "/api/phantom/utterance",
                          {"session": session, "epoch": epoch, "track": track, "pcm_b64": self._pcm(pcm),
                           "sample_rate": 16000, "utterance_id": uid, **options}, timeout=60.0)

    def transcribe(self, pcm: np.ndarray, fallback: bool = False, asr: str | None = None) -> dict:
        return self._call("POST", "/api/phantom/transcribe",
                          {"pcm_b64": self._pcm(pcm), "sample_rate": 16000, "fallback": fallback,
                           **({"asr": asr} if asr else {})}, timeout=30.0)

    def select_asr(self, backend: str, preload: bool = True) -> dict:
        """Preload ECHO's speech backend for PHANTOM's utterances (loading Whisper takes a few seconds once)."""
        return self._call("POST", "/api/phantom/asr", {"backend": backend, "preload": preload}, timeout=120.0)

    def state(self) -> dict:
        return self._call("GET", "/api/phantom/state", timeout=1.0)

    def end(self, session: str) -> dict:
        return self._call("POST", "/api/phantom/end", {"session": session})
