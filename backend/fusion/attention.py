"""Attention controller: the single source of truth for *who* PHANTOM is listening to.

Every selection path (mouse click, keyboard, gesture, API) calls ``select``. Each change of the selected
person increments the selection epoch (owned by the live engine, so the audio chunks carry the same number).

Target states
  NONE              nobody selected; nothing is routed
  SELECTED          a face was chosen and the tracker has not confirmed it yet
  TRACKING          the selected face is visible and tracked
  TARGET_UNCERTAIN  the selected face is occluded or lost, or (optionally) the voice no longer matches the
                    enrolled reference. Routing to ECHO pauses. The selection is **never** moved to someone
                    else automatically: it recovers only if the tracker reacquires the *same* track, or a
                    person selects again.

Selection is attention routing, not authentication.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque

METHODS = ("mouse", "keyboard", "gesture", "api")
ROUTABLE = ("SELECTED", "TRACKING")


class AttentionController:
    def __init__(self, engine_select, on_change=None, clock=time.time):
        """engine_select(targets: list[int]) -> epoch. on_change(public_dict) after every change."""
        self._engine_select = engine_select
        self._on_change = on_change or (lambda pub: None)
        self._clock = clock
        self.lock = threading.RLock()
        self.require_voice_match = False
        self._reset()

    def _reset(self):
        self.session = uuid.uuid4().hex[:12]
        self.epoch = 0
        self.track: int | None = None
        self.method: str | None = None
        self.state = "NONE"
        self.reason = "nobody selected"
        self.since = self._clock()
        self.known: dict[int, str] = {}      # tracker id -> tracker status, from the latest frame
        self.voice_conflict: str | None = None
        self.history: deque = deque(maxlen=40)

    # ------------------------------------------------------------------ inputs
    def select(self, track: int | None, method: str) -> dict:
        if method not in METHODS:
            raise ValueError(f"unknown selection method {method!r}")
        with self.lock:
            if track is not None:
                track = int(track)
                st = self.known.get(track)
                if st is None or st == "LOST":
                    raise ValueError(f"face {track} is not in view")
            prev = self.track
            self.epoch = int(self._engine_select([] if track is None else [track]))
            self.track, self.method = track, method
            self.voice_conflict = None
            if track is None:
                self._set("NONE", "nobody selected")
            elif self.known.get(track) == "TRACKING":
                self._set("TRACKING", f"selected by {method}")
            else:
                self._set("SELECTED", f"selected by {method}; waiting for the tracker to confirm the face")
            self.history.appendleft({"t": round(self._clock(), 3), "epoch": self.epoch, "track": track,
                                     "previous": prev, "method": method})
            pub = self.public()
        self._on_change(pub)
        return pub

    def observe(self, faces: list[dict]) -> dict | None:
        """faces: the live engine's per-frame track list ({"id", "status", ...}). Returns public() on change."""
        with self.lock:
            self.known = {int(f["id"]): f.get("status", "TRACKING") for f in faces}
            if self.track is None:
                return None
            st = self.known.get(self.track, "LOST")
            before = (self.state, self.reason)
            if st == "TRACKING":
                if self.voice_conflict and self.require_voice_match:
                    self._set("TARGET_UNCERTAIN", self.voice_conflict)
                elif self.state != "TRACKING":
                    self._set("TRACKING", "same track reacquired" if self.state == "TARGET_UNCERTAIN" else "face tracked")
            elif st == "TENTATIVE":
                if self.state == "TRACKING":
                    self._set("TARGET_UNCERTAIN", "face tracking is unconfirmed")
            else:  # OCCLUDED or LOST
                self._set("TARGET_UNCERTAIN", f"selected face {st.lower()}: routing paused, not reassigned")
            if (self.state, self.reason) == before:
                return None
            pub = self.public()
        self._on_change(pub)
        return pub

    def voice_check(self, conflict: str | None) -> dict | None:
        """Result of the enrolled-voice comparison (None = no conflict). Pauses routing only if
        require_voice_match is on; otherwise it is reported and the decision stays with the person."""
        with self.lock:
            if conflict == self.voice_conflict:
                return None
            self.voice_conflict = conflict
            if conflict and self.require_voice_match and self.state in ROUTABLE:
                self._set("TARGET_UNCERTAIN", conflict)
            elif not conflict and self.state == "TARGET_UNCERTAIN" and self.known.get(self.track) == "TRACKING":
                self._set("TRACKING", "voice consistent with the enrolled reference again")
            pub = self.public()
        self._on_change(pub)
        return pub

    def end_session(self) -> str:
        """Clears the selection and history and starts a new session id (old utterances become stale)."""
        with self.lock:
            old = self.session
            self._engine_select([])
            self._reset()
            pub = self.public()
        self._on_change(pub)
        return old

    # ------------------------------------------------------------------ outputs
    def _set(self, state: str, reason: str):
        if state != self.state:
            self.since = self._clock()
        self.state, self.reason = state, reason

    def routable(self, session: str, epoch: int) -> str | None:
        with self.lock:
            if session != self.session or epoch != self.epoch:
                return f"stale: epoch {epoch}, current {self.epoch}"
            if self.track is None:
                return "nobody selected"
            if self.state not in ROUTABLE:
                return f"routing paused: {self.reason}"
        return None

    def public(self) -> dict:
        with self.lock:
            return {"session": self.session, "epoch": self.epoch, "track": self.track, "method": self.method,
                    "state": self.state, "reason": self.reason, "since": round(self.since, 3),
                    "require_voice_match": self.require_voice_match, "voice_conflict": self.voice_conflict,
                    "history": list(self.history)[:12]}
