"""Speaker continuity state machine (per speaker channel).

Inputs each update (~every 0.5 s hop):
  visual      tracker status: TENTATIVE | TRACKING | OCCLUDED | LOST
  active      the channel's extracted audio is above the activity threshold
  voice       optional verification result {score, best, margin} against session voiceprints

States: DETECTED, TRACKING, ACTIVE, SILENT, OCCLUDED, VOICE_LOCKED, UNCERTAIN, LOST.

Rules (thresholds in StatePolicy):
  * Visible face: ACTIVE / SILENT by audio activity with hold time (no flicker).
  * Voice verification that points to *another* speaker, twice in a row, forces UNCERTAIN —
    the channel is never silently relabelled as someone else.
  * Face not visible: OCCLUDED; if the held-crop output keeps matching this speaker's voiceprint
    for `lock_confirm` checks, VOICE_LOCKED (continuity by voice only, and labelled as such).
    Low or ambiguous scores -> UNCERTAIN; nothing confirming for `lost_after_s` -> LOST.
"""
from __future__ import annotations

from dataclasses import dataclass, field

STATES = ("DETECTED", "TRACKING", "ACTIVE", "SILENT", "OCCLUDED", "VOICE_LOCKED", "UNCERTAIN", "LOST")


@dataclass
class StatePolicy:
    activity_hold_s: float = 1.0
    verify_threshold: float = 0.45  # cosine to own voiceprint to count as "this speaker"
    verify_margin: float = 0.08  # lead over the next best voiceprint
    lock_confirm: int = 2
    mismatch_confirm: int = 2
    lost_after_s: float = 4.0
    score_smoothing: float = 0.5  # EMA weight of the newest score


@dataclass
class SpeakerState:
    speaker: int
    state: str = "DETECTED"
    since: float = 0.0
    last_active: float = -1e9
    last_visible: float = -1e9
    score_ema: float | None = None
    lock_hits: int = 0
    mismatch_hits: int = 0
    history: list[tuple[float, str]] = field(default_factory=list)

    def public(self) -> dict:
        return {"speaker": self.speaker, "state": self.state, "since": round(self.since, 2),
                "voice_score": None if self.score_ema is None else round(self.score_ema, 3)}


class ContinuityEngine:
    def __init__(self, policy: StatePolicy | None = None):
        self.policy = policy or StatePolicy()
        self.speakers: dict[int, SpeakerState] = {}

    def _set(self, s: SpeakerState, state: str, t: float):
        if s.state != state:
            s.state, s.since = state, t
            s.history.append((round(t, 2), state))
            if len(s.history) > 200:
                del s.history[:50]

    def update(self, speaker: int, t: float, visual: str, active: bool, voice: dict | None = None) -> SpeakerState:
        p = self.policy
        s = self.speakers.get(speaker)
        if s is None:
            s = self.speakers[speaker] = SpeakerState(speaker=speaker, since=t)
            s.history.append((round(t, 2), "DETECTED"))
        if active:
            s.last_active = t
        verified = mismatch = False
        if voice is not None and voice.get("score") is not None:
            sc = float(voice["score"])
            s.score_ema = sc if s.score_ema is None else (1 - p.score_smoothing) * s.score_ema + p.score_smoothing * sc
            own_best = voice.get("best") in (None, speaker)
            margin = float(voice.get("margin", 1.0))
            verified = own_best and s.score_ema >= p.verify_threshold and margin >= p.verify_margin
            mismatch = (not own_best) and margin >= p.verify_margin
            s.mismatch_hits = s.mismatch_hits + 1 if mismatch else 0
            s.lock_hits = s.lock_hits + 1 if verified else 0
        if visual in ("TRACKING",):
            s.last_visible = t
            if s.mismatch_hits >= p.mismatch_confirm:
                self._set(s, "UNCERTAIN", t)
                return s
            if s.state == "DETECTED" and t - s.since < 0.2:
                return s
            speaking = (t - s.last_active) <= p.activity_hold_s
            self._set(s, "ACTIVE" if speaking else "SILENT", t)
            return s
        if visual == "TENTATIVE":
            self._set(s, "DETECTED", t)
            return s
        # face not visible (OCCLUDED or LOST in the tracker)
        unseen = t - s.last_visible
        if s.mismatch_hits >= p.mismatch_confirm:
            self._set(s, "UNCERTAIN", t)
        elif s.lock_hits >= p.lock_confirm:
            self._set(s, "VOICE_LOCKED", t)
        elif unseen > p.lost_after_s:
            self._set(s, "LOST", t)
        elif s.state in ("VOICE_LOCKED",) and not verified and voice is not None:
            self._set(s, "UNCERTAIN", t)
        elif s.state not in ("UNCERTAIN", "VOICE_LOCKED"):
            self._set(s, "OCCLUDED", t)
        return s

    def snapshot(self) -> list[dict]:
        return [s.public() for s in self.speakers.values()]
