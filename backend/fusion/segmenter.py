"""Utterance segmentation on the extracted (selected-speaker) stream.

An energy voice-activity detector with an adaptive noise floor runs on 20 ms frames of the audio PHANTOM
plays for the selected person. It turns that stream into utterances:

* start: at least 120 ms voiced within 300 ms; 500 ms of pre-roll is kept so the first word is not clipped
* end:   ``hangover_s`` (default 0.8 s) without voice, or ``max_s`` (12 s), whichever first. While the utterance
  holds less than ``short_voiced_s`` of speech (typically just the wake word), the pause allowed is
  ``short_hangover_s`` (1.5 s): people pause after "Echo," and the physical test (2026-12-24) showed the wake
  word discarded as "too short" and the command that followed rejected for lacking it
* every utterance carries the selection epoch it was captured under; audio of a new epoch never joins an
  utterance of the old one (the old one is discarded, with the reason)
* half-duplex: while ``muted`` (ECHO is speaking, plus a tail) frames count as silence and an utterance in
  progress is discarded, so ECHO never hears its own reply
* gaps in the stream (skipped windows) longer than ``max_gap_s`` discard the utterance rather than glue
  two halves of a sentence together

The detector is deliberately simple and is not a speech classifier: a cough or a loud leak of another voice
can open an utterance. ECHO's parser then finds no command in it.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 320  # 20 ms


@dataclass
class VadConfig:
    abs_floor_db: float = -50.0   # never treat quieter frames as speech
    over_noise_db: float = 12.0   # speech must be this far above the tracked noise floor
    start_frames: int = 6         # voiced frames (of the last start_window) that open an utterance
    start_window: int = 15
    preroll_frames: int = 25      # 500 ms
    hangover_s: float = 0.8
    short_voiced_s: float = 0.8   # below this much speech, wait longer for the rest of the sentence
    short_hangover_s: float = 1.5
    tail_keep_s: float = 0.3      # silence kept after the last voiced frame
    min_voiced_s: float = 0.3
    max_s: float = 12.0
    max_gap_s: float = 0.6
    interim_every_s: float = 0.8


class UtteranceSegmenter:
    def __init__(self, emit, cfg: VadConfig | None = None):
        """emit(event: dict). Events: start, interim, final, discard (see module docstring)."""
        self.emit = emit
        self.cfg = cfg or VadConfig()
        self.noise_db = -60.0
        self.reset()

    def reset(self):
        self.frames: list[np.ndarray] = []   # frames of the open utterance (with pre-roll)
        self.recent: list[tuple[np.ndarray, bool]] = []  # last start_window frames while idle
        self.in_speech = False
        self.uid: str | None = None
        self.epoch: int | None = None
        self.track: int | None = None
        self.start_sample = 0
        self.next_sample: int | None = None
        self.silent_run = 0
        self.voiced = 0
        self.last_voiced_sample = 0
        self.since_interim = 0
        self.leftover = np.zeros(0, np.float32)

    # ------------------------------------------------------------------ input
    def feed(self, track: int, epoch: int, start: int, chunk: np.ndarray, muted: bool = False):
        c = self.cfg
        if self.epoch is not None and (epoch != self.epoch or track != self.track):
            self._discard("selection changed during the utterance")
            self.reset()
        if self.next_sample is not None and start != self.next_sample:
            gap = (start - self.next_sample) / SR
            if self.in_speech and abs(gap) > c.max_gap_s:
                self._discard(f"audio gap of {gap:.2f} s in the extracted stream")
            if abs(gap) > c.max_gap_s or gap < 0:
                self.reset()
        self.epoch, self.track = epoch, track
        x = np.concatenate([self.leftover, chunk.astype(np.float32)]) if len(self.leftover) else chunk.astype(np.float32)
        base = start - len(self.leftover)
        n = len(x) // FRAME
        self.leftover = x[n * FRAME:].copy()
        self.next_sample = start + len(chunk)
        if muted and self.in_speech:
            self._discard("ECHO was speaking (half-duplex)")
            self._close()
        for i in range(n):
            f = x[i * FRAME:(i + 1) * FRAME]
            self._frame(f, base + i * FRAME, muted)

    # ------------------------------------------------------------------ per frame
    def _frame(self, f: np.ndarray, at: int, muted: bool):
        c = self.cfg
        db = 20 * np.log10(np.sqrt(np.mean(f * f)) + 1e-9)
        # noise floor: falls quickly, rises slowly (about 1 dB/s), only from frames that are not voiced
        thr = max(c.abs_floor_db, self.noise_db + c.over_noise_db)
        voiced = (db > thr) and not muted
        if not voiced:
            self.noise_db = db if db < self.noise_db else self.noise_db + 0.02
        if not self.in_speech:
            self.recent.append((f, voiced))
            if len(self.recent) > max(c.start_window, c.preroll_frames):
                self.recent.pop(0)
            if sum(v for _, v in self.recent[-c.start_window:]) >= c.start_frames:
                pre = self.recent[-min(len(self.recent), c.preroll_frames):]
                self.frames = [g for g, _ in pre]
                self.in_speech = True
                self.uid = uuid.uuid4().hex[:10]
                self.start_sample = at + FRAME - len(self.frames) * FRAME
                self.voiced = sum(v for _, v in self.recent[-c.start_window:])
                self.silent_run = 0
                self.since_interim = 0
                self.last_voiced_sample = at + FRAME
                self.recent = []
                self.emit({"type": "start", "uid": self.uid, "epoch": self.epoch, "track": self.track,
                           "start_sample": self.start_sample})
            return
        self.frames.append(f)
        self.since_interim += 1
        if voiced:
            self.voiced += 1
            self.silent_run = 0
            self.last_voiced_sample = at + FRAME
        else:
            self.silent_run += 1
        dur = len(self.frames) * FRAME / SR
        hang = c.short_hangover_s if self.voiced * FRAME / SR < c.short_voiced_s else c.hangover_s
        if self.silent_run * FRAME / SR >= hang:
            self._finish("end of speech")
        elif dur >= c.max_s:
            self._finish("maximum utterance length")
        elif self.since_interim * FRAME / SR >= c.interim_every_s:
            self.since_interim = 0
            self.emit({"type": "interim", "uid": self.uid, "epoch": self.epoch, "track": self.track,
                       "pcm": np.concatenate(self.frames[-int(8 * SR / FRAME):])})

    def _finish(self, why: str):
        c = self.cfg
        keep = len(self.frames) - max(0, self.silent_run - int(c.tail_keep_s * SR / FRAME))
        pcm = np.concatenate(self.frames[:keep]) if keep > 0 else np.zeros(0, np.float32)
        voiced_s = self.voiced * FRAME / SR
        if voiced_s < c.min_voiced_s:
            self._discard(f"too short ({voiced_s:.2f} s voiced)")
        else:
            self.emit({"type": "final", "uid": self.uid, "epoch": self.epoch, "track": self.track, "pcm": pcm,
                       "start_sample": self.start_sample, "end_sample": self.start_sample + len(pcm),
                       "last_voiced_sample": self.last_voiced_sample, "voiced_s": round(voiced_s, 2), "why": why})
        self._close()

    def _discard(self, reason: str):
        if self.in_speech and self.uid:
            self.emit({"type": "discard", "uid": self.uid, "epoch": self.epoch, "track": self.track, "reason": reason})

    def _close(self):
        self.in_speech = False
        self.frames, self.recent = [], []
        self.uid = None
        self.silent_run = self.voiced = 0
