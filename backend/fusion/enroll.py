"""Optional voice enrollment, with consent, kept in memory only.

A participant who agrees speaks alone for a few seconds while their face is selected. PHANTOM takes that
stretch of the *raw microphone* (only they are speaking), embeds it with WeSpeaker ResNet34-LM and keeps the
embedding in this process's memory, keyed by the face's track id. Nothing is written to disk, the reference is
never adapted afterwards, and "clear" / "end session" delete it.

What the numbers mean: cosine similarity between WeSpeaker embeddings of the selected speaker's *extracted*
audio and each enrolled reference. They are uncalibrated similarity scores, not probabilities and not
identity verification: extracted audio carries leakage and artefacts, and short or quiet stretches score
lower. They are useful for one thing: noticing that the extracted voice now looks more like a *different*
enrolled person than like the selected one.
"""
from __future__ import annotations

import threading
import time

import numpy as np

SR = 16000


def active_seconds(x: np.ndarray, floor_db: float = -45.0) -> float:
    n = len(x) // 320
    if n == 0:
        return 0.0
    f = x[: n * 320].reshape(n, 320)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)
    return float((db > floor_db).sum() * 320 / SR)


def active_only(x: np.ndarray, floor_db: float = -45.0) -> np.ndarray:
    n = len(x) // 320
    f = x[: n * 320].reshape(n, 320)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)
    return f[db > floor_db].reshape(-1)


class Enrollment:
    MIN_ACTIVE_S = 1.5

    def __init__(self):
        self.lock = threading.Lock()
        self.refs: dict[int, dict] = {}
        self.conflicts = 0

    def add(self, track: int, raw: np.ndarray, embedder) -> dict:
        act = active_seconds(raw)
        if act < self.MIN_ACTIVE_S:
            raise ValueError(f"only {act:.1f} s of speech heard; the selected person should talk alone for the whole recording")
        e = embedder.embed(active_only(raw))
        with self.lock:
            self.refs[int(track)] = {"emb": e, "speech_s": round(act, 1), "t": time.time()}
        return {"track": int(track), "speech_s": round(act, 1)}

    def clear(self, track: int | None = None):
        with self.lock:
            if track is None:
                self.refs.clear()
            else:
                self.refs.pop(int(track), None)
            self.conflicts = 0

    def compare(self, emb: np.ndarray, selected: int) -> dict:
        """Cosine similarity of an extracted-audio embedding to each reference, and whether the selected
        person's reference is beaten by another reference (two checks in a row -> conflict)."""
        from backend.identity.embedder import cosine
        with self.lock:
            sims = {t: round(float(cosine(emb, r["emb"])), 3) for t, r in self.refs.items()}
        own = sims.get(selected)
        others = {t: s for t, s in sims.items() if t != selected}
        best_other = max(others.items(), key=lambda kv: kv[1]) if others else None
        conflict = None
        if own is not None and best_other is not None and best_other[1] > own + 0.05:
            self.conflicts += 1
            if self.conflicts >= 2:
                conflict = (f"extracted voice is closer to face {best_other[0]}'s enrolled reference "
                            f"({best_other[1]:.2f}) than to face {selected}'s ({own:.2f})")
        else:
            self.conflicts = 0
        return {"similarity": {str(k): v for k, v in sims.items()}, "selected": selected, "own": own,
                "margin": None if own is None or best_other is None else round(own - best_other[1], 3),
                "conflict": conflict, "label": "WeSpeaker cosine similarity, uncalibrated (not a probability)"}

    def public(self) -> dict:
        with self.lock:
            return {"enrolled": [{"track": t, "speech_s": r["speech_s"], "t": round(r["t"], 1)} for t, r in self.refs.items()],
                    "storage": "memory only; cleared on clear or end session"}
