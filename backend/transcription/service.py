"""Optional selected-speaker transcription with faster-whisper (CTranslate2, CPU, int8).

Whisper "small" is multilingual (incl. Hindi). Its weights are not part of setup: fetch them once with
`python scripts/fetch_models.py --whisper` (~480 MB, Hugging Face cache). At runtime it is loaded offline,
only when a transcript is requested, and released afterwards.

Every segment keeps Whisper's own avg_logprob and no_speech_prob; segments below thresholds are
marked uncertain. Nothing is invented: an empty result stays empty.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np

from backend.media.io import read_wav
from backend.storage import sessions as store

_model = None
_lock = threading.Lock()
MODEL_NAME = "small"


def _load(model: str = MODEL_NAME):
    global _model
    with _lock:
        if _model is None or _model[0] != model:
            os.environ["HF_HUB_OFFLINE"] = "1"
            from faster_whisper import WhisperModel
            t = time.perf_counter()
            try:
                wm = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=4)
            except Exception as exc:  # noqa: BLE001 - missing from the offline cache
                raise RuntimeError(f"Whisper {model} is not downloaded. Run: python scripts/fetch_models.py --whisper "
                                   f"(~480 MB). Details: {str(exc).splitlines()[0][:160]}") from exc
            _model = (model, wm, time.perf_counter() - t)
        return _model


def release():
    global _model
    with _lock:
        _model = None


def transcribe_array(x: np.ndarray, language: str | None = None, model: str = MODEL_NAME) -> dict:
    """Per-segment uncertainty comes from that segment's own word probabilities. faster-whisper's
    avg_logprob / no_speech_prob are computed once per 30 s decoding window and shared by every segment
    in it, so they are kept only as window-level context, never as a per-segment confidence."""
    name, m, load_s = _load(model)
    t = time.perf_counter()
    segs, info = m.transcribe(np.ascontiguousarray(x, np.float32), language=language, beam_size=1, temperature=0.0,
                              condition_on_previous_text=False, vad_filter=True, word_timestamps=True)
    out = []
    for s in segs:
        words = list(s.words or [])
        probs = [w.probability for w in words]
        mean_p = float(np.mean(probs)) if probs else None
        low = [w.word.strip() for w in words if w.probability < 0.4]
        uncertain = (mean_p is not None and mean_p < 0.6) or s.no_speech_prob > 0.5 or s.compression_ratio > 2.4
        out.append({"start": round(words[0].start if words else s.start, 2), "end": round(words[-1].end if words else s.end, 2),
                    "text": s.text.strip(), "word_prob_mean": None if mean_p is None else round(mean_p, 3),
                    "low_confidence_words": low, "window_avg_logprob": round(s.avg_logprob, 3),
                    "window_no_speech_prob": round(s.no_speech_prob, 3), "uncertain": bool(uncertain)})
    return {"segments": out, "language": info.language, "language_probability": round(info.language_probability, 3),
            "model": f"whisper-{name} (faster-whisper int8, CPU)", "seconds": round(time.perf_counter() - t, 2),
            "load_seconds": round(load_s, 2),
            "confidence_note": "word_prob_mean = mean Whisper word probability of the segment (uncalibrated); "
                               "window_* values are shared by all segments decoded in the same 30 s window."}


def transcribe_session(sid: str, speakers: list[int], language: str | None = None, model: str = MODEL_NAME,
                       progress=None, cancel=None) -> dict:
    d = store.session_dir(sid)
    meta = store.load(sid)
    out_dir = d / "transcripts"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "transcripts.json"
    existing = json.loads(path.read_text()) if path.is_file() else {"speakers": {}}
    sim = (meta.get("identity") or {}).get("timeline")
    for i, idx in enumerate(speakers):
        if cancel and cancel():
            raise RuntimeError("Cancelled")
        if progress:
            progress({"stage": "transcribe", "progress": i / max(1, len(speakers)), "text": f"Speaker {idx:02d}"})
        x, _ = read_wav(d / "audio" / f"speaker_{idx:02d}.wav")
        r = transcribe_array(x, language, model)
        # attach identity verification of the overlapping 3 s segment(s): words heard in a segment
        # whose voiceprint check failed are flagged as possibly another person's speech
        if sim and idx - 1 < len(sim):
            rows = sim[idx - 1]
            for seg in r["segments"]:
                states = [row["state"] for row in rows if row["t0"] < seg["end"] and row["t0"] + 3.0 > seg["start"]]
                seg["identity"] = "MISMATCH" if "MISMATCH" in states else "UNCERTAIN" if "UNCERTAIN" in states else (
                    "VERIFIED" if "VERIFIED" in states else "UNKNOWN")
        existing["speakers"][str(idx)] = r
    existing["note"] = ("Machine transcription of PHANTOM's extracted tracks. Leakage from other speakers can appear; "
                        "segments flagged uncertain or identity MISMATCH should not be attributed with confidence.")
    path.write_text(json.dumps(existing, indent=1, ensure_ascii=False))
    meta["transcripts"] = {"speakers": sorted(existing["speakers"].keys()), "model": model}
    store.save(meta)
    release()
    return existing
