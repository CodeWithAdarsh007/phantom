"""Signal views computed from real audio: STFT spectrograms (dB) and waveform envelopes."""
from __future__ import annotations

import numpy as np

from backend.config import SAMPLE_RATE


def spectrogram_db(x: np.ndarray, n_fft: int = 512, hop: int = 160, max_frames: int = 1200,
                   floor_db: float = -90.0, rate: int = SAMPLE_RATE) -> tuple[np.ndarray, dict]:
    """Magnitude STFT in dBFS (Hann, 32 ms window, 10 ms hop), 0-8 kHz, clipped to [floor_db, 0].

    For long clips frames are max-pooled in time down to `max_frames` columns, so short events stay visible.
    Returns (freq_bins x frames int-ready array, metadata).
    """
    x = np.asarray(x, np.float32)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    win = np.hanning(n_fft).astype(np.float32)
    frames = x[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1)) / (win.sum() / 2)
    db = 20 * np.log10(mag + 1e-9)
    db = np.clip(db, floor_db, 0.0).T  # (freq, time)
    pool = int(np.ceil(db.shape[1] / max_frames)) if db.shape[1] > max_frames else 1
    if pool > 1:
        m = (db.shape[1] // pool) * pool
        db = db[:, :m].reshape(db.shape[0], -1, pool).max(axis=2)
    meta = {"n_fft": n_fft, "hop": hop, "rate": rate, "time_pool": pool, "frame_seconds": hop * pool / rate,
            "freq_max_hz": rate / 2, "floor_db": floor_db, "bins": int(db.shape[0]), "frames": int(db.shape[1]),
            "window": "hann"}
    return db, meta


def envelope(x: np.ndarray, points: int = 4000) -> np.ndarray:
    n = len(x)
    step = max(1, n // points)
    m = (n // step) * step
    blocks = x[:m].reshape(-1, step)
    return np.stack([blocks.min(axis=1), blocks.max(axis=1)], axis=1)
