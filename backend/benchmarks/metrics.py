"""Objective metrics. Only valid where a sample-aligned clean reference exists (synthetic mixtures)."""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Scale-invariant SDR in dB (Le Roux et al., 2019). Both signals are mean-removed."""
    n = min(len(estimate), len(reference))
    est = np.asarray(estimate[:n], np.float64) - np.mean(estimate[:n])
    ref = np.asarray(reference[:n], np.float64) - np.mean(reference[:n])
    ref_energy = np.dot(ref, ref) + EPS
    alpha = np.dot(est, ref) / ref_energy
    target = alpha * ref
    noise = est - target
    return float(10 * np.log10((np.dot(target, target) + EPS) / (np.dot(noise, noise) + EPS)))


def projection_breakdown(estimate: np.ndarray, target: np.ndarray, interferers: list[np.ndarray],
                         noise: np.ndarray | None = None) -> dict:
    """Least-squares decomposition of the estimate onto [target, interferers..., noise].

    Returns the energy share of each component and the residual (artefacts). This gives a
    leakage figure per interfering speaker: how much of speaker j is still audible in the
    estimate for speaker i, relative to the target component.
    """
    n = min([len(estimate), len(target)] + [len(x) for x in interferers] + ([len(noise)] if noise is not None else []))
    cols = [target[:n]] + [x[:n] for x in interferers] + ([noise[:n]] if noise is not None else [])
    A = np.stack([np.asarray(c, np.float64) for c in cols], axis=1)
    y = np.asarray(estimate[:n], np.float64)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    parts = A * coef
    resid = y - parts.sum(axis=1)
    e = lambda v: float(np.dot(v, v)) + EPS
    t_e = e(parts[:, 0])
    out = {
        "target_gain": float(coef[0]),
        "interferer_leakage_db": [float(10 * np.log10(e(parts[:, 1 + j]) / t_e)) for j in range(len(interferers))],
        "artifact_db": float(10 * np.log10(e(resid) / t_e)),
    }
    if noise is not None:
        out["noise_db"] = float(10 * np.log10(e(parts[:, -1]) / t_e))
    return out


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + EPS))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if len(x) else 0.0


def clipped_fraction(x: np.ndarray, threshold: float = 0.999) -> float:
    return float(np.mean(np.abs(x) >= threshold)) if len(x) else 0.0


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a = a[:n] - a[:n].mean()
    b = b[:n] - b[:n].mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


def speech_activity(x: np.ndarray, rate: int = 16000, frame_ms: int = 20, floor_db: float = -45.0) -> np.ndarray:
    """Energy-based activity per frame, relative to the clip's loudest frame. A display aid, not a VAD model."""
    hop = int(rate * frame_ms / 1000)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, bool)
    frames = x[: n * hop].reshape(n, hop)
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return db > (db.max() + floor_db)
