"""WeSpeaker ResNet34-LM speaker embeddings (ONNX, CPU) and session identity verification.

Embeddings verify *who* a track sounds like; they cannot extract a voice. PHANTOM uses them to:
  * build a session-local voiceprint per extracted speaker from high-confidence frames
    (face visible + track active),
  * score every 3 s segment of every track against all voiceprints, flagging segments whose closest
    voiceprint belongs to another speaker (leakage or identity confusion) or whose margin is small
    (UNCERTAIN).
Voiceprints are stored only inside the session folder and can be deleted from the UI.
"""
from __future__ import annotations

import json
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.config import MODELS_DIR, SAMPLE_RATE

ONNX_PATH = MODELS_DIR / "wespeaker_resnet34_lm" / "voxceleb_resnet34_LM.onnx"
SEGMENT_S = 3.0
MIN_ACTIVE_S = 1.0


@lru_cache(maxsize=1)
def _mel_banks(num_bins: int = 80, n_fft: int = 512, rate: int = 16000, low: float = 20.0, high: float = 0.0) -> np.ndarray:
    """Kaldi-compatible triangular mel filterbank (mel = 1127 ln(1 + f/700)), shape (num_bins, n_fft//2 + 1)."""
    nyq = rate / 2
    high = nyq + high if high <= 0 else high
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    n_fft_bins = n_fft // 2
    fft_bin_width = rate / n_fft
    mel_low, mel_high = mel(low), mel(high)
    delta = (mel_high - mel_low) / (num_bins + 1)
    bins = np.zeros((num_bins, n_fft_bins + 1), np.float64)
    freqs_mel = mel(fft_bin_width * np.arange(n_fft_bins))
    for b in range(num_bins):
        left, center, right = mel_low + b * delta, mel_low + (b + 1) * delta, mel_low + (b + 2) * delta
        up = (freqs_mel - left) / (center - left)
        down = (right - freqs_mel) / (right - center)
        bins[b, :n_fft_bins] = np.maximum(0.0, np.minimum(up, down))
    return bins


def fbank(wave: np.ndarray, rate: int = SAMPLE_RATE) -> np.ndarray:
    """80-dim log mel fbank matching torchaudio.compliance.kaldi.fbank defaults used by WeSpeaker
    (25/10 ms, povey window, pre-emphasis 0.97, DC removal, dither 0, power spectrum, snip edges),
    on int16-scaled audio, followed by per-utterance mean normalisation."""
    x = np.asarray(wave, np.float64) * (1 << 15)
    flen, fshift, n_fft = 400, 160, 512
    if len(x) < flen:
        x = np.pad(x, (0, flen - len(x)))
    n = 1 + (len(x) - flen) // fshift
    idx = np.arange(flen)[None, :] + fshift * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] - 0.97 * frames[:, :1], frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    win = np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(flen) / (flen - 1)), 0.85)
    frames = frames * win
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel = spec @ _mel_banks().T
    feats = np.log(np.maximum(mel, np.finfo(np.float32).eps))
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


class SpeakerEmbedder:
    _inst = None
    _lock = threading.Lock()

    def __init__(self):
        import onnxruntime as ort
        t = time.perf_counter()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
        self.load_seconds = time.perf_counter() - t
        self.last_ms = None

    @classmethod
    def shared(cls) -> "SpeakerEmbedder":
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._inst is not None

    def embed(self, wave: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        feats = fbank(wave)[None]
        emb = self.session.run(["embs"], {"feats": feats})[0][0]
        self.last_ms = (time.perf_counter() - t) * 1000
        return emb / (np.linalg.norm(emb) + 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _active_mask(x: np.ndarray, hop: int = 1600, floor_db: float = -30.0) -> np.ndarray:
    n = len(x) // hop
    r = 20 * np.log10(np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)) + 1e-9)
    return r > (np.percentile(r, 99) + floor_db) if n else np.zeros(0, bool)


def session_identity(session_dir: Path, tracks: list[np.ndarray], visible: list[np.ndarray],
                     margin_uncertain: float = 0.08) -> dict:
    emb = SpeakerEmbedder.shared()
    hop = 1600  # 100 ms
    prints, enroll_seconds = [], []
    for x, vis in zip(tracks, visible):
        act = _active_mask(x, hop)
        # 25 fps visibility -> 100 ms blocks (4 slots per block)
        v = vis[: (len(vis) // 4) * 4].reshape(-1, 4).all(axis=1)
        m = min(len(act), len(v))
        sel = np.flatnonzero(act[:m] & v[:m])
        if sel.size * hop / SAMPLE_RATE < MIN_ACTIVE_S:
            sel = np.flatnonzero(act)
        audio = np.concatenate([x[i * hop:(i + 1) * hop] for i in sel]) if sel.size else x
        enroll_seconds.append(round(len(audio) / SAMPLE_RATE, 2))
        prints.append(emb.embed(audio[: 30 * SAMPLE_RATE]))
    k = len(prints)
    sim = [[round(cosine(prints[i], prints[j]), 4) for j in range(k)] for i in range(k)]
    seg = int(SEGMENT_S * SAMPLE_RATE)
    timeline = []
    seg_embs, seg_labels = [], []
    for i, x in enumerate(tracks):
        rows = []
        for s0 in range(0, len(x) - seg // 2, seg):
            chunk = x[s0:s0 + seg]
            act = _active_mask(chunk, hop, -25.0) if len(chunk) >= hop else np.zeros(0, bool)
            energy_db = 20 * np.log10(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)) + 1e-9)
            if act.sum() * hop / SAMPLE_RATE < 0.8 or energy_db < -50:
                rows.append({"t0": round(s0 / SAMPLE_RATE, 2), "state": "SILENT"})
                continue
            e = emb.embed(chunk)
            scores = [cosine(e, p) for p in prints]
            order = np.argsort(scores)[::-1]
            best = int(order[0])
            margin = scores[best] - (scores[int(order[1])] if k > 1 else 0.0)
            state = "VERIFIED" if best == i and margin >= margin_uncertain else (
                "UNCERTAIN" if best == i or margin < margin_uncertain else "MISMATCH")
            rows.append({"t0": round(s0 / SAMPLE_RATE, 2), "state": state, "self": round(scores[i], 3),
                         "best": best + 1, "margin": round(float(margin), 3),
                         "scores": [round(float(s), 3) for s in scores]})
            seg_embs.append(e)
            seg_labels.append(i + 1)
        timeline.append(rows)
    proj = []
    if len(seg_embs) >= 3:
        X = np.stack(seg_embs + prints)
        Xc = X - X.mean(axis=0)
        u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        P = Xc @ vt[:2].T
        for j, lab in enumerate(seg_labels):
            proj.append({"speaker": lab, "kind": "segment", "x": round(float(P[j, 0]), 4), "y": round(float(P[j, 1]), 4)})
        for i in range(k):
            r = P[len(seg_embs) + i]
            proj.append({"speaker": i + 1, "kind": "voiceprint", "x": round(float(r[0]), 4), "y": round(float(r[1]), 4)})
    ed = session_dir / "embeddings"
    ed.mkdir(exist_ok=True)
    np.save(ed / "voiceprints.npy", np.stack(prints))
    counts = {}
    for rows in timeline:
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
    out = {"available": True, "model": "WeSpeaker ResNet34-LM (ONNX)", "voiceprint_similarity": sim,
           "enroll_seconds": enroll_seconds, "segment_seconds": SEGMENT_S, "timeline": timeline,
           "state_counts": counts, "projection": {"method": "PCA (2 components) of L2-normalised 256-d embeddings; "
                                                    "distances are not calibrated probabilities", "points": proj},
           "embed_ms_last": round(emb.last_ms or 0, 1), "margin_uncertain": margin_uncertain}
    (ed / "identity.json").write_text(json.dumps(out))
    return out
