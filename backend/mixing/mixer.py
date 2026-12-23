"""PHANTOM Reality Mixer (offline renderer). Pure DSP, no neural inference.

output(t) = master * limiter( sum_i g_i(t) * s_i(t) )        (or the original mixture in bypass)

g_i(t) follows the channel state with ~30 ms ramps, so gain changes never click. Mute always wins;
when any channel is soloed, only soloed (and unmuted) channels play. The browser mixer (Web Audio)
implements the same rules; this module renders exports so what you hear is what you download.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.config import SAMPLE_RATE

RAMP_S = 0.03
CEILING = 10 ** (-1.0 / 20)  # -1 dBFS


@dataclass
class Channel:
    gain: float = 1.0
    mute: bool = False
    solo: bool = False


@dataclass
class MixState:
    channels: dict[str, Channel] = field(default_factory=dict)
    master: float = 1.0
    bypass: bool = False  # play the original mixture instead of the extracted channels
    limiter: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "MixState":
        chans = {}
        for k, v in (d.get("channels") or {}).items():
            chans[str(k)] = Channel(gain=float(np.clip(v.get("gain", 1.0), 0.0, 2.0)), mute=bool(v.get("mute", False)),
                                    solo=bool(v.get("solo", False)))
        return cls(channels=chans, master=float(np.clip(d.get("master", 1.0), 0.0, 2.0)),
                   bypass=bool(d.get("bypass", False)), limiter=bool(d.get("limiter", True)))


def effective_gains(state: MixState) -> dict[str, float]:
    any_solo = any(c.solo and not c.mute for c in state.channels.values())
    out = {}
    for k, c in state.channels.items():
        audible = (not c.mute) and (c.solo or not any_solo)
        out[k] = c.gain if audible else 0.0
    return out


def gain_curve(n: int, events: list[tuple[float, float]], initial: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Piecewise-constant gain with linear RAMP_S ramps at each (time_s, gain) event."""
    g = np.full(n, initial, np.float32)
    ramp = max(1, int(RAMP_S * rate))
    cur = initial
    for t, target in sorted(events):
        s = int(round(t * rate))
        if s >= n:
            break
        s = max(0, s)
        e = min(n, s + ramp)
        g[s:e] = np.linspace(cur, target, e - s, endpoint=False, dtype=np.float32) if e > s else g[s:e]
        g[e:] = target
        cur = target
    return g


def limiter(x: np.ndarray, ceiling: float = CEILING, attack_s: float = 0.002, release_s: float = 0.15,
            rate: int = SAMPLE_RATE) -> np.ndarray:
    """Look-ahead peak limiter: never exceeds `ceiling`, smooth gain recovery (no hard clipping)."""
    a = np.abs(x).astype(np.float64)
    need = np.minimum(1.0, ceiling / np.maximum(a, 1e-12))
    look = max(1, int(attack_s * rate))
    # running minimum over the look-ahead window so the gain is already down when the peak arrives
    from scipy.ndimage import minimum_filter1d
    target = minimum_filter1d(need, size=2 * look + 1, mode="nearest")
    rel = np.exp(-1.0 / (release_s * rate))
    g = np.empty_like(target)
    cur = 1.0
    # vectorised enough for offline renders (≈10 M samples/s)
    for i in range(len(target)):
        t = target[i]
        cur = t if t < cur else t + (cur - t) * rel
        g[i] = cur
    y = x * g
    return np.clip(y, -ceiling, ceiling).astype(np.float32)


def render(tracks: dict[str, np.ndarray], original: np.ndarray, state: MixState,
           automation: list[dict] | None = None) -> tuple[np.ndarray, dict]:
    n = len(original)
    if state.bypass:
        y = original.astype(np.float32) * state.master
    else:
        gains = effective_gains(state)
        y = np.zeros(n, np.float32)
        for k, x in tracks.items():
            if k not in gains:
                continue
            events = [(e["t"], float(e["gain"])) for e in (automation or []) if str(e.get("channel")) == k]
            if events:
                g = gain_curve(n, events, gains[k])
                y += x[:n] * g
            elif gains[k] > 0:
                y += x[:n] * gains[k]
        y *= state.master
    pre_peak = float(np.max(np.abs(y))) if n else 0.0
    limited = False
    if state.limiter and pre_peak > CEILING:
        y = limiter(y)
        limited = True
    report = {"peak_before_limiter": round(pre_peak, 4), "limited": limited,
              "peak": round(float(np.max(np.abs(y))) if n else 0.0, 4),
              "clipped_samples": int(np.sum(np.abs(y) >= 1.0))}
    return y, report
