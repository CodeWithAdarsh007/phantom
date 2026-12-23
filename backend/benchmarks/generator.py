"""Controlled benchmark generator: SYNTHETIC multi-person audiovisual mixtures with exact references.

Sources (local only, never redistributed, never committed):
  * GRID audiovisual corpus (Cooke et al., CC BY 4.0): frontal talking faces at 25 fps with clean
    studio audio. Clips of one speaker are concatenated into a continuous talking stream.
  * ESC-50 (Piczak, CC BY-NC 3.0): keyboard typing recordings.
  * Generated noise: fan-like filtered noise, a synthetic instrumental music bed, and babble built
    from other GRID speakers (cafe proxy). All generated beds are labelled synthetic.

Each scenario writes mixture.mp4 (composited video + mixed audio), mixture.wav, the exact scaled
source of every speaker (sample-aligned references), the noise bed and scenario.json with the ground
truth: which source is shown where, and when faces move, swap, leave or are occluded.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from backend.config import BENCH_DIR, DATA_DIR, SAMPLE_RATE, VIDEO_FPS
from backend.media.io import decode_audio, write_wav

GRID_DIR = DATA_DIR / "benchmark_sources" / "grid"
ESC_DIR = DATA_DIR / "benchmark_sources" / "esc50"
CANVAS = (1280, 720)
TILE = (360, 288)
SLOTS_X = [40, 460, 880]
TILE_Y = 216


@dataclass
class Scenario:
    sid: str
    title: str
    speakers: list[str]  # GRID speaker ids, in on-screen order at t=0 (left to right)
    gains_db: list[float] | None = None
    noise: str | None = None  # fan | keyboard | fan_keyboard | music | cafe
    snr_db: float = 10.0
    duration: float = 16.0
    swap: tuple[int, int, float, float] | None = None  # (slot a, slot b, t_start, t_end)
    occlude: list[tuple[int, float, float]] = field(default_factory=list)  # (speaker idx, t0, t1)
    exit: list[tuple[int, float, float]] = field(default_factory=list)  # (speaker idx, t0, t1)
    test_ids: list[str] = field(default_factory=list)
    language: str = "English (GRID command sentences)"


SCENARIOS = [
    Scenario("S01_one_speaker", "One speaker + fan noise", ["s1"], noise="fan", snr_db=10, test_ids=["T01"]),
    Scenario("S02_two_speakers", "Two speakers overlapping (M+F)", ["s1", "s4"], test_ids=["T02"]),
    Scenario("S03_three_speakers", "Three speakers overlapping (M+F+F)", ["s1", "s4", "s20"], test_ids=["T03"]),
    Scenario("S04_volume_gap", "Three speakers, 14 dB level spread", ["s1", "s4", "s20"], gains_db=[0, -10, 4], test_ids=["T07"]),
    Scenario("S05_similar_voices", "Two male voices", ["s1", "s2"], test_ids=["T08"]),
    Scenario("S06_three_similar", "Three speakers incl. two males", ["s1", "s2", "s20"], test_ids=["T08"]),
    Scenario("S07_music", "Three speakers + music bed (synthetic) at 5 dB", ["s1", "s4", "s20"], noise="music", snr_db=5, test_ids=["T09"]),
    Scenario("S08_fan_keyboard", "Three speakers + fan + keyboard at 5 dB", ["s1", "s4", "s20"], noise="fan_keyboard", snr_db=5, test_ids=["T10"]),
    Scenario("S09_cafe", "Three speakers + cafe babble at 5 dB", ["s1", "s4", "s20"], noise="cafe", snr_db=5, test_ids=["T10"]),
    Scenario("S10_swap", "Speakers 1 and 3 swap seats at 7-9 s", ["s1", "s4", "s20"], swap=(0, 2, 7.0, 9.0), test_ids=["T11"]),
    Scenario("S11_occlusion", "Speaker 2 mouth covered 5-9 s", ["s1", "s4", "s20"], occlude=[(1, 5.0, 9.0)], test_ids=["T12", "T13"]),
    Scenario("S12_exit_return", "Speaker 3 leaves 6-11 s, returns", ["s1", "s4", "s20"], exit=[(2, 6.0, 11.0)], test_ids=["T14", "T15"]),
    Scenario("S13_snr_0", "Three speakers + cafe babble at 0 dB", ["s1", "s4", "s20"], noise="cafe", snr_db=0),
    Scenario("S14_snr_10", "Three speakers + cafe babble at 10 dB", ["s1", "s4", "s20"], noise="cafe", snr_db=10),
    Scenario("S15_snr_20", "Three speakers + cafe babble at 20 dB", ["s1", "s4", "s20"], noise="cafe", snr_db=20),
]


def _decode_frames(path: Path) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, TILE, interpolation=cv2.INTER_AREA))
    cap.release()
    return frames


def speaker_stream(spk: str, duration: float, start_clip: int = 0) -> tuple[list[np.ndarray], np.ndarray]:
    """Concatenate one GRID speaker's clips into `duration` seconds of 25 fps frames + 16 kHz audio."""
    clips = sorted((GRID_DIR / spk).glob("*.mpg"))
    if not clips:
        raise FileNotFoundError(f"No GRID clips for {spk} in {GRID_DIR}; run scripts/fetch_benchmark_sources.py")
    frames: list[np.ndarray] = []
    audio: list[np.ndarray] = []
    n_frames = int(round(duration * VIDEO_FPS))
    i = start_clip
    while len(frames) < n_frames:
        clip = clips[i % len(clips)]
        f = _decode_frames(clip)
        a = decode_audio(clip)
        # GRID video is 25 fps; trim both to the shorter whole number of frames.
        k = min(len(f), len(a) // 640)
        frames.extend(f[:k])
        audio.append(a[: k * 640])
        i += 1
    audio_all = np.concatenate(audio)[: n_frames * 640]
    return frames[:n_frames], audio_all.astype(np.float32)


def _fan(n: int, rng) -> np.ndarray:
    from scipy.signal import lfilter, butter
    white = rng.standard_normal(n)
    brown = lfilter([1.0], [1.0, -0.995], white)
    b, a = butter(2, [80 / (SAMPLE_RATE / 2), 1200 / (SAMPLE_RATE / 2)], btype="band")
    x = lfilter(b, a, brown)
    t = np.arange(n) / SAMPLE_RATE
    x = x / (np.std(x) + 1e-9) + 0.25 * np.sin(2 * np.pi * 120 * t)  # blade/motor hum
    return x.astype(np.float32)


def _keyboard(n: int) -> np.ndarray:
    from backend.media.io import read_wav
    files = sorted(ESC_DIR.glob("*-32.wav"))
    if not files:
        raise FileNotFoundError("ESC-50 keyboard clips missing")
    parts = []
    for f in files:
        x, r = read_wav(f)
        if r != SAMPLE_RATE:
            from scipy.signal import resample_poly
            x = resample_poly(x, SAMPLE_RATE, r).astype(np.float32)
        parts.append(x)
    x = np.concatenate(parts)
    reps = int(math.ceil(n / len(x)))
    return np.tile(x, reps)[:n]


def _music(n: int, rng) -> np.ndarray:
    """Synthetic instrumental bed: chord pads + bass + percussive noise hits (no vocals)."""
    t = np.arange(n) / SAMPLE_RATE
    chords = [[261.6, 329.6, 392.0], [220.0, 261.6, 329.6], [174.6, 220.0, 261.6], [196.0, 246.9, 293.7]]
    x = np.zeros(n)
    beat = 0.5
    for ci in range(int(n / SAMPLE_RATE / 2) + 1):
        s, e = int(ci * 2 * SAMPLE_RATE), int(min(n, (ci + 1) * 2 * SAMPLE_RATE))
        if s >= n:
            break
        seg = t[s:e]
        for f0 in chords[ci % 4]:
            x[s:e] += 0.3 * np.sin(2 * np.pi * f0 * seg) + 0.1 * np.sin(2 * np.pi * 2 * f0 * seg)
        x[s:e] += 0.5 * np.sin(2 * np.pi * chords[ci % 4][0] / 2 * seg)
    for k in range(int(n / SAMPLE_RATE / beat)):
        s = int(k * beat * SAMPLE_RATE)
        L = min(1600, n - s)
        env = np.exp(-np.arange(L) / 300)
        x[s:s + L] += (1.5 if k % 2 == 0 else 0.6) * rng.standard_normal(L) * env
    return (x / (np.std(x) + 1e-9)).astype(np.float32)


def _babble(n: int) -> np.ndarray:
    x = np.zeros(n, np.float32)
    clips = sorted(p for d in ("s3", "s7", "s11") for p in (GRID_DIR / d).glob("*.mpg"))
    rng = np.random.default_rng(7)
    for k, c in enumerate(clips):
        a = decode_audio(c)
        for rep in range(3):
            off = int(rng.integers(0, max(1, n - len(a))))
            seg = a[: n - off]
            x[off:off + len(seg)] += seg * (0.6 + 0.4 * rng.random())
    return x


def make_noise(kind: str, n: int, seed: int = 0) -> tuple[np.ndarray, str]:
    rng = np.random.default_rng(seed)
    if kind == "fan":
        return _fan(n, rng), "synthetic (filtered noise + 120 Hz hum)"
    if kind == "keyboard":
        return _keyboard(n), "real recording (ESC-50 keyboard_typing, CC BY-NC 3.0)"
    if kind == "fan_keyboard":
        f, k = _fan(n, rng), _keyboard(n)
        k = k / (np.std(k) + 1e-9)
        return (f / (np.std(f) + 1e-9) + 1.2 * k).astype(np.float32), "synthetic fan + real ESC-50 keyboard"
    if kind == "music":
        return _music(n, rng), "synthetic instrumental bed (no vocals)"
    if kind == "cafe":
        return _babble(n), "synthetic babble from 12 other GRID clips (cafe proxy)"
    raise ValueError(kind)


def _positions(sc: Scenario, t: float) -> list[float | None]:
    """x position (canvas px) of each speaker at time t; None when out of frame."""
    xs = [float(SLOTS_X[i]) for i in range(len(sc.speakers))]
    if len(sc.speakers) == 2:
        xs = [float(SLOTS_X[0] + 100), float(SLOTS_X[2] - 100)]
    if len(sc.speakers) == 1:
        xs = [float(SLOTS_X[1])]
    if sc.swap:
        a, b, t0, t1 = sc.swap
        if t >= t0:
            u = 1.0 if t >= t1 else (t - t0) / (t1 - t0)
            u = 0.5 - 0.5 * math.cos(math.pi * u)
            xa, xb = xs[a], xs[b]
            xs[a], xs[b] = xa + (xb - xa) * u, xb + (xa - xb) * u
    out: list[float | None] = list(xs)
    for idx, t0, t1 in sc.exit:
        if t0 <= t < t1:
            out[idx] = None
    return out


def generate(sc: Scenario, out_root: Path = BENCH_DIR) -> Path:
    import cv2
    out = out_root / sc.sid
    (out / "sources").mkdir(parents=True, exist_ok=True)
    streams = [speaker_stream(s, sc.duration, start_clip=3 * i) for i, s in enumerate(sc.speakers)]
    n = int(round(sc.duration * VIDEO_FPS)) * 640
    gains = sc.gains_db or [0.0] * len(sc.speakers)
    sources = []
    for (frames, audio), g in zip(streams, gains):
        a = audio[:n] / (np.sqrt(np.mean(audio[:n] ** 2)) + 1e-9) * 0.05  # equal RMS, then gain
        sources.append((a * 10 ** (g / 20)).astype(np.float32))
    speech = np.sum(sources, axis=0)
    noise_info = None
    noise = np.zeros(n, np.float32)
    if sc.noise:
        raw, label = make_noise(sc.noise, n)
        scale = np.sqrt(np.mean(speech ** 2)) / (np.sqrt(np.mean(raw ** 2)) + 1e-9) * 10 ** (-sc.snr_db / 20)
        noise = (raw * scale).astype(np.float32)
        noise_info = {"kind": sc.noise, "snr_db": sc.snr_db, "source": label}
    mixture = speech + noise
    peak = float(np.max(np.abs(mixture)))
    norm = 0.9 / peak if peak > 0.9 else 1.0
    mixture *= norm
    sources = [s * norm for s in sources]
    noise *= norm
    for i, s in enumerate(sources):
        write_wav(out / "sources" / f"source_{i + 1:02d}_{sc.speakers[i]}.wav", s)
    write_wav(out / "sources" / "noise.wav", noise)
    write_wav(out / "mixture.wav", mixture)
    # ---- composite video
    w, h = CANVAS
    n_frames = n // 640
    tmp_video = out / "_video.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(VIDEO_FPS),
           "-i", "pipe:0", "-i", str(out / "mixture.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
           str(out / "mixture.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    truth_frames = []
    for fi in range(n_frames):
        t = fi / VIDEO_FPS
        canvas = np.full((h, w, 3), (58, 58, 58), np.uint8)
        xs = _positions(sc, t)
        order = sorted(range(len(xs)), key=lambda i: 0 if sc.swap and i == sc.swap[0] else 1)
        rec = []
        for i in order:
            x = xs[i]
            if x is None:
                rec.append(None)
                continue
            tile = streams[i][0][fi].copy()
            for idx, t0, t1 in sc.occlude:
                if idx == i and t0 <= t < t1:
                    # opaque card over the lower face (hand/mic proxy)
                    cv2.rectangle(tile, (90, 150), (270, 288), (30, 30, 30), -1)
            xi = int(round(x))
            canvas[TILE_Y:TILE_Y + TILE[1], xi:xi + TILE[0]] = tile
        truth_frames.append([None if x is None else round(x, 1) for x in xs])
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    proc.wait()
    if tmp_video.exists():
        tmp_video.unlink()
    meta = {
        "classification": "SYNTHETIC MIXTURE",
        "scenario": asdict(sc),
        "sample_rate": SAMPLE_RATE, "fps": VIDEO_FPS, "samples": n, "seconds": n / SAMPLE_RATE,
        "speakers": [{"source_index": i + 1, "grid_speaker": s, "gain_db": gains[i],
                      "file": f"sources/source_{i + 1:02d}_{s}.wav"} for i, s in enumerate(sc.speakers)],
        "noise": noise_info,
        "positions_x_per_frame": truth_frames,
        "tile_size": TILE, "canvas": CANVAS,
        "sources_license": {"GRID": "CC BY 4.0 (Cooke, Barker, Cunningham, Shao 2006)",
                            "ESC-50": "CC BY-NC 3.0 (Piczak 2015)"},
        "mixture_scale": norm,
    }
    (out / "scenario.json").write_text(json.dumps(meta, indent=1))
    return out


if __name__ == "__main__":
    import sys
    wanted = set(sys.argv[1:])
    for sc in SCENARIOS:
        if not wanted or sc.sid in wanted:
            p = generate(sc)
            print("generated", p)
