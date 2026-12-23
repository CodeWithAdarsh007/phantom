"""Media probing and decoding through the system ffmpeg/ffprobe (no shell, argument lists only)."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from backend.config import SAMPLE_RATE

ACCEPTED_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".wav", ".m4a", ".mp3", ".flac", ".mpg", ".avi"}


class MediaError(ValueError):
    """Input that cannot be processed; the message is shown to the user."""


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} was not found. Install ffmpeg (macOS: brew install ffmpeg).")
    return path


@dataclass
class MediaInfo:
    path: str
    duration: float
    has_video: bool
    has_audio: bool
    width: int = 0
    height: int = 0
    rotation: int = 0
    fps_nominal: float = 0.0
    fps_average: float = 0.0
    video_codec: str = ""
    video_start: float = 0.0
    video_frames: int = 0
    audio_codec: str = ""
    audio_rate: int = 0
    audio_channels: int = 0
    audio_start: float = 0.0
    variable_frame_rate: bool = False
    container: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def av_start_offset(self) -> float:
        """Seconds the audio stream starts after the video stream (container timestamps)."""
        return self.audio_start - self.video_start


def _ratio(text: str | None) -> float:
    if not text or text in ("0/0", "N/A"):
        return 0.0
    if "/" in text:
        a, b = text.split("/")
        return float(a) / float(b) if float(b) else 0.0
    return float(text)


def probe(path: str | Path) -> MediaInfo:
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"File not found: {path.name}")
    if path.stat().st_size == 0:
        raise MediaError(f"{path.name} is empty.")
    cmd = [_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise MediaError(f"{path.name} is not a readable media file: {proc.stderr.strip()[:200] or 'ffprobe failed'}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    v = next((s for s in streams if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if a is None:
        raise MediaError(f"{path.name} has no audio track; PHANTOM needs the recorded sound.")
    duration = float(fmt.get("duration") or a.get("duration") or (v or {}).get("duration") or 0)
    if duration <= 0:
        raise MediaError(f"{path.name} reports no duration; it may be truncated or corrupted.")
    info = MediaInfo(path=str(path), duration=duration, has_video=v is not None, has_audio=True,
                     container=fmt.get("format_name", ""))
    info.audio_codec = a.get("codec_name", "")
    info.audio_rate = int(a.get("sample_rate") or 0)
    info.audio_channels = int(a.get("channels") or 0)
    info.audio_start = float(a.get("start_time") or 0)
    if v is not None:
        info.width, info.height = int(v.get("width") or 0), int(v.get("height") or 0)
        info.video_codec = v.get("codec_name", "")
        info.video_start = float(v.get("start_time") or 0)
        info.fps_nominal = _ratio(v.get("r_frame_rate"))
        info.fps_average = _ratio(v.get("avg_frame_rate"))
        info.video_frames = int(v.get("nb_frames") or 0)
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(float(sd["rotation"]))
        rot = int(v.get("tags", {}).get("rotate", rot) or rot)
        info.rotation = rot % 360
        if info.fps_nominal and info.fps_average:
            info.variable_frame_rate = abs(info.fps_nominal - info.fps_average) / info.fps_nominal > 0.02
    return info


def decode_audio(path: str | Path, rate: int = SAMPLE_RATE, channel: str | int = "mix") -> np.ndarray:
    """Decode to float32 mono at `rate`. channel: 'mix' (average) or a channel index."""
    cmd = [_bin("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-vn", "-map", "0:a:0"]
    if channel == "mix":
        cmd += ["-ac", "1"]
    else:
        cmd += ["-af", f"pan=mono|c0=c{int(channel)}"]
    cmd += ["-ar", str(rate), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, timeout=1800)
    if proc.returncode != 0:
        raise MediaError(f"Audio decoding failed: {proc.stderr.decode(errors='replace').strip()[:200]}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)
    if audio.size < rate // 2:
        raise MediaError("The audio track is shorter than 0.5 s.")
    if not np.isfinite(audio).all():
        raise MediaError("The audio track contains invalid samples.")
    return audio


def write_wav(path: str | Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), rate, subtype="FLOAT")


def write_wav16(path: str | Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(np.asarray(audio, dtype=np.float32), -1, 1), rate, subtype="PCM_16")


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), rate


def mux_video_with_audio(video: str | Path, audio_wav: str | Path, out: str | Path, start: float = 0.0,
                         audio_delay: float = 0.0) -> None:
    """Copy the original video stream and replace its audio with `audio_wav`.

    audio_delay re-applies the container offset so the exported audio keeps its original sync.
    """
    cmd = [_bin("ffmpeg"), "-v", "error", "-nostdin", "-y", "-i", str(video)]
    if audio_delay:
        cmd += ["-itsoffset", f"{audio_delay:.6f}"]
    cmd += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", str(out)]
    proc = subprocess.run(cmd, capture_output=True, timeout=1800)
    if proc.returncode != 0:
        # Some containers (e.g. mpeg1 in mp4) cannot stream-copy; re-encode video as a fallback.
        cmd2 = [c for c in cmd]
        i = cmd2.index("copy")
        cmd2[i:i + 1] = ["libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
        proc = subprocess.run(cmd2, capture_output=True, timeout=3600)
        if proc.returncode != 0:
            raise MediaError(f"Video export failed: {proc.stderr.decode(errors='replace').strip()[:300]}")


def transcode_preview(src: str | Path, out: str | Path, max_side: int = 1280) -> None:
    """Browser-safe H.264/AAC preview (keeps timing; audio kept for the 'original' reference)."""
    vf = f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    cmd = [_bin("ffmpeg"), "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]
    proc = subprocess.run(cmd, capture_output=True, timeout=3600)
    if proc.returncode != 0:
        raise MediaError(f"Preview transcoding failed: {proc.stderr.decode(errors='replace').strip()[:300]}")
