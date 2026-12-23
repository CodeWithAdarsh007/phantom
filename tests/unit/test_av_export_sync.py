"""T20: exported mix MP4 keeps A/V sync, including when the source container offsets its audio.

A white flash (video) and a click (audio) are placed at the same presentation time, 2.000 s, in a source
whose audio stream starts 0.2 s after its video stream. The audio goes through PHANTOM's decode → wav →
mux path (the one /mix uses) and the flash and click are located again in the exported MP4.
"""
import json
import subprocess

import numpy as np

from backend.media import io as mio

FPS, SR = 25, 16000


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True)


def stream_start(path, kind):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", kind, "-show_entries", "stream=start_time",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["streams"][0]["start_time"])


def flash_time(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 120 * 160).mean(1)
    return stream_start(path, "v") + int(np.argmax(frames > 128)) / FPS


def click_time(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-ac", "1",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    x = np.abs(np.frombuffer(raw, "<f4"))
    return stream_start(path, "a") + int(np.argmax(x > 0.3)) / SR


def test_exported_mp4_keeps_sync_with_container_offset(tmp_path):
    video = tmp_path / "v.mp4"
    ff("-f", "lavfi", "-i", f"color=c=black:s=160x120:r={FPS}:d=4",
       "-vf", "drawbox=x=0:y=0:w=160:h=120:color=white:t=fill:enable='eq(n,50)'",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "1", str(video))
    a = np.zeros(SR * 4, np.float32)
    a[int(1.8 * SR):int(1.8 * SR) + 80] = 0.8  # 1.8 s in the stream + 0.2 s container offset = 2.0 s
    mio.write_wav(tmp_path / "a.wav", a)
    src = tmp_path / "src.mov"
    ff("-i", str(video), "-itsoffset", "0.2", "-i", str(tmp_path / "a.wav"), "-map", "0:v", "-map", "1:a",
       "-c:v", "copy", "-c:a", "pcm_s16le", str(src))
    src_err = click_time(src) - flash_time(src)
    assert abs(src_err) < 0.02, f"test source itself is out of sync by {src_err * 1000:.1f} ms"

    info = mio.probe(src)
    processed = mio.decode_audio(src)  # PHANTOM's audio timeline starts at the audio stream start
    mio.write_wav(tmp_path / "mix.wav", processed)
    out = tmp_path / "mix.mp4"
    mio.mux_video_with_audio(src, tmp_path / "mix.wav", out, audio_delay=info.audio_start - info.video_start)

    err = click_time(out) - flash_time(out)
    assert abs(err) < 0.02, f"export A/V error {err * 1000:.1f} ms (flash and click should coincide)"
