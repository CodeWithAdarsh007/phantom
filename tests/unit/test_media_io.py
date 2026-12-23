"""T24/T25: corrupted, empty, audio-less files fail with clear errors; container A/V offset is measured."""
import subprocess

import numpy as np
import pytest

from backend.media import io as mio


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def test_missing_and_empty(tmp_path):
    with pytest.raises(mio.MediaError):
        mio.probe(tmp_path / "nope.mp4")
    (tmp_path / "empty.mp4").write_bytes(b"")
    with pytest.raises(mio.MediaError):
        mio.probe(tmp_path / "empty.mp4")


def test_corrupted_file(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + np.random.default_rng(0).bytes(5000))
    with pytest.raises(mio.MediaError):
        mio.probe(p)


def test_video_without_audio_rejected(tmp_path):
    p = tmp_path / "silent.mp4"
    ff("-f", "lavfi", "-i", "testsrc=size=160x120:rate=25", "-t", "1", "-pix_fmt", "yuv420p", str(p))
    with pytest.raises(mio.MediaError):
        mio.probe(p)


def test_av_start_offset_measured(tmp_path):
    p = tmp_path / "offset.mov"  # PCM audio: no encoder priming, so the offset is exact
    ff("-f", "lavfi", "-i", "testsrc=size=160x120:rate=25", "-f", "lavfi", "-i", "sine=f=440:r=16000",
       "-t", "2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "pcm_s16le", "-shortest", str(tmp_path / "a.mov"))
    # delay the audio by 0.3 s inside the container
    ff("-i", str(tmp_path / "a.mov"), "-itsoffset", "0.3", "-i", str(tmp_path / "a.mov"), "-map", "0:v", "-map", "1:a",
       "-c", "copy", str(p))
    base = mio.probe(tmp_path / "a.mov").av_start_offset
    info = mio.probe(p)
    assert info.has_video and abs((info.av_start_offset - base) - 0.3) < 0.01


def test_decode_resamples_to_16k_mono(tmp_path):
    p = tmp_path / "s.wav"
    ff("-f", "lavfi", "-i", "sine=f=440:r=44100", "-ac", "2", "-t", "1", str(p))
    x = mio.decode_audio(p)
    assert x.dtype == np.float32 and abs(len(x) - 16000) < 400 and x.ndim == 1


def test_wav_roundtrip(tmp_path):
    x = (np.sin(np.arange(16000) / 10) * 0.5).astype(np.float32)
    mio.write_wav(tmp_path / "x.wav", x)
    y, sr = mio.read_wav(tmp_path / "x.wav")
    assert sr == 16000 and np.allclose(x, y, atol=1e-4)
