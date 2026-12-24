"""Real-weight model tests (T01-T03 building blocks, T15, T19). Skipped when weights or benchmark data are absent."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ROOT, bench_present, models_present
from backend.benchmarks.metrics import si_sdr
from backend.media.io import read_wav

pytestmark = pytest.mark.skipif(not models_present(), reason="model weights not installed")
B = ROOT / "data" / "benchmarks"


def scen(sid):
    sc = json.loads((B / sid / "scenario.json").read_text())
    mix, _ = read_wav(B / sid / "mixture.wav")
    return sc, mix, [read_wav(B / sid / s["file"])[0] for s in sc["speakers"]]


def test_falcon_window_shapes_and_finite():
    from backend.separation.falcon import FalconExtractor
    fx = FalconExtractor.shared("auto")
    rng = np.random.default_rng(0)
    y = fx.window((rng.standard_normal(32000) * 0.05).astype(np.float32), rng.integers(0, 255, (50, 96, 96), dtype=np.uint8))
    assert y.shape == (32000,) and np.isfinite(y).all()


def test_falcon_rejects_wrong_window_length():
    from backend.separation.falcon import FalconExtractor
    with pytest.raises(ValueError):
        FalconExtractor.shared("auto").window(np.zeros(16000, np.float32), np.zeros((50, 96, 96), np.uint8))


@pytest.mark.skipif(not ((ROOT / "models/wespeaker_resnet34_lm/voxceleb_resnet34_LM.onnx").is_file()
                         and bench_present("S02_two_speakers")),
                    reason="optional WeSpeaker model or benchmark data missing (core install)")
def test_wespeaker_same_vs_different_speaker():
    from backend.identity.embedder import SpeakerEmbedder, cosine
    sc, _, srcs = scen("S02_two_speakers")
    emb = SpeakerEmbedder.shared()
    a1, a2 = emb.embed(srcs[0][:48000]), emb.embed(srcs[0][-48000:])
    b1 = emb.embed(srcs[1][:48000])
    assert cosine(a1, a2) > cosine(a1, b1) + 0.2


@pytest.mark.skipif(not ((ROOT / "models/deepfilternet3/deep-filter").is_file() and bench_present("S02_two_speakers")),
                    reason="DeepFilterNet3 or benchmark data missing")
def test_deepfilternet_keeps_length_and_alignment(rng):
    """Enhanced output must stay sample-aligned with the input (it is A/B-switched during playback)."""
    from backend.enhancement.service import enhance
    _, _, srcs = scen("S02_two_speakers")
    clean = srcs[0][:48000]
    y, _ = enhance(clean + 0.02 * rng.standard_normal(48000).astype(np.float32))
    assert y.shape == clean.shape and np.isfinite(y).all()
    seg, ref = y[8000:40000], clean[8000 - 400:40000 + 400]
    lag = int(np.argmax(np.correlate(seg, ref, "valid"))) - 400
    assert abs(lag) <= 16, lag  # within 1 ms


@pytest.mark.skipif(not ((ROOT / "models/tiger_tiny/model.safetensors").is_file()
                         and (ROOT / "models/tiger_tiny/config.json").is_file()
                         and bench_present("S02_two_speakers")),
                    reason="optional TIGER model or benchmark data missing (core install)")
def test_tiger_two_sources_and_separates():
    from backend.separation.tiger import TigerSeparator
    sc, mix, srcs = scen("S02_two_speakers")
    est, _ = TigerSeparator.shared().separate(mix[:64000])
    assert len(est) == 2 and all(e.shape[0] == 64000 for e in est)
    best = max(si_sdr(e, srcs[0][:64000]) for e in est)
    assert best - si_sdr(mix[:64000], srcs[0][:64000]) > 6
