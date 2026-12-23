"""End-to-end with real models in an isolated data dir: T01/T02 (2 speakers), T09/T10 (mix export),
T20 (cancel), T21 (cache), T23 (delete). Uses the SYNTHETIC S02 clip."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import ROOT, bench_present, models_present
from backend.benchmarks.metrics import si_sdr
from backend.config import ProcessingSettings
from backend.media.io import read_wav

pytestmark = pytest.mark.skipif(not (models_present() and bench_present("S02_two_speakers")), reason="needs weights + benchmark data")
S02 = ROOT / "data" / "benchmarks" / "S02_two_speakers"


@pytest.fixture(scope="module")
def processed():
    from backend.pipeline import create_session, process_session
    meta = create_session(S02 / "mixture.mp4", "it-S02", ProcessingSettings(max_speakers=2), classification="SYNTHETIC MIXTURE")
    if meta["status"] != "ready":
        meta = process_session(meta["id"])
    return meta


def test_two_speakers_extracted_and_separated(processed):
    from backend.storage import sessions as store
    assert processed["status"] == "ready" and len(processed["speakers"]) == 2
    d = store.session_dir(processed["id"])
    mix, _ = read_wav(S02 / "mixture.wav")
    srcs = [read_wav(S02 / f"sources/{n}")[0] for n in sorted(p.name for p in (S02 / "sources").glob("source_*.wav"))]
    for sp in processed["speakers"]:
        y, _ = read_wav(d / "audio" / f"speaker_{sp['index']:02d}.wav")
        assert y.shape == mix.shape
        best = max(si_sdr(y, s) - si_sdr(mix, s) for s in srcs)
        assert best > 6.0  # measured +11.8 dB; generous margin


def test_cache_hit_on_same_input(processed):
    from backend.pipeline import create_session
    again = create_session(S02 / "mixture.mp4", "it-S02-again", ProcessingSettings(max_speakers=2), classification="SYNTHETIC MIXTURE")
    assert again["id"] == processed["id"] and again["status"] == "ready"


def test_mix_export_mute_and_mp4(processed):
    from backend.api.app import create_app
    with TestClient(create_app(), base_url="http://127.0.0.1:8790") as c:
        r = c.post(f"/api/sessions/{processed['id']}/mix",
                   json={"channels": {"1": {"mute": True}, "2": {"gain": 1.0}}, "video": True})
        assert r.status_code == 200, r.text
        j = r.json()
        w = c.get(f"/api/sessions/{processed['id']}/file/{j['wav']}")
        assert w.status_code == 200 and w.content[:4] == b"RIFF"
        assert j.get("mp4") and c.get(f"/api/sessions/{processed['id']}/file/{j['mp4']}").status_code == 200
        assert j["report"]["clipped_samples"] == 0


def test_cancel_processing_cleans_up():
    from backend.jobs import JobManager
    from backend.pipeline import create_session, process_session
    from backend.storage import sessions as store
    meta = create_session(S02 / "mixture.mp4", "it-cancel", ProcessingSettings(max_speakers=2, chunk_seconds=7.0),
                          classification="SYNTHETIC MIXTURE")
    jm = JobManager()
    job = jm.submit("process", meta["id"], lambda sink, cancelled: process_session(meta["id"], sink, cancelled))
    t = time.time()
    while job.status == "queued" and time.time() - t < 5:
        time.sleep(0.05)
    time.sleep(1.0)
    jm.cancel(job.id)
    while job.status in ("queued", "running") and time.time() - t < 60:
        time.sleep(0.1)
    jm.shutdown()
    assert job.status == "cancelled"
    d = store.session_dir(meta["id"])
    assert not (d / "audio").exists() and not (d / "analysis").exists()
    store.delete(meta["id"])
    assert not d.exists()


def test_consecutive_uploads_queue_and_finish():
    """T23: two different videos uploaded back to back are queued and both finish."""
    from backend.api.app import create_app
    s01 = ROOT / "data" / "benchmarks" / "S01_one_speaker" / "mixture.mp4"
    with TestClient(create_app(), base_url="http://127.0.0.1:8790") as c:
        ids = []
        for p, n in ((s01, 1), (S02 / "mixture.mp4", 2)):
            with open(p, "rb") as f:
                r = c.post("/api/sessions", files={"file": (p.name, f, "video/mp4")}, data={"max_speakers": str(n), "name": f"it-upload-{n}"})
            assert r.status_code == 200, r.text
            ids.append(r.json()["session"]["id"])
        t = time.time()
        while time.time() - t < 180:
            st = [c.get(f"/api/sessions/{i}").json()["status"] for i in ids]
            if all(s in ("ready", "failed", "error") for s in st):
                break
            time.sleep(1)
        assert st == ["ready", "ready"], st
