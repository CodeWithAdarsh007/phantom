"""T23/T24-adjacent: session storage, path safety, deletion of derived data."""
import json

import numpy as np
import pytest

from backend.storage import sessions as store


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden", "..", "x/../../etc"])
def test_session_dir_rejects_traversal(bad):
    with pytest.raises(ValueError):
        store.session_dir(bad)


def test_save_load_list_delete(data_dir):
    sid = store.new_session_id()
    store.save({"id": sid, "name": "t", "status": "ready", "created": "now", "duration": 1.0, "n_speakers": 0,
                "classification": "TEST"})
    assert store.load(sid)["name"] == "t"
    assert any(s["id"] == sid for s in store.list_sessions())
    assert str(store.session_dir(sid)).startswith(str(data_dir))
    store.delete(sid)
    with pytest.raises(FileNotFoundError):
        store.load(sid)


def test_delete_derived_only_removes_that_class():
    sid = store.new_session_id()
    store.save({"id": sid, "name": "t", "status": "ready", "created": "now", "duration": 1.0, "n_speakers": 1,
                "classification": "TEST"})
    d = store.session_dir(sid)
    (d / "embeddings").mkdir(); np.save(d / "embeddings" / "voiceprints.npy", np.zeros(3))
    (d / "audio").mkdir(); (d / "audio" / "speaker_01.wav").write_bytes(b"RIFF")
    removed = store.delete_derived(sid, "embeddings")
    assert removed and not (d / "embeddings" / "voiceprints.npy").exists()
    assert (d / "audio" / "speaker_01.wav").exists()
    store.delete(sid)


def test_atomic_save_leaves_no_tmp():
    sid = store.new_session_id()
    store.save({"id": sid, "name": "t"})
    assert not (store.session_dir(sid) / "session.json.tmp").exists()
    json.loads((store.session_dir(sid) / "session.json").read_text())
    store.delete(sid)
