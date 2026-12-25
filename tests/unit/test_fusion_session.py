"""EP.006 FusionSession routing contract with a stand-in engine and a stand-in ECHO (no models, no network).

The stand-in ECHO records what PHANTOM sends it; it does not imitate ECHO's behaviour beyond answering. The
real ECHO side of the contract is tested in project-echo/tests/test_phantom_bridge.py.
"""
import json
import queue
import threading
import time

import numpy as np

from backend.fusion.echo_client import EchoClient, EchoUnavailable
from backend.fusion.session import FusionSession
from backend.streaming.live import AudioRing

SR = 16000


class FakeEngine:
    def __init__(self):
        self.epoch, self.targets = 0, []
        self.ring = AudioRing()
        self.recent_out = {}
        self.running = True
        self.stats = {"degraded": False, "hop_fallback": False}
        self.out = queue.Queue()
        self.on_chunk = self.on_frame = None
        self.lock = threading.Lock()

    def select(self, targets):
        if list(targets) != self.targets:
            self.epoch += 1
        self.targets = list(targets)
        return self.epoch

    def stop(self):
        self.running = False

    def _emit_json(self, obj):
        self.out.put(obj)


class FakeEcho(EchoClient):
    def __init__(self, speaking=False):
        super().__init__("http://127.0.0.1:9")
        self.calls, self.speaking, self.down = [], speaking, False
        self.attn = {}

    def _call(self, method, path, body=None, timeout=2.0):
        if self.down:
            raise EchoUnavailable("down")
        self.calls.append((path, body))
        if path == "/api/phantom/attention":
            self.attn = body
            return {"epoch": body["epoch"]}
        if path == "/api/phantom/utterance":
            return {"routed": True, "transcript": "(stand-in)", "tool": "noop", "ok": True, "reply": "ok", "trace": []}
        if path == "/api/phantom/transcribe":
            return {"text": "(stand-in)", "ms": 1.0, "label": "stand-in"}
        if path == "/api/phantom/state":
            return {"speaking": self.speaking, "phase": "IDLE", "attention": {"session": self.attn.get("session"), "epoch": self.attn.get("epoch")}}
        return {}

    def paths(self, p):
        return [b for path, b in self.calls if path == p]


def speech(seconds_quiet=0.5, seconds_voice=1.2, tail=1.2, rng=np.random.default_rng(0)):
    q = lambda s: rng.normal(0, 3e-4, int(s * SR))
    t = np.arange(int(seconds_voice * SR)) / SR
    v = 0.08 * np.sin(2 * np.pi * 170 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    return np.concatenate([q(seconds_quiet), v, q(tail)]).astype(np.float32)


def push(fs, eng, x, track, start=0, hop=8000):
    for s in range(0, len(x) - hop + 1, hop):
        eng.ring.write(start + s, x[s:s + hop])
        fs._on_chunk(track, eng.epoch, start + s, x[s:s + hop])


def wait(cond, timeout=3.0):
    t = time.time() + timeout
    while time.time() < t:
        if cond():
            return True
        time.sleep(0.02)
    return False


def setup(speaking=False):
    eng, echo = FakeEngine(), FakeEcho(speaking)
    fs = FusionSession(eng, echo)
    fs.on_started()
    fs._on_frame(0.0, None, [{"id": 1, "status": "TRACKING"}, {"id": 2, "status": "TRACKING"}])
    return eng, echo, fs


def test_selected_speakers_utterance_is_routed_with_session_and_epoch():
    eng, echo, fs = setup()
    try:
        r = fs.handle({"type": "select", "track": 1, "method": "mouse"})
        assert r["epoch"] == 1
        push(fs, eng, speech(), track=1)
        assert wait(lambda: echo.paths("/api/phantom/utterance"))
        u = echo.paths("/api/phantom/utterance")[0]
        assert u["epoch"] == 1 and u["track"] == 1 and u["session"] == fs.attention.session
        att = echo.paths("/api/phantom/attention")
        assert att and att[-1]["epoch"] == 1          # ECHO learnt the epoch before it heard the utterance
    finally:
        fs.on_stopping()


def test_unselected_face_audio_never_reaches_echo():
    eng, echo, fs = setup()
    try:
        fs.handle({"type": "select", "track": 2, "method": "mouse"})
        push(fs, eng, speech(), track=1)              # the engine would not even produce this; belt and braces
        time.sleep(0.5)
        assert not echo.paths("/api/phantom/utterance")
    finally:
        fs.on_stopping()


def test_switch_mid_utterance_discards_it():
    eng, echo, fs = setup()
    try:
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        x = speech(seconds_voice=2.0)
        push(fs, eng, x[:int(1.5 * SR)], track=1)
        time.sleep(0.2)
        fs.handle({"type": "select", "track": 2, "method": "gesture"})
        push(fs, eng, x[int(1.5 * SR):], track=1, start=int(1.5 * SR))
        time.sleep(0.6)
        assert not echo.paths("/api/phantom/utterance")
    finally:
        fs.on_stopping()


def test_half_duplex_drops_speech_while_echo_speaks():
    eng, echo, fs = setup(speaking=True)
    try:
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        assert wait(lambda: len(fs._speaking_log) > 0)
        push(fs, eng, speech(), track=1, start=max(0, eng.ring.end))
        time.sleep(0.6)
        assert not echo.paths("/api/phantom/utterance")
    finally:
        fs.on_stopping()


def test_asr_off_sends_nothing_and_compare_never_routes():
    eng, echo, fs = setup()
    try:
        fs.handle({"type": "fusion", "asr": "off"})
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        push(fs, eng, speech(), track=1)
        time.sleep(0.4)
        assert not echo.paths("/api/phantom/utterance") and not echo.paths("/api/phantom/transcribe")
        fs.handle({"type": "fusion", "asr": "compare"})
        push(fs, eng, speech(), track=1, start=SR * 4)
        assert wait(lambda: len(echo.paths("/api/phantom/transcribe")) >= 2)
        assert not echo.paths("/api/phantom/utterance")
    finally:
        fs.on_stopping()


def test_echo_down_is_degraded_not_fatal():
    eng, echo, fs = setup()
    echo.down = True
    try:
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        assert wait(lambda: fs.lifecycle[0] == "DEGRADED")
        assert "ECHO not reachable" in fs.lifecycle[1]
    finally:
        fs.on_stopping()


def test_end_session_clears_state_and_tells_echo():
    eng, echo, fs = setup()
    fs.handle({"type": "select", "track": 1, "method": "mouse"})
    fs.enrollment.refs[1] = {"emb": np.ones(4), "speech_s": 3.0, "t": 0}
    old = fs.attention.session
    r = fs.handle({"type": "end_session"})
    assert r["type"] == "session_ended" and r["previous_session"] == old
    assert not fs.enrollment.refs and fs.attention.track is None and not eng.running
    assert echo.paths("/api/phantom/end")[-1]["session"] == old


def test_echo_client_refuses_non_loopback():
    import pytest
    with pytest.raises(ValueError):
        EchoClient("http://192.168.1.20:8765")
    json.dumps(FusionSession(FakeEngine(), FakeEcho()).public())  # public state is JSON-serialisable


def test_diagnostics_are_off_by_default_and_record_only_when_enabled(tmp_path):
    from backend.fusion.diagnostics import DiagRecorder
    eng, echo, fs = setup()
    fs.diag = DiagRecorder(tmp_path)
    try:
        assert fs.settings["diagnostics"] is False
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        push(fs, eng, speech(), track=1)
        assert wait(lambda: echo.paths("/api/phantom/utterance"))
        assert not any(tmp_path.iterdir())                      # nothing written while off
        fs.handle({"type": "fusion", "diagnostics": True})
        push(fs, eng, speech(), track=1, start=SR * 4)
        assert wait(lambda: len(echo.paths("/api/phantom/utterance")) >= 2)
        assert wait(lambda: fs.diag.count == 1 and "echo" in json.loads(next(fs.diag.dir.glob("*.json")).read_text()))
        meta = json.loads(next(fs.diag.dir.glob("*.json")).read_text())
        assert meta["epoch"] == 1 and meta["track"] == 1 and meta["echo"]["transcript"] == "(stand-in)"
        assert (fs.diag.dir / meta["files"]["asr_input"]).is_file() and (fs.diag.dir / meta["files"]["raw_mic"]).is_file()
        d = fs.diag.dir
        r = fs.handle({"type": "end_session"})
        assert r["diagnostics_saved_to"] == str(d) and not fs.diag.active and fs.settings["diagnostics"] is False
        assert d.is_dir()                                       # deliberate recordings are kept, not silently deleted
    finally:
        fs.on_stopping()


def test_selected_asr_backend_is_sent_and_preloaded():
    eng, echo, fs = setup()
    try:
        fs.handle({"type": "fusion", "asr_backend": "whisper-turbo"})
        assert wait(lambda: any(b and b.get("backend") == "whisper-turbo" for b in echo.paths("/api/phantom/asr")))
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        push(fs, eng, speech(), track=1)
        assert wait(lambda: echo.paths("/api/phantom/utterance"))
        u = echo.paths("/api/phantom/utterance")[0]
        assert u["asr"] == "whisper-turbo" and u["allow_discord"] is False
    finally:
        fs.on_stopping()


def test_repeated_start_does_not_duplicate_workers():
    """A second "start" without "stop" restarts the engine; the session must not run two sets of workers
    (two segmenter loops would split the chunk queue and cut utterances into gaps)."""
    eng, echo, fs = setup()
    try:
        n = len(fs._threads)
        fs.on_started()
        alive = [t for t in threading.enumerate() if t.name.startswith("fusion-seg")]
        assert len(fs._threads) == n and len(alive) == 1
        fs._on_frame(0.0, None, [{"id": 1, "status": "TRACKING"}])
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        push(fs, eng, speech(), track=1)
        assert wait(lambda: echo.paths("/api/phantom/utterance"))
        assert len(echo.paths("/api/phantom/utterance")) == 1
    finally:
        fs.on_stopping()


def test_malformed_messages_get_an_error_not_a_crash():
    eng, echo, fs = setup()
    try:
        for bad in ({"type": "select", "targets": 5}, {"type": "select", "track": {"x": 1}},
                    {"type": "enroll", "track": 1, "seconds": "long"}, {"type": "select", "track": "abc"}):
            r = fs.handle(bad)
            assert r["type"] == "error", bad
        assert fs.attention.track is None and fs.running   # nothing changed, session still up
    finally:
        fs.on_stopping()


def test_gesture_selection_mid_utterance_discards_it():
    """Brief scenario 8: someone raises a hand while the selected person is talking. The gesture changes the
    epoch; the half-finished utterance of the previous person is discarded, never routed."""
    eng, echo, fs = setup()
    try:
        fs.handle({"type": "select", "track": 1, "method": "mouse"})
        x = speech(seconds_voice=2.0, tail=0.0)
        push(fs, eng, x[: len(x) // 2 // 8000 * 8000], track=1)
        assert wait(lambda: fs.segmenter.in_speech)
        fs._gesture_state({"type": "gesture", "state": "SELECTED", "fire": 2, "hands": []})
        assert fs.attention.track == 2 and fs.attention.method == "gesture"
        time.sleep(0.4)
        assert not echo.paths("/api/phantom/utterance")
    finally:
        fs.on_stopping()


def test_diagnostic_replay_refuses_path_like_ids(tmp_path):
    from backend.fusion.diagnostics import DiagRecorder
    d = DiagRecorder(root=tmp_path)
    d.start("s1")
    (tmp_path / "secret.json").write_text(json.dumps({"files": {"asr_input": "x.wav"}}))
    for uid in ("../secret", "..", "/etc/passwd", "a/b", "ABC!"):
        assert d.load(uid) is None
