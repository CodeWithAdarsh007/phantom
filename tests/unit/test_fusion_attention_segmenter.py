"""EP.006 Fusion: attention controller and utterance segmenter (pure logic, no models)."""
import numpy as np
import pytest

from backend.fusion.attention import AttentionController
from backend.fusion.segmenter import UtteranceSegmenter

SR = 16000


class Eng:
    def __init__(self):
        self.epoch, self.targets = 0, []

    def select(self, targets):
        if targets != self.targets:
            self.epoch += 1
        self.targets = list(targets)
        return self.epoch


def faces(*pairs):
    return [{"id": i, "status": s} for i, s in pairs]


def test_selection_epochs_and_unknown_faces():
    events = []
    a = AttentionController(Eng().select, on_change=events.append)
    with pytest.raises(ValueError):
        a.select(1, "mouse")                       # nobody in view yet
    a.observe(faces((1, "TRACKING"), (2, "TRACKING")))
    assert a.select(1, "mouse")["epoch"] == 1 and a.state == "TRACKING"
    assert a.select(2, "gesture")["epoch"] == 2 and a.method == "gesture"
    assert a.routable(a.session, 1).startswith("stale")
    assert a.routable(a.session, 2) is None
    with pytest.raises(ValueError):
        a.select(1, "telepathy")
    assert events and events[-1]["track"] == 2


def test_occlusion_pauses_and_never_transfers():
    a = AttentionController(Eng().select)
    a.observe(faces((1, "TRACKING"), (2, "TRACKING")))
    a.select(1, "mouse")
    a.observe(faces((1, "OCCLUDED"), (2, "TRACKING")))
    assert a.state == "TARGET_UNCERTAIN" and a.track == 1
    assert "paused" in a.routable(a.session, a.epoch)
    a.observe(faces((2, "TRACKING")))             # face 1 gone entirely: still face 1, still paused
    assert a.track == 1 and a.state == "TARGET_UNCERTAIN"
    a.observe(faces((1, "TRACKING"), (2, "TRACKING")))  # the tracker reacquired the same id
    assert a.state == "TRACKING" and a.reason == "same track reacquired"
    assert a.routable(a.session, a.epoch) is None


def test_voice_conflict_only_pauses_when_required():
    a = AttentionController(Eng().select)
    a.observe(faces((1, "TRACKING")))
    a.select(1, "mouse")
    a.voice_check("closer to face 2")
    assert a.state == "TRACKING"                  # reported, not enforced
    a.voice_check(None)
    a.require_voice_match = True
    a.voice_check("closer to face 2")
    assert a.state == "TARGET_UNCERTAIN"
    a.voice_check(None)
    assert a.state == "TRACKING"


def test_end_session_clears_everything():
    a = AttentionController(Eng().select)
    a.observe(faces((1, "TRACKING")))
    a.select(1, "mouse")
    old = a.end_session()
    assert a.session != old and a.track is None and a.state == "NONE" and not a.history
    assert a.routable(old, 1).startswith("stale")


# ---------------------------------------------------------------- segmenter
def stream(parts, rng):
    """parts: [(seconds, dBFS or None for quiet noise)]"""
    out = []
    for sec, db in parts:
        n = int(sec * SR)
        if db is None:
            out.append(rng.normal(0, 10 ** (-70 / 20), n))
        else:
            t = np.arange(n) / SR
            out.append(10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)))
    return np.concatenate(out).astype(np.float32)


def feed(seg, x, track=1, epoch=1, hop=8000, start=0, muted=lambda s: False):
    for s in range(0, len(x) - hop + 1, hop):
        seg.feed(track, epoch, start + s, x[s:s + hop], muted(start + s))


def test_one_utterance_with_preroll_and_epoch(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    x = stream([(1.0, None), (1.5, -22), (1.5, None)], rng)
    feed(seg, x, epoch=7)
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and kinds.count("final") == 1 and "interim" in kinds
    f = next(e for e in ev if e["type"] == "final")
    assert f["epoch"] == 7 and f["track"] == 1
    assert 1.3 <= f["voiced_s"] <= 1.6
    assert 0.55 < f["start_sample"] / SR < 1.0         # 500 ms pre-roll before detection (onset at 1.0 s)
    assert 1.8 <= len(f["pcm"]) / SR <= 2.5


def test_pause_after_the_wake_word_keeps_one_utterance(rng):
    """"Echo," [pause] "start watching my phone": the physical test lost the wake word as a 0.2 s fragment."""
    for pause in (0.8, 1.0, 1.3):
        ev = []
        seg = UtteranceSegmenter(ev.append)
        x = stream([(1.0, None), (0.35, -22), (pause, None), (1.4, -22), (2.0, None)], rng)
        feed(seg, x)
        finals = [e for e in ev if e["type"] == "final"]
        assert len(finals) == 1 and not [e for e in ev if e["type"] == "discard"], (pause, ev)
        f = finals[0]
        assert f["start_sample"] / SR < 1.0                     # the wake word is inside
        assert f["voiced_s"] >= 1.5 and len(f["pcm"]) / SR >= 0.35 + pause + 1.4


def test_long_utterances_still_end_after_the_normal_hangover(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    x = stream([(1.0, None), (1.6, -22), (1.0, None), (1.2, -22), (2.0, None)], rng)
    feed(seg, x, hop=4000)
    assert [e["type"] for e in ev].count("final") == 2       # 1.0 s pause after a full sentence: two commands


def test_isolated_short_noise_is_still_discarded(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    feed(seg, stream([(1.0, None), (0.18, -22), (2.5, None)], rng))
    assert not [e for e in ev if e["type"] == "final"]


def test_short_hop_chunks_work(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    feed(seg, stream([(1.0, None), (1.2, -25), (1.5, None)], rng), hop=4000)
    assert [e["type"] for e in ev].count("final") == 1


def test_epoch_change_discards_the_old_utterance(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    x = stream([(1.0, None), (2.0, -22), (1.5, None)], rng)
    feed(seg, x[:int(2.0 * SR)], epoch=1)
    feed(seg, x[int(2.0 * SR):], epoch=2, start=int(2.0 * SR))
    d = [e for e in ev if e["type"] == "discard"]
    assert d and d[0]["epoch"] == 1 and "selection changed" in d[0]["reason"]
    assert all(e["epoch"] == 2 for e in ev if e["type"] == "final")


def test_half_duplex_discards_speech_during_echo_reply(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    x = stream([(1.0, None), (2.0, -22), (1.5, None)], rng)
    feed(seg, x, muted=lambda s: s >= int(1.5 * SR))
    assert not [e for e in ev if e["type"] == "final"]
    assert any(e["type"] == "discard" and "half-duplex" in e["reason"] for e in ev)


def test_blips_and_gaps(rng):
    ev = []
    seg = UtteranceSegmenter(ev.append)
    feed(seg, stream([(1.0, None), (0.15, -20), (1.5, None)], rng))
    assert not [e for e in ev if e["type"] == "final"]
    ev.clear()
    x = stream([(1.0, None), (2.0, -22)], rng)
    feed(seg, x, start=10 * SR)
    feed(seg, stream([(1.0, -22), (1.5, None)], rng), start=10 * SR + len(x) + SR)  # 1 s hole
    assert any(e["type"] == "discard" and "gap" in e["reason"] for e in ev)
