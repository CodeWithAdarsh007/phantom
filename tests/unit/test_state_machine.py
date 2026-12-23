"""T11/T13 (logic): continuity states never silently relabel a speaker."""
from backend.identity.state_machine import ContinuityEngine


def run(eng, seq, spk=1):
    s = None
    for t, vis, act, voice in seq:
        s = eng.update(spk, t, vis, act, voice)
    return s


def test_active_silent_with_hold():
    e = ContinuityEngine()
    assert run(e, [(0, "TRACKING", True, None), (0.5, "TRACKING", True, None)]).state == "ACTIVE"
    assert e.update(1, 1.2, "TRACKING", False).state == "ACTIVE"  # within 1 s hold
    assert e.update(1, 2.0, "TRACKING", False).state == "SILENT"


def test_occluded_then_voice_locked_then_lost():
    e = ContinuityEngine()
    run(e, [(0, "TRACKING", True, None), (0.5, "TRACKING", True, None)])
    own = {"score": 0.7, "best": 1, "margin": 0.3}
    assert e.update(1, 1.0, "OCCLUDED", True, None).state == "OCCLUDED"
    e.update(1, 1.5, "OCCLUDED", True, own)
    assert e.update(1, 2.0, "OCCLUDED", True, own).state == "VOICE_LOCKED"
    e2 = ContinuityEngine()
    run(e2, [(0, "TRACKING", True, None), (0.5, "TRACKING", True, None)])
    assert e2.update(1, 6.0, "LOST", False, None).state == "LOST"


def test_mismatch_forces_uncertain_not_relabel():
    e = ContinuityEngine()
    run(e, [(0, "TRACKING", True, None), (0.5, "TRACKING", True, None)])
    other = {"score": 0.1, "best": 2, "margin": 0.4}
    e.update(1, 1.0, "TRACKING", True, other)
    s = e.update(1, 1.5, "TRACKING", True, other)
    assert s.state == "UNCERTAIN" and s.speaker == 1


def test_locked_voice_that_stops_verifying_becomes_uncertain():
    e = ContinuityEngine()
    run(e, [(0, "TRACKING", True, None), (0.5, "TRACKING", True, None)])
    own = {"score": 0.8, "best": 1, "margin": 0.3}
    e.update(1, 1.0, "OCCLUDED", True, own); e.update(1, 1.5, "OCCLUDED", True, own)
    weak = {"score": 0.2, "best": 1, "margin": 0.01}
    assert e.update(1, 2.0, "OCCLUDED", True, weak).state == "UNCERTAIN"


def test_history_recorded():
    e = ContinuityEngine()
    run(e, [(0, "TRACKING", True, None), (0.5, "TRACKING", True, None), (3, "TRACKING", False, None)])
    states = [s for _, s in e.speakers[1].history]
    assert states[0] == "DETECTED" and "ACTIVE" in states and states[-1] == "SILENT"
