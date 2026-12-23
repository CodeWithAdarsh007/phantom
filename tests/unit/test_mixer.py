"""T07/T08/T09/T10 (logic): mixer rules, gain ramps, limiter ceiling, render report."""
import numpy as np

from backend.mixing.mixer import CEILING, Channel, MixState, effective_gains, gain_curve, limiter, render


def st(**chans):
    return MixState(channels={k: Channel(**v) for k, v in chans.items()})


def test_default_all_audible():
    assert effective_gains(st(a={}, b={"gain": 0.5})) == {"a": 1.0, "b": 0.5}


def test_mute_wins_over_solo():
    g = effective_gains(st(a={"solo": True, "mute": True}, b={}))
    assert g["a"] == 0.0
    # a muted solo does not silence the others
    assert g["b"] == 1.0


def test_solo_isolates():
    g = effective_gains(st(a={"solo": True}, b={}, c={"solo": True, "gain": 1.5}))
    assert g == {"a": 1.0, "b": 0.0, "c": 1.5}


def test_from_dict_clamps():
    s = MixState.from_dict({"channels": {"1": {"gain": 9}, "2": {"gain": -1}}, "master": 5})
    assert s.channels["1"].gain == 2.0 and s.channels["2"].gain == 0.0 and s.master == 2.0


def test_gain_curve_ramps_without_steps():
    g = gain_curve(16000, [(0.5, 0.0)], 1.0, rate=16000)
    assert g[7999] == 1.0 and g[-1] == 0.0
    ramp = g[8000:8000 + 480]
    assert np.all(np.diff(ramp) <= 0) and np.max(np.abs(np.diff(g))) < 0.01  # ~30 ms ramp, no click


def test_limiter_never_exceeds_ceiling(rng):
    x = (rng.standard_normal(48000) * 0.8).astype(np.float32)
    x[1000:1010] = 3.0
    y = limiter(x)
    assert np.max(np.abs(y)) <= CEILING + 1e-6
    # quiet passages are untouched once the gain has recovered
    q = np.zeros(48000, np.float32); q[:100] = 2.0; q[30000:] = 0.1
    assert np.allclose(limiter(q)[40000:], 0.1, atol=1e-3)


def test_render_bypass_and_mute():
    n = 1600
    a = np.full(n, 0.2, np.float32); b = np.full(n, 0.3, np.float32); orig = np.full(n, 0.5, np.float32)
    y, rep = render({"1": a, "2": b}, orig, st(**{"1": {"mute": True}, "2": {}}))
    assert np.allclose(y, 0.3) and not rep["limited"]
    s = st(**{"1": {}, "2": {}}); s.bypass = True
    y, _ = render({"1": a, "2": b}, orig, s)
    assert np.allclose(y, 0.5)


def test_render_limits_hot_sum():
    n = 16000
    a = np.full(n, 0.7, np.float32)
    y, rep = render({"1": a, "2": a}, a, st(**{"1": {}, "2": {}}))
    assert rep["limited"] and rep["peak"] <= CEILING + 1e-4 and rep["clipped_samples"] == 0


def test_render_automation_applies():
    n = 16000
    a = np.ones(n, np.float32) * 0.5
    y, _ = render({"1": a}, a, st(**{"1": {}}), automation=[{"t": 0.5, "channel": "1", "gain": 0.0}])
    assert y[100] > 0.49 and abs(y[-1]) < 1e-6
