"""Regression: /api/status returned HTTP 500 when the camera sent frames with identical timestamps.

A zero median frame interval made camera_fps = 1000 / 0 = inf, which JSON cannot represent.
"""
import json
import math

from backend.streaming.live import LiveEngine, _finite


def test_zero_frame_interval_gives_finite_status():
    eng = LiveEngine()
    eng.stats["frame_intervals"].extend([0.0] * 10)
    st = eng.public_status()
    assert st["camera_fps"] is None
    json.dumps(st, allow_nan=False)  # raises ValueError on NaN / inf


def test_finite_replaces_nan_and_inf_recursively():
    out = _finite({"a": math.inf, "b": [1.0, math.nan, {"c": -math.inf}], "d": "x", "e": 2})
    assert out == {"a": None, "b": [1.0, None, {"c": None}], "d": "x", "e": 2}
