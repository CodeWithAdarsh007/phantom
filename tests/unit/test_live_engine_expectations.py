"""Throughput floors for the live-engine model test (#15): derived from the measured window
time, capped at the previous fixed minimums, strict invariants untouched. No weights needed:
the status dicts below are the shapes public_status() returns on each class of machine."""
from tests.model.test_live_engine import (
    estimated_hop_compute_ms,
    expected_windows,
    min_served,
    min_windows,
)

# Apple Silicon, BALANCED: ~150 ms per target, hop-bound.
MPS = {"device": "mps", "hop_ms": 500, "budget": 2, "targets": [1],
       "hop_compute_ms_median": 160.0, "infer_ms_median": 150.0}
# Hosted CPU runner, BALANCED: ~0.6 s per window.
HOSTED_CPU = {"device": "cpu", "hop_ms": 500, "budget": 2, "targets": [1],
              "hop_compute_ms_median": 600.0, "infer_ms_median": 590.0}
# Slow CPU (2 pinned cores), BALANCED: measured ~2.84 s per window, 2 windows in 8 s.
SLOW_CPU = {"device": "cpu", "hop_ms": 500, "budget": 2, "targets": [3],
            "hop_compute_ms_median": 2843.7, "infer_ms_median": 2842.7}
# Same slow CPU, MAX: first window (3 targets) still running at feed end, so no hop
# compute median yet; per-target infer median is already recorded.
SLOW_CPU_MAX = {"device": "cpu", "hop_ms": 500, "budget": 3, "targets": [1, 2, 3],
                "hop_compute_ms_median": None, "infer_ms_median": 2690.5}


def test_fast_machines_keep_the_old_floors():
    assert min_windows(8.0, MPS, 10) == 10
    assert min_windows(8.0, HOSTED_CPU, 4) == 4
    assert min_served(8.0, MPS) == 2
    assert min_served(8.0, HOSTED_CPU) == 2


def test_slow_cpu_floor_follows_measured_window_time():
    assert expected_windows(8.0, SLOW_CPU) == 2
    assert min_windows(8.0, SLOW_CPU, 4) == 1
    assert min_served(8.0, SLOW_CPU) == 1


def test_unfinished_first_window_still_estimates_compute():
    assert estimated_hop_compute_ms(SLOW_CPU_MAX) == 2690.5 * 3
    assert expected_windows(8.0, SLOW_CPU_MAX) == 0
    assert min_windows(8.0, SLOW_CPU_MAX, 1) == 0


def test_nothing_ran_yet():
    idle = {"hop_ms": 500, "budget": 2, "targets": [],
            "hop_compute_ms_median": None, "infer_ms_median": None}
    assert estimated_hop_compute_ms(idle) is None
    assert expected_windows(8.0, idle) == 0
    assert min_served(8.0, idle) == 1
