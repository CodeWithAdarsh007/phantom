"""Benchmark metric sanity: SI-SDR is scale invariant and orders estimates correctly."""
import numpy as np

from backend.benchmarks.metrics import projection_breakdown, si_sdr


def test_si_sdr_scale_invariant(rng):
    s = rng.standard_normal(16000)
    e = s + 0.1 * rng.standard_normal(16000)
    assert abs(si_sdr(e, s) - si_sdr(3 * e, s)) < 1e-6
    assert si_sdr(s, s) > 100


def test_si_sdr_orders_noise_levels(rng):
    s = rng.standard_normal(16000); n = rng.standard_normal(16000)
    assert si_sdr(s + 0.1 * n, s) > si_sdr(s + 0.5 * n, s) > si_sdr(s + n, s)
    assert abs(si_sdr(s + n, s)) < 1.0  # equal power ≈ 0 dB


def test_leakage_attributes_interferer(rng):
    s = rng.standard_normal(16000); o = rng.standard_normal(16000)
    pb = projection_breakdown(s + 0.1 * o, s, [o], None)
    assert -21 < pb["interferer_leakage_db"][0] < -19
