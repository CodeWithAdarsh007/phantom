#!/usr/bin/env python3
"""Build a CONTROLLED COMPOSITE experiment from 2–6 takes of the same static camera view.

  .venv/bin/python scripts/make_composite.py take_a.mov take_b.mov take_c.mov --name "Same speaker x3"
  options: --levels natural|equal  --gain-db 0,0,-3  --noise pink|<file> --snr 10  --shifts 120,0,0  --seconds 8

Writes data/experiments/<id>/: input/composite.mov (the only file PHANTOM may be given) and references/
(clean stems, layout, share copy). Nothing here runs speaker extraction.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.experiments.composite import CompositeConfig, make_experiment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sources", nargs="+", type=Path)
ap.add_argument("--name", default="controlled composite")
ap.add_argument("--levels", default="natural", choices=["natural", "equal"])
ap.add_argument("--gain-db", default="")
ap.add_argument("--noise", default=None)
ap.add_argument("--snr", type=float, default=10.0)
ap.add_argument("--shifts", default="")
ap.add_argument("--seconds", type=float, default=None)
ap.add_argument("--crf", type=int, default=14)
a = ap.parse_args()
cfg = CompositeConfig(levels=a.levels, gains_db=[float(x) for x in a.gain_db.split(",") if x],
                      noise=a.noise, noise_snr_db=a.snr, shifts=[float(x) for x in a.shifts.split(",")] if a.shifts else None,
                      max_seconds=a.seconds, crf=a.crf)
d = make_experiment([p.resolve() for p in a.sources], a.name, cfg)
print(d)
