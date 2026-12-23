# Falcon runtime (vendored, unmodified)

Source: https://github.com/JusperLee/Falcon at commit `398f92215b13476e5a11c9dd583dd6f8b32483b5`
(`studio/falcon_runtime.py`, `studio/falcon_model/`, `configs/Falcon.yml`, `LICENSE`). Apache-2.0, see
`LICENSE`. Authors: Kai Li et al.

Every file here is **byte-identical** to that commit (checked file by file for the v0.1.0 release).
PHANTOM's own code imports it from `backend/separation/falcon.py`. `falcon_model/PROVENANCE.md` is the
upstream authors' description of how their inference copy differs from their training code.

If you change a file here, keep the Apache-2.0 notice, add a line describing the change below, and run
`tests/model/test_models_real.py` to confirm the output still matches.

## PHANTOM changes

None.
