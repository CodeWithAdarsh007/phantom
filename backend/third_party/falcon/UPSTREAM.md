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

None to upstream files.

Added (EP.006, optional Falcon-Big evaluation): `configs/FalconBig.yml`, a byte copy of `config.yaml` from
https://huggingface.co/JusperLee/Falcon-Big at revision `676a37c01b715056e529a79c87dcf16ad9fabd02`, which the
model card describes as a copy of `studio/configs/FalconBig.yml` (Apache-2.0). Weights: `falcon-big.pt`,
49,645,087 bytes, sha256 `ce2a92a3188e8069e979f23aaec21cb6d439170aaf4002b4eaa234f0486e037e` (the Hub's LFS oid).
