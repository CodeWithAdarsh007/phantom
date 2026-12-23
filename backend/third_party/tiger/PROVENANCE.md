# TIGER (vendored, inference only)

Source: https://github.com/JusperLee/TIGER at commit 9f18d4a10a7137e1ce8052cfb62215179f1287b6 (MIT, see LICENSE).

| File here | Upstream file | Change |
|---|---|---|
| tiger.py | look2hear/models/tiger.py | import path of `layers`; `.type(input.type())` → `.to(dtype=input.dtype)` (fails on MPS, identical on CPU); a debug `print` disabled |
| base_model.py | look2hear/models/base_model.py | reduced to constructor + sample-rate accessor (no huggingface_hub mixin) |
| layers/activations.py, layers/normalizations.py | look2hear/layers/ | unchanged |

Weights: https://huggingface.co/JusperLee/TIGER-speech-tiny revision 63c431b0639a6cbe8b923a99ab2e809ee610ad33, loaded with safetensors and strict key matching.
