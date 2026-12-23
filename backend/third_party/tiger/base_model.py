"""Inference-only base class (PROVENANCE: TIGER look2hear/models/base_model.py, Apache-2.0).
The huggingface_hub mixin and training helpers are removed; behaviour of forward() is unchanged."""
import torch.nn as nn


class BaseModel(nn.Module):
    def __init__(self, sample_rate, in_chan=1):
        super().__init__()
        self._sample_rate = sample_rate
        self._in_chan = in_chan

    def sample_rate(self):
        return self._sample_rate
