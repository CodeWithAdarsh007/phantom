"""Separation backend interface. The dashboard and mixer only depend on this contract."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


class Cancelled(Exception):
    pass


@dataclass
class ExtractionResult:
    audio: np.ndarray  # float32, 16 kHz, same length as the input mixture
    backend: str
    windows: list[dict] = field(default_factory=list)  # model input/output windows (sample ranges)
    inference_ms: float = 0.0
    device: str = "cpu"


class TargetExtractor(Protocol):
    name: str

    def extract(self, mixture: np.ndarray, condition, progress: ProgressFn | None = None,
                cancel: CancelFn | None = None) -> ExtractionResult: ...
