"""Central configuration for PHANTOM. Everything is local; no value here enables a network call."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = Path(os.environ.get("PHANTOM_DATA_DIR", ROOT / "data"))
SESSIONS_DIR = DATA_DIR / "sessions"
UPLOADS_DIR = DATA_DIR / "uploads"
BENCH_DIR = DATA_DIR / "benchmarks"
PRODUCTION_DIR = ROOT / "production_assets"
FRONTEND_DIST = ROOT / "frontend" / "dist"
REGISTRY_PATH = ROOT / "configs" / "model_registry.json"
BENCH_RESULTS_PATH = ROOT / "artifacts" / "benchmarks"

# Falcon's native format (verified against the pinned upstream runtime).
SAMPLE_RATE = 16_000
VIDEO_FPS = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // VIDEO_FPS  # 640
WINDOW_SAMPLES = 32_000
WINDOW_FRAMES = 50
CROP_SIZE = 96

HOST = os.environ.get("PHANTOM_HOST", "127.0.0.1")
PORT = int(os.environ.get("PHANTOM_PORT", "8790"))

# Never let huggingface_hub send its download-count HEAD request or any telemetry.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")  # no OpenTelemetry export, even if an SDK gets installed


@dataclass
class ProcessingSettings:
    """Every value that changes model input or output. Part of the cache key."""
    max_speakers: int = 3
    device: str = "auto"
    # Offline extraction: chunk length kept per pass, plus causal left context.
    chunk_seconds: float = 8.0
    context_seconds: float = 4.0
    analysis_max_side: int = 1280
    av_offset_ms: float = 0.0  # user correction added to the measured container offset
    min_track_seconds: float = 1.0
    enhancement: bool = False
    falcon_variant: str = "small"

    def cache_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class AppSettings:
    session_retention_days: int = 0  # 0 = keep until the user deletes
    performance_mode: str = "BALANCED"
    extra: dict = field(default_factory=dict)


def ensure_dirs() -> None:
    for d in (DATA_DIR, SESSIONS_DIR, UPLOADS_DIR, BENCH_DIR, BENCH_RESULTS_PATH):
        d.mkdir(parents=True, exist_ok=True)
