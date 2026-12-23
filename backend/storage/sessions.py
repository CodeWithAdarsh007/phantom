"""Session storage: one directory per processed recording, JSON metadata, deletable artefacts."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path

from backend.config import SESSIONS_DIR, ensure_dirs

SPEAKER_COLORS = ["#D7FF38", "#76B8FF", "#C3AEFF", "#FF9F5A", "#5AF2C8", "#FF7AC6"]


def file_sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        read = 0
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            read += len(chunk)
            if limit and read >= limit:
                break
    return h.hexdigest()


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def session_dir(sid: str) -> Path:
    if not sid or "/" in sid or ".." in sid or sid.startswith("."):
        raise ValueError("invalid session id")
    return SESSIONS_DIR / sid


def load(sid: str) -> dict:
    p = session_dir(sid) / "session.json"
    if not p.is_file():
        raise FileNotFoundError(sid)
    return json.loads(p.read_text())


def save(meta: dict) -> None:
    d = session_dir(meta["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "session.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(d / "session.json")


def list_sessions() -> list[dict]:
    ensure_dirs()
    out = []
    for p in sorted(SESSIONS_DIR.glob("*/session.json"), reverse=True):
        try:
            m = json.loads(p.read_text())
            out.append({k: m.get(k) for k in ("id", "name", "status", "created", "duration", "n_speakers",
                                               "classification", "cache_key", "error")})
        except Exception:
            continue
    return out


def find_by_cache_key(key: str) -> dict | None:
    for s in list_sessions():
        if s.get("cache_key") == key and s.get("status") == "ready":
            return load(s["id"])
    return None


def delete(sid: str) -> None:
    d = session_dir(sid)
    if d.is_dir():
        shutil.rmtree(d)


def delete_derived(sid: str, what: str) -> list[str]:
    """Delete one class of derived data: embeddings | transcripts | crops | all_derived."""
    d = session_dir(sid)
    removed = []
    targets = {
        "embeddings": ["embeddings"],
        "transcripts": ["transcripts"],
        "crops": ["analysis/crops"],
        "all_derived": ["embeddings", "transcripts", "analysis", "audio", "exports", "enhanced"],
    }[what]
    for t in targets:
        p = d / t
        if p.exists():
            shutil.rmtree(p) if p.is_dir() else p.unlink()
            removed.append(t)
    return removed
