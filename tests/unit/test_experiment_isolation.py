"""Controlled experiments must never reach inference (no leakage of the answers).

backend.experiments builds composites, holds the reference stems and scores PHANTOM's output. The pipeline
that PHANTOM runs on an upload must not be able to see any of that. These tests check it statically (no
inference module imports backend.experiments; the API imports it only inside the experiment endpoints) and
check the pure helpers the generator and evaluator rely on.
"""
import ast
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


def _imports(path: Path) -> list[tuple[str, int, bool]]:
    """(module, line, top_level) for every import in a file."""
    tree = ast.parse(path.read_text())
    top = {id(n) for n in tree.body}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name, node.lineno, id(node) in top) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:  # relative import: resolve against the file's package
                pkg = path.relative_to(ROOT).with_suffix("").parts[:-node.level]
                mod = ".".join(pkg + ((mod,) if mod else ()))
            out.append((mod, node.lineno, id(node) in top))
            out += [(f"{mod}.{a.name}", node.lineno, id(node) in top) for a in node.names]
    return out


def _hits_experiments(mod: str) -> bool:
    return mod == "backend.experiments" or mod.startswith("backend.experiments.")


def test_no_inference_module_imports_experiments():
    offenders = []
    for p in BACKEND.rglob("*.py"):
        rel = p.relative_to(BACKEND)
        if rel.parts[0] in ("experiments", "__pycache__") or rel == Path("api/app.py"):
            continue
        offenders += [f"{rel}:{ln}" for mod, ln, _ in _imports(p) if _hits_experiments(mod)]
    assert not offenders, f"inference code imports backend.experiments: {offenders}"


def test_api_imports_experiments_only_lazily():
    hits = [(mod, ln, top) for mod, ln, top in _imports(BACKEND / "api" / "app.py") if _hits_experiments(mod)]
    assert hits, "expected the experiment endpoints to import backend.experiments lazily"
    assert not any(top for _, _, top in hits), "backend.experiments must not be imported at module level"


def test_importing_the_app_does_not_load_experiments():
    import subprocess
    import sys
    code = ("import sys; import backend.api.app, backend.pipeline; "
            "print(any(m.startswith('backend.experiments') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ------------------------------------------------------------------------------------- audio mixing
def _fake_sources(monkeypatch, rate):
    from backend.experiments import composite
    rng = np.random.default_rng(0)
    takes = [(0.3 * rng.standard_normal(rate * 2)).astype(np.float32) * g for g in (1.0, 0.5, 2.0)]
    monkeypatch.setattr(composite.mio, "decode_audio", lambda p, rate: takes[int(str(p))])
    infos = [SimpleNamespace(audio_start=a, video_start=0.0) for a in (0.1, 0.0, 0.05)]
    return takes, {"sources": [Path("0"), Path("1"), Path("2")], "infos": infos}


def test_build_audio_mixture_is_sum_of_stems_with_one_common_gain(monkeypatch):
    from backend.experiments.composite import AUDIO_RATE, CompositeConfig, build_audio
    takes, an = _fake_sources(monkeypatch, AUDIO_RATE)
    n = AUDIO_RATE * 2
    out = build_audio(an, CompositeConfig(levels="natural", peak_dbfs=-3.0), n)
    stems = [s["audio"] for s in out["stems"]]
    assert np.allclose(np.sum(stems, axis=0), out["mixture"], atol=1e-6)
    assert out["clipped_samples"] == 0
    assert out["mixture_peak_dbfs"] == pytest.approx(-3.0, abs=0.01)
    # natural levels: every stem gets the same (common) gain, so relative levels survive
    c = 10 ** (out["common_gain_db"] / 20)
    for s, take in zip(out["stems"], takes):
        assert s["gain_db"] == 0.0
        off = s["offset_samples"]
        mid = slice(off + 1000, off + 5000)  # away from the 10 ms fades
        assert np.allclose(s["audio"][mid], take[1000:5000] * c, atol=1e-5)
    # offsets follow the container: audio 0.1 s after video lands 0.1 s in
    assert [s["offset_samples"] for s in out["stems"]] == [int(0.1 * AUDIO_RATE), 0, int(0.05 * AUDIO_RATE)]
    assert np.all(out["stems"][0]["audio"][: int(0.1 * AUDIO_RATE)] == 0)


def test_build_audio_equal_levels_and_noise(monkeypatch):
    from backend.experiments.composite import AUDIO_RATE, CompositeConfig, build_audio
    _, an = _fake_sources(monkeypatch, AUDIO_RATE)
    out = build_audio(an, CompositeConfig(levels="equal", noise="pink", noise_snr_db=10.0), AUDIO_RATE * 2)
    gains = [s["gain_db"] for s in out["stems"]]
    assert gains[1] > gains[0] > gains[2]  # the quiet take is raised, the loud one lowered
    speech = np.sum([s["audio"] for s in out["stems"]], axis=0)
    assert np.allclose(speech + out["noise"], out["mixture"], atol=1e-6)
    snr = 10 * np.log10(np.mean(speech.astype(np.float64) ** 2) / np.mean(out["noise"].astype(np.float64) ** 2))
    assert snr == pytest.approx(10.0, abs=0.3)
    with pytest.raises(ValueError):
        build_audio(an, CompositeConfig(levels="loud"), AUDIO_RATE * 2)


# ------------------------------------------------------------------------------------- image helpers
def test_guided_filter_keeps_flat_and_follows_edges():
    from backend.experiments.composite import guided_filter
    g = np.zeros((40, 40), np.float32)
    g[:, 20:] = 1.0
    flat = guided_filter(g, np.full_like(g, 0.5), 4, 1e-3)
    assert np.allclose(flat, 0.5, atol=1e-4)
    # a blurry alpha ramp (cols 14–26) around a sharp edge in the guide (col 20) gets pulled toward the edge
    soft = np.clip((np.arange(40, dtype=np.float32) - 14) / 12, 0, 1)[None].repeat(40, 0)
    out = guided_filter(g, soft, 4, 1e-4)
    assert out[:, 17].mean() < soft[:, 17].mean() and out[:, 23].mean() > soft[:, 23].mean()


def test_cover_and_solve_layout_move_the_front_layer_clear():
    from backend.experiments.composite import CompositeConfig, _cover, coverage_report, solve_layout
    w, h, n = 400, 200, 3
    mask = np.zeros((h // 4, w // 4), bool)
    mask[:, 40:60] = True  # front person occupies x 160–240 (full-res)
    face_back = [180, 40, 220, 80]
    assert _cover(face_back, mask, 0) > 0.9
    assert _cover(face_back, mask, 100) == 0.0
    masks = {0: [np.zeros_like(mask)] * n, 1: [mask] * n}
    faces = {0: [face_back] * n, 1: [[205, 40, 235, 80]] * n}
    shifts = solve_layout([0, 1], masks, faces, w, h, CompositeConfig(max_shift_frac=0.4, face_cover_p99=0.03))
    assert shifts[0] == 0.0 and shifts[1] > 0  # front face is right of the back face, so it moves right
    rep = coverage_report([0, 1], masks, faces, {0: shifts[0], 1: shifts[1]})
    assert rep["source_1"]["p99"] <= 0.03


# ------------------------------------------------------------------------------------- metric helpers
def test_best_lag_and_shift_undo_a_delay():
    from backend.experiments.evaluate import best_lag, shift
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(16000).astype(np.float32)
    est = np.concatenate([np.zeros(37, np.float32), ref[:-37]]) * 0.5
    k, corr = best_lag(est, ref, 400)
    assert k == 37 and corr > 0.99
    assert np.allclose(shift(est, k)[:-37], 0.5 * ref[:-37])
    assert shift(est, 0) is est


def test_preservation_counts_dropped_words():
    from backend.experiments.evaluate import preservation
    rng = np.random.default_rng(2)
    ref = (0.1 * rng.standard_normal(16000 * 4)).astype(np.float32)
    assert preservation(ref.copy(), ref)["preserved_fraction"] == 1.0
    est = ref.copy()
    est[: 16000] = 0  # first second dropped = 2 of 8 half-second segments
    assert preservation(est, ref)["preserved_fraction"] == pytest.approx(0.75)


# ------------------------------------------------------------------------------------- API labelling
def test_session_classification_allowlist(data_dir):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app
    from backend.storage import sessions as store
    sid = store.new_session_id()
    store.save({"id": sid, "name": "t", "status": "ready", "created": "now", "duration": 1.0, "n_speakers": 0,
                "classification": "USER RECORDING"})
    with TestClient(create_app(), base_url="http://127.0.0.1:8790") as c:
        r = c.patch(f"/api/sessions/{sid}", json={"classification": "CONTROLLED COMPOSITE"})
        assert r.status_code == 200 and r.json()["classification"] == "CONTROLLED COMPOSITE"
        for bad in ("SYNTHETIC MIXTURE", "LIVE", ""):
            assert c.patch(f"/api/sessions/{sid}", json={"classification": bad}).status_code == 422
        assert store.load(sid)["classification"] == "CONTROLLED COMPOSITE"
        # experiment paths are confined to data/experiments
        assert c.get("/api/experiments/..%2F..%2Fconfigs").status_code in (400, 404)
        assert c.get("/api/experiments/x/audio/..%2F..%2Fexperiment.json").status_code in (400, 404)
        r = c.post("/api/experiments", files=[("files", ("a.txt", io.BytesIO(b"x"), "text/plain"))])
        assert r.status_code in (400, 415, 422)
    store.delete(sid)
