"""Release checks that must pass on macOS, Linux and Windows: device selection, the cross-platform scripts,
path handling and the privacy of the diagnostics output. No model weights needed."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from backend import devices

ROOT = Path(__file__).resolve().parents[2]


def test_requested_device_honours_env(monkeypatch):
    monkeypatch.delenv("PHANTOM_DEVICE", raising=False)
    assert devices.requested("auto") == "auto"
    assert devices.requested(None) == "auto"
    monkeypatch.setenv("PHANTOM_DEVICE", "cpu")
    assert devices.requested("auto") == "cpu"
    assert devices.requested("mps") == "mps"  # an explicit choice beats the environment
    monkeypatch.setenv("PHANTOM_DEVICE", " CUDA ")
    assert devices.requested("auto") == "cuda"
    monkeypatch.setenv("PHANTOM_DEVICE", "rocm")
    with pytest.raises(ValueError):
        devices.requested("auto")
    with pytest.raises(ValueError):
        devices.requested("xpu")


def test_device_report_matches_this_machine(monkeypatch):
    import torch
    monkeypatch.delenv("PHANTOM_DEVICE", raising=False)
    r = devices.report()
    assert r["cuda_available"] == torch.cuda.is_available()
    assert r["mps_available"] == torch.backends.mps.is_available()
    expected = "cuda" if r["cuda_available"] else "mps" if r["mps_available"] else "cpu"
    assert r["auto_choice"] == expected
    monkeypatch.setenv("PHANTOM_DEVICE", "cpu")
    assert devices.report()["auto_choice"] == "cpu"


def test_unavailable_device_fails_loudly(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        devices._pick("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert devices._pick("auto") == "cpu"  # the universal fallback


def test_upstream_pick_device_agrees():
    """The diagnostic copy must not drift from the loader the models really use."""
    sys.path.insert(0, str(ROOT / "backend" / "third_party" / "falcon"))
    from falcon_runtime import pick_device
    for req in ("auto", "cpu"):
        assert pick_device(req) == devices._pick(req)


def test_scripts_are_stdlib_only_at_import_time():
    """setup.py and doctor.py must run on a bare Python before the venv exists."""
    stdlib = set(sys.stdlib_module_names) | {"_venv", "__future__"}
    for name in ("setup.py", "doctor.py", "start.py", "stop.py", "_venv.py", "benchmark.py"):
        tree = ast.parse((ROOT / "scripts" / name).read_text())
        for node in tree.body:  # module level only; heavy imports happen inside functions, after ensure_venv
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            for m in mods:
                assert m.split(".")[0] in stdlib, f"{name} imports {m} at module level"


def test_no_shell_strings_or_hardcoded_user_paths():
    offenders = []
    for p in list((ROOT / "backend").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        if "third_party" in p.parts:
            continue
        src = p.read_text()
        for bad in ("shell=True", "/Users/", "C:\\\\Users", "/home/"):
            if bad in src:
                offenders.append(f"{p.relative_to(ROOT)}: {bad}")
    assert not offenders, offenders


def test_doctor_output_is_scrubbed():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "doctor.py"), "--json"], capture_output=True,
                         text=True, cwd=ROOT, timeout=300)
    text = out.stdout
    data = json.loads(text)
    assert {"system", "python", "tools", "models", "frontend", "ports"} <= set(data)
    for secret in {str(ROOT), str(Path.home()), os.environ.get("USER"), os.environ.get("USERNAME")}:
        if secret and len(secret) > 2:
            assert secret not in text


def test_stop_without_server_is_harmless(tmp_path):
    pid = ROOT / "runtime" / "phantom.pid"
    if pid.exists():
        pytest.skip("a PHANTOM server from this folder is running")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "stop.py")], capture_output=True, text=True,
                         cwd=ROOT, timeout=120)
    assert out.returncode == 0 and "not running" in out.stdout


def test_mediapipe_survives_a_broken_portaudio(monkeypatch):
    """Headless Linux: `import sounddevice` raises PortAudioError (not OSError). MediaPipe must still import."""
    import importlib.abc
    from backend.compat import guard_sounddevice

    class Broken(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "sounddevice":
                raise RuntimeError("Error initializing PortAudio: Unanticipated host error")
            return None

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    guard_sounddevice()
    assert sys.modules["sounddevice"] is None
    with pytest.raises(ImportError):
        import sounddevice  # noqa: F401
    import importlib
    audio_record = importlib.import_module("mediapipe.tasks.python.audio.core.audio_record")  # imports sounddevice
    audio_record = importlib.reload(audio_record)  # in case an earlier test already imported it
    assert audio_record.sd is None


def test_linux_gl_check_flags_missing_egl_and_gles():
    """Regression: doctor/self-test passed without libEGL, then the first video failed at tracking.

    MediaPipe dlopens libEGL/libGLESv2 when the Face Landmarker is created, not at import time,
    so the check must try loading them (mocked here, so it runs on every platform)."""
    from backend.compat import linux_gl_problems, linux_gl_status

    def missing(soname):
        raise OSError(f"{soname}: cannot open shared object file: No such file or directory")

    assert linux_gl_status("linux", loader=missing) == {"libEGL.so.1": "MISSING", "libGLESv2.so.2": "MISSING"}
    calls = []

    def counting_missing(soname):
        calls.append(soname)
        raise OSError(f"{soname}: cannot open shared object file: No such file or directory")

    problems = linux_gl_problems("linux", loader=counting_missing)
    assert len(problems) == 1
    assert "libEGL.so.1" in problems[0] and "libGLESv2.so.2" in problems[0]
    assert "sudo apt install libegl1 libgles2" in problems[0]
    # Both libraries missing: plural wording, and the status is computed once,
    # so the loader runs once per library, not once per library per check.
    assert "but they could not be loaded" in problems[0]
    assert "Install them with:" in problems[0]
    assert calls == ["libEGL.so.1", "libGLESv2.so.2"]

    def only_egl_missing(soname):
        if soname == "libEGL.so.1":
            raise OSError("libEGL.so.1: cannot open shared object file")
        return object()

    assert linux_gl_status("linux", loader=only_egl_missing) == {"libEGL.so.1": "MISSING", "libGLESv2.so.2": "ok"}
    single = linux_gl_problems("linux", loader=only_egl_missing)[0]
    assert "sudo apt install libegl1 " in single
    # One library missing: singular wording stays.
    assert "but it could not be loaded" in single
    assert "Install it with:" in single


def test_linux_gl_check_passes_when_libraries_load_and_skips_other_platforms():
    from backend.compat import linux_gl_problems, linux_gl_status

    assert linux_gl_status("linux", loader=lambda soname: object()) == {"libEGL.so.1": "ok", "libGLESv2.so.2": "ok"}
    assert linux_gl_problems("linux", loader=lambda soname: object()) == []
    for platform_name in ("darwin", "win32"):  # no false positives where MediaPipe needs no EGL
        def explode(soname):
            raise AssertionError("loader must not be called off Linux")
        assert linux_gl_status(platform_name, loader=explode) == {}
        assert linux_gl_problems(platform_name, loader=explode) == []
