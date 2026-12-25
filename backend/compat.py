"""Small cross-platform workarounds, kept in one place."""
from __future__ import annotations

import ctypes
import sys


def guard_sounddevice() -> None:
    """Let `import mediapipe` work on machines where PortAudio cannot start (e.g. headless Linux).

    MediaPipe imports `sounddevice` for its optional audio-recording helper and tolerates OSError/ImportError,
    but on a Linux machine with PortAudio installed and no audio server, `import sounddevice` raises
    `sounddevice.PortAudioError` instead, which breaks `import mediapipe`. PHANTOM never records through
    sounddevice (capture runs in the browser), so a failed import is recorded as "absent".
    """
    if "sounddevice" in sys.modules:
        return
    try:
        import sounddevice  # noqa: F401
    except OSError:
        pass  # MediaPipe handles this one itself
    except Exception:  # noqa: BLE001 - PortAudioError and friends
        sys.modules["sounddevice"] = None  # later imports raise ImportError, which MediaPipe tolerates


# MediaPipe's native library dlopens these on Linux when the Face Landmarker is first created
# (backend/vision/landmarks.py), i.e. at the tracking stage of the first processed video.
# Importing mediapipe succeeds without them, so package checks alone cannot see the problem.
_LINUX_GL_LIBS = (("libEGL.so.1", "libegl1"), ("libGLESv2.so.2", "libgles2"))


def linux_gl_status(platform_name: str | None = None, loader=None) -> dict[str, str]:
    """Loadability of the Linux system libraries MediaPipe needs: {soname: "ok" | "MISSING"}.

    Empty on macOS/Windows, where MediaPipe does not need them. Loading with ctypes.CDLL is the
    same dlopen MediaPipe performs, so a library that passes here is one it can open too.
    """
    if (platform_name or sys.platform) != "linux":
        return {}
    load = loader or ctypes.CDLL
    status = {}
    for soname, _pkg in _LINUX_GL_LIBS:
        try:
            load(soname)
            status[soname] = "ok"
        except OSError:
            status[soname] = "MISSING"
    return status


def linux_gl_problems(platform_name: str | None = None, loader=None) -> list[str]:
    """Human-readable problems for missing Linux EGL/GLES libraries, with the install hint."""
    status = linux_gl_status(platform_name, loader)
    missing = [(s, p) for s, p in _LINUX_GL_LIBS if status.get(s) == "MISSING"]
    if not missing:
        return []
    libs = " and ".join(s for s, _ in missing)
    pkgs = " ".join(p for _, p in missing)
    pronoun, verb = ("they", "them") if len(missing) > 1 else ("it", "it")
    return [f"MediaPipe face tracking needs {libs} on Linux, but {pronoun} could not be loaded; "
            f"the first processed video would fail at the tracking stage. "
            f"Install {verb} with: sudo apt install {pkgs} "
            f"(Fedora: sudo dnf install mesa-libEGL mesa-libGLES; see docs/INSTALL_LINUX.md), "
            f"then rerun python scripts/doctor.py"]
