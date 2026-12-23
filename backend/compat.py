"""Small cross-platform workarounds, kept in one place."""
from __future__ import annotations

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
