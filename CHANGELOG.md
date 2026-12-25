# Changelog

## Unreleased (queued for v0.1.1)

Thanks to [@CodeWithAdarsh007](https://github.com/CodeWithAdarsh007) for the three fixes below and the Linux CPU
validation run behind them ([#10](https://github.com/Tech-Side-Quest/phantom/pull/10)): PHANTOM's first community
contribution.

* Linux first-run fixes: `doctor.py` and the setup self-test now check that `libEGL.so.1` and
  `libGLESv2.so.2` can be loaded (MediaPipe needs them for face tracking). Previously both reported
  success on a machine without them and the first processed video failed at the tracking stage;
  now the problem is reported up front with the `sudo apt install libegl1 libgles2` hint.
* Optional-model tests (WeSpeaker, TIGER) skip instead of failing on a core install without those models.
* Dashboard copy says "this computer" instead of "this Mac", so it is correct on Linux and Windows too.
* Polish from the #10 review (#11): the missing-library message uses "they/them" when both libraries are
  missing, and the EGL/GLES status is computed once instead of once per library.

## v0.1.0: first public release (experimental)

First public release of PROJECT PHANTOM (Tech Side Quest EP.005).

* Offline multi-speaker audio-visual extraction:
  * YuNet + MediaPipe mouth crops and a multi-face tracker;
  * Falcon per face, with chunked extraction for any clip length;
  * WeSpeaker identity checks.
* Dashboard pages: Video Lab mixer (fader, mute, solo, click-a-face, A/B, WAV/MP4 export), Live Studio
  (experimental, buffered), Signal Lab, Model Stack, Benchmark Arena with synthetic scenarios and controlled
  experiments, Transcripts (optional Whisper), Settings and Production mode.
* Cross-platform Python scripts: `setup.py`, `start.py`, `stop.py`, `doctor.py`, `benchmark.py`. They replace
  the earlier Bash and PowerShell scripts.
* `PHANTOM_DEVICE=auto|cuda|mps|cpu`. Auto selection warms the model up on the chosen device and falls back
  to the CPU on failure.
* Security: a `Host` header check against DNS rebinding.
* Opt-in Whisper download: `scripts/fetch_models.py --whisper`.
* Live engine: overload is weighted by how many hops a window took, so slow (CPU-only) machines degrade
  instead of lagging without limit.
* Linux: `libegl1` and `libgles2` are required by MediaPipe. Pillow 13.0.0 (security advisories).
* Tested on an Apple M4 (MPS and CPU). Windows and Linux: unit tests and real-model tests pass on GitHub's
  CPU-only hosted runners; not yet confirmed on real PCs. CUDA: untested.
