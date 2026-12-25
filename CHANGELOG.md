# Changelog

## Unreleased

* The live-engine model test scales its throughput expectations (windows completed, distinct speakers
  served) with the engine's measured window time instead of assuming hosted-runner CPU speed, so it
  passes on a slow CPU where the engine degrades as documented; the invariants (no audio gaps, clean
  restart, degrade-or-keep-up) stay strict (#15).

## v0.2.0: Programmable Attention (2026-12-26, experimental)

*Small models. Massive possibilities.*

Fusion Studio connects PHANTOM to [PROJECT ECHO](https://github.com/Tech-Side-Quest/project-echo): one visible person
is selected (click, keys or hand gesture), and only their extracted, epoch-tagged speech reaches ECHO. Measured on
synthetic input only; see [EP.006 benchmarks](docs/EP006_BENCHMARKS.md) and
[known limitations](docs/EP006_KNOWN_LIMITATIONS.md). Requires [ECHO v0.2.0](https://github.com/Tech-Side-Quest/project-echo/releases/tag/v0.2.0) (Apple Silicon Mac).

* **Fusion Studio** (`#/fusion`, `/ws/fusion`): modes LIVE / ECHO / GESTURE / COMPARE, timing presets FAST / STABLE /
  QUALITY, live lifecycle states, ECHO transcript and decision panel, 9:16 recording views, END SESSION that clears
  everything, opt-in diagnostics with `scripts/replay_diagnostics.py`.
* **Live engine:** SELECTED mode (Falcon on one chosen face), configurable hop and guard, selection epochs on every
  chunk, automatic fallback to the 500 ms hop on overload, fault isolation (a failing window no longer stops the
  engine; guard 0 ms is refused). Live Studio's own behaviour is unchanged.
* **Attention controller** (`backend/fusion/`): one selection path; target lost → `TARGET_UNCERTAIN`, never
  reassigned; utterance segmenter with pre-roll, adaptive hangover and half-duplex; loopback-only ECHO client.
* **Gesture selection:** pointing dwell and open palm, MediaPipe Hand Landmarker (new optional model, fetched by
  `fetch_models.py --all`), owner-face exclusion, ambiguity rules, cooldown.
* **Consent enrolment** (optional, memory only): WeSpeaker similarity, labelled uncalibrated.
* **Fusion Studio playback:** adaptive lead and catch-up, so the delay no longer stays at whatever the first chunks had.
* **Fixes found while building it:** `/api/status` returned HTTP 500 when a camera reported identical frame
  timestamps (infinite fps); NaN and infinity are now sent as null.
* **Pre-publication audit fixes:** two hands selecting different people now select nobody; Live Studio is refused
  with a clear message (WebSocket close 1013) while Fusion holds the engine; starting Fusion twice no longer
  duplicates its workers; malformed WebSocket messages get an error reply instead of ending the session;
  diagnostics replay ids are validated.
* **Benchmarks:** `ep006_live` (engine sweep), `ep006_fusion` (routing against a headless ECHO; `EP006_ASR` selects
  the recogniser), `ep006_asr_export` (extraction × speech recognition, optional Falcon-Big evaluation),
  `tests/browser/qa_fusion.py`.
* **Docs:** EP.006 architecture, benchmarks, integration guide, model manifest, known limitations, speech-recognition
  study, demonstration report; `MODEL_LICENSES.md`.
* Offline pages say CONSISTENT instead of VERIFIED for voiceprint matches (similarity, not verification).
* **Community:** thanks to [@CodeWithAdarsh007](https://github.com/CodeWithAdarsh007) for polishing the Linux
  EGL/GLES check from the #10 review ([#13](https://github.com/Tech-Side-Quest/phantom/pull/13), fixes #11): the
  missing-library message says "they/them" when both libraries are missing, and the status is computed once instead
  of once per library. New issue [#15](https://github.com/Tech-Side-Quest/phantom/issues/15) tracks a live-engine
  model test that assumes at least hosted-runner CPU speed (from the CPU numbers in #12).
* Tested on an Apple M4 only. Windows, Linux and NVIDIA are untested for these features.

## v0.1.1 (2026-12-26)

Tagged at `197523a`, the last commit before EP.006, so it contains only the fixes below on top of v0.1.0.

Thanks to [@CodeWithAdarsh007](https://github.com/CodeWithAdarsh007) for the three fixes below and the Linux CPU
validation run behind them ([#10](https://github.com/Tech-Side-Quest/phantom/pull/10)): PHANTOM's first community
contribution.

* Linux first-run fixes: `doctor.py` and the setup self-test now check that `libEGL.so.1` and
  `libGLESv2.so.2` can be loaded (MediaPipe needs them for face tracking). Previously both reported
  success on a machine without them and the first processed video failed at the tracking stage;
  now the problem is reported up front with the `sudo apt install libegl1 libgles2` hint.
* Optional-model tests (WeSpeaker, TIGER) skip instead of failing on a core install without those models.
* Dashboard copy says "this computer" instead of "this Mac", so it is correct on Linux and Windows too.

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
