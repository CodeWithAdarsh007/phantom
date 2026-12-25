# Known limitations

Measured where possible (numbers from `artifacts/benchmarks/`, SYNTHETIC GRID mixtures unless stated).

Fusion Studio and programmable attention (EP.006) have their own list: [EP006_KNOWN_LIMITATIONS.md](EP006_KNOWN_LIMITATIONS.md).

## Separation quality

* **It does not hear what the camera cannot see.** Falcon needs the target's mouth. With the face
  hidden it is fed the last crop: S11 (face occluded 4 s) scores 0.2 dB SI-SDR inside the window; S12
  (person leaves the frame but keeps talking) scores −14.3 dB while off screen. Voice-only extraction
  (PHANTOM LOCK) is deferred: see `artifacts/benchmarks/lock.json`.
* **Similar voices leak.** Two similar male voices (S05): only +2.1 dB SI-SDRi; the audio-only TIGER
  baseline with *oracle* assignment reached +5.8 dB there. Three similar voices (S06): +4.5 dB.
* **Three speakers is much harder than two.** Two speakers: +11.8 dB mean SI-SDRi. Three: +6.6 dB, with
  the two female voices at +4.8 and +3.8 dB. A quiet speaker 10 dB below the others (S04) gets +2.5 dB.
* **Small faces.** GRID faces are ≈100 px in a 1280×720 frame; lip detail is limited. Larger faces
  (typical webcam framing) should do better, but that has not been measured with real people yet.
* **DeepFilterNet3 did not improve SI-SDR anywhere.** Across all 15 scenarios it changed SI-SDR by
  −0.9 to +0.2 dB (including the single-speaker fan-noise case, −0.7 dB). SI-SDR penalises the spectral
  changes it makes, so this does not settle whether it *sounds* better; no listening test was done.
  It does not remove other voices. It is an A/B option, off by default.
* **Extraction is not cancellation.** Muting a person removes them from PHANTOM's output, not from the room.

## Live mode

* **Near-real-time, not real-time.** About 1.0–1.3 s end to end in Chrome at 2 s context (80 ms guard +
  up to one 500 ms hop + compute + jitter buffer). The UI labels it BUFFERED.
* **Context length trades quality for faces per hop.** 2 s context: +4.8 dB for the strongest S03
  speaker in live mode vs +11.3 dB offline. 4 s context: +9.3 dB, but ≈310 ms of compute per face, so
  about one face per hop on an M-series Air. MAX (3 faces at 2 s) overloads and drops to 2 faces with a warning.
* **No echo cancellation.** Use headphones; speakers feed PHANTOM's own output back into the mic.
* Live mode was tested with Chrome's file-backed fake camera/mic (synthetic S03 clip) and an engine-level
  real-time harness. **It has not been tested with a real webcam, real people, or Safari/Firefox.**
* **Live audio depends on the Mac's output device actually rendering.** During automated QA a bare Web
  Audio context in Chrome froze (clock advanced 0.005 s in 1.5 s) while the Mac was idle, which starves
  the capture worklet. PHANTOM now shows an error notice when its audio clock stops advancing; if you see
  it, check the output device in System Settings and reload. The automated QA ran Chrome with
  `--disable-audio-output` to get past it. PHANTOM never changes system audio routing.

## Identity

* Voiceprints are session-local and uncalibrated cosine scores; VERIFIED/UNCERTAIN/MISMATCH thresholds were
  set on GRID English speech. WeSpeaker was trained mostly on English (VoxCeleb).
* Two people who swap seats keep their IDs only if the tracker follows the crossing or their clothing/face
  colours differ (S10 passed: each track stayed with its person after the swap).
* **Same person, several seats.** WeSpeaker cannot separate one person from themselves: the clean
  takes of the controlled composite score 0.93–0.94 cosine against each other. Identity then rests on the
  face track alone; the voice check only flags segments UNCERTAIN ([EXPERIMENTS.md](EXPERIMENTS.md)).
* **Controlled composites are not real rooms.** Layered takes with summed audio have no shared
  acoustics, crosstalk or natural turn-taking; the composite is trimmed to the shortest take, and a front
  layer may be moved sideways to keep faces clear.

## Languages and transcription

* **Hindi / Hinglish / multilingual speech (T04–T06) was not tested** — no consented recordings were
  available. Falcon is language-agnostic in principle (lip–audio correspondence); Whisper small
  handles Hindi with lower accuracy than English.
* Transcription confidence is Whisper's word probability, uncalibrated. GRID's artificial grammar
  ("bin blue at f two now") is transcribed poorly; that is not representative of conversation.

## Platform

* Built and tested on macOS (Apple Silicon, MPS). Windows and Linux use the same Python scripts, but have
  only been checked by CI unit tests on hosted runners, not with real inference on real hardware. See
  [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md).
* On the CPU Falcon takes ≈0.5 s per 2 s window on an Apple M4: offline processing is about real time for
  3 speakers, and live mode manages one face at most. Slower CPUs will be slower.
* CUDA code paths exist (device selection, warm-up, CPU fallback) but have **never been run on an NVIDIA GPU**.
* The DeepFilterNet3 binary that setup downloads is macOS arm64 only, so noise suppression is unavailable
  elsewhere for now.
* Intel Macs are not supported (no PyTorch 2.14 / ONNX Runtime / MediaPipe wheels).
* TIGER cannot run on MPS (upstream `adaptive_avg_pool1d` is not supported for its shapes) and runs at
  ≈2× real time on CPU; it is only used by the benchmark.

## Not done / deferred

* PHANTOM LOCK (voice-only extraction): not implemented; the candidate model's licence is unclear.
* Voice commands are only a text parser (`backend/commands.py`, `POST /api/command`, unit-tested: "mute
  speaker two", "solo 1", "volume 3 to 50 percent"…). No microphone listener or UI uses it yet, so you
  cannot control PHANTOM by voice today.
* Virtual-microphone output (BlackHole) is documented only. PHANTOM does not install drivers or change
  audio routing.
* Physical tests not done yet: T04–T06 (languages), T12 (real head turn), T16/T18/T26/T27 (live hardware,
  real webcam, Bluetooth/USB devices, long real session).
