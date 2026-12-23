# Architecture

PHANTOM is a single local process: a FastAPI server bound to `127.0.0.1`, which serves a static
TypeScript dashboard and runs every model in-process. Nothing listens on other interfaces and no
request leaves the machine.

```
 browser (Vite build, vanilla TS)                         backend (Python 3.11, FastAPI, one process)
 ┌───────────────────────────────┐   HTTP (same-origin)   ┌─────────────────────────────────────────────┐
 │ Video Lab · Signal Lab · ...  │ ─────────────────────▶ │ api/app.py   REST + /ws/live                │
 │ RealityMixer (Web Audio)      │ ◀── wav / mp4 / json ─ │ jobs.py      1 worker thread, bounded queue │
 │ Live Studio (AudioWorklet,    │ ══ WebSocket binary ══ │ streaming/live.py  vision · infer · identity│
 │   camera JPEG @25 fps)        │                        │ pipeline.py  offline processing             │
 └───────────────────────────────┘                        └─────────────────────────────────────────────┘
```

## Offline pipeline (`backend/pipeline.py`)

| Stage | Module | What it does |
|---|---|---|
| probe | `media/io.py` | `ffprobe` JSON → duration, streams, rotation, VFR, **audio start − video start** offset. Corrupt, empty and audio-less files fail here with a clear message. |
| decode | `media/io.py` | `ffmpeg` → 16 kHz mono float32 (channel mix or a chosen channel). |
| preview | `pipeline.aligned_preview` | Video-only H.264 whose t = 0 is the first audio sample (pads or trims by the measured offset), so the browser can follow the audio clock. |
| tracking | `vision/analyze.py`, `vision/landmarks.py`, `tracking/tracker.py` | Slot grid on the **audio** timeline (slot *k* = samples 640k…640k+640). Each slot takes the decoded frame nearest in real timestamp. Faces: YuNet detection → MediaPipe 478-point landmarks per face crop → Studio mouth-crop geometry (EMA smoothing) → 96×96 grayscale crop. Tracker: Hungarian assignment on distance + appearance (HSV histogram), size gating, grace → OCCLUDED → LOST, re-acquisition; offline merge of non-overlapping look-alike tracklets. Speakers numbered left-to-right. |
| extract | `separation/falcon.py` | One Falcon pass per speaker with shared weights: 8 s kept + 4 s causal left context, 40 ms crossfade. |
| derive | `pipeline.py`, `identity/embedder.py` | Residual (mixture − Σ speakers), waveform peaks, activity, cross-track similarity, WeSpeaker voiceprints and per-3 s identity verification. Optional DeepFilterNet3. |

Outputs land in `data/sessions/<id>/` (`audio/`, `analysis/`, `embeddings/`, `transcripts/`, `session.json`).
A cache key (input SHA-256 + every processing setting + model revisions + pipeline version) makes a
re-upload of the same file with the same settings instant.

## Reality Mixer

* **Browser** (`frontend/src/audio/mixer.ts`): one `AudioBufferSourceNode` per track started on the same
  `AudioContext` time, per-channel `GainNode` (`setTargetAtTime`, ≈36 ms to 95 %), equal-power crossfade
  between the processed bus and the original mixture, `DynamicsCompressor` limiter at −1 dBFS. The audio
  clock is master; the `<video>` is nudged when drift exceeds 80 ms. Gain changes never re-run a model.
* **Export** (`backend/mixing/mixer.py`): the same rules (mute wins; any solo isolates) rendered in numpy
  with 30 ms ramps and a look-ahead limiter, optionally muxed back onto the original video.

## Live engine (`backend/streaming/live.py`)

```
AudioWorklet 16 kHz ──20 ms PCM──┐                       ┌─ vision thread: JPEG → faces → tracker → crops per slot
camera frame (rVFC captureTime ──┤  WebSocket  ──▶ ring ─┤
  mapped onto the audio clock)  ─┘                       ├─ infer thread: every 0.5 s, 2 s window per selected face,
                                                         │   Studio OutputSlicer joins windows, stale windows skipped
browser jitter buffer ◀── int16 chunks + JSON header ────┴─ identity thread: WeSpeaker check every ~1.5 s → state machine
```

Message format: client → server `[u8 kind][7 pad][f64 value][payload]` (kind 1 = audio, value = first
sample index; kind 2 = JPEG, value = ms on the audio clock). Server → client `[u32 len][JSON header][int16 streams]`.
Modes run 1/2/3 targets per hop; four overloaded hops (> 90 % of 500 ms) drop the lowest-priority target
and a warning says so. The page labels the result **BUFFERED**: output trails input by the 80 ms guard,
up to one 500 ms hop, compute, and the jitter buffer (≈1.0–1.3 s end to end measured in Chrome).

## Identity and continuity

`identity/state_machine.py` combines tracker status, audio activity and voice verification into
DETECTED / TRACKING / ACTIVE / SILENT / OCCLUDED / VOICE_LOCKED / UNCERTAIN / LOST. A voice that matches
another speaker twice in a row forces UNCERTAIN; channels are never silently relabelled.

## Model loading and safety

* Falcon: vendored, import-audited runtime from the pinned Studio code; `torch.load(weights_only=True)`, strict state-dict load.
* TIGER: vendored subset (no hub mixin), weights from `safetensors`.
* WeSpeaker, YuNet: ONNX; MediaPipe: `.task` bundle; DeepFilterNet3: inspected official release binary run as a subprocess (stdin/stdout files only).
* `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `OTEL_SDK_DISABLED=true`; FastAPI's OpenTelemetry hooks are disabled explicitly.

## Frontend

Vanilla TypeScript + Vite, no framework, fonts bundled with `@fontsource` (no CDN). Pages: Video Lab,
Live Studio, Signal Lab, Model Stack, Benchmark Arena, Transcripts, Settings, and Production mode
(chrome-free 16:9 / 9:16 layouts for screen capture).
