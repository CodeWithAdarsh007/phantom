# Technical notes

Decisions that are not obvious from the code, with the measurement behind each one.

## Audio/video synchronisation

* **The audio sample clock is the master timeline.** Falcon needs exactly 640 samples (40 ms) of audio
  per lip frame. Slot *k* covers samples `640k … 640k+640`; its video time is
  `k/25 + (audio_start − video_start) + user_offset`.
* Each slot takes the decoded frame nearest in **real timestamp** (`CAP_PROP_POS_MSEC`, relative to
  the video stream's own start), never the frame index. This keeps variable-frame-rate phone video and
  30/60 fps sources aligned. Slots inside long dropped-frame gaps stay unmapped and hold the last crop.
* The container offset comes from `ffprobe` stream `start_time`s. AAC encoder priming (≈64 ms at
  16 kHz with 1024-sample priming) is part of that value when the file's edit list is intact.
* `sync.json` reports dropped gaps, duplicated slots, per-slot error and VFR detection for every session.
* Tolerance, measured by shifting the crop sequence: see `docs/BENCHMARKS.md` (sync section).

## Mouth crops

The crop follows Falcon Studio's geometry so the model sees what it saw in the authors' demo:
centre between landmarks 61/291, side = face width (landmarks 234–454) × ratio, ratio =
clamp(2.13 · mouth width / face width, 0.45, 1.1), EMA smoothing 65 ms (position) / 220 ms (size),
`getRectSubPix` + `INTER_AREA` resize to 96×96, BT.601 grayscale. Falcon then centre-crops 88×88 and
normalises (mean 0.421, std 0.165).

**Why two-stage face detection:** MediaPipe's built-in short-range detector found all three faces in
0 of 400 frames of a 1280×720 three-person shot (faces ≈ 100 px). YuNet on the full frame, then
MediaPipe on each face crop, found all three in 388 of 400 frames.

## Offline chunking

Falcon is not a streaming model. Upstream offline inference runs the whole clip in one pass, which
does not scale to long videos. PHANTOM runs 8 s kept + 4 s causal left context per pass with a 40 ms
crossfade. Against a single full-clip pass on the 40 s demo every configuration from 8+1 to 16+4 s
scored 16.57–16.98 dB SI-SDR against the authors' output, so the cheaper 8+4 setting is used.
On MPS that is ≈4 s of compute per 40 s per speaker (RTF ≈ 0.10).

Batching several speakers' windows into one forward pass saves little on MPS (3 windows: 429 ms batched
vs 456 ms sequential, ≈6 %), so speakers run sequentially with shared weights; batching is a possible
small optimisation for MAX mode.

Long chunks make the MPS allocator reserve ≈6 GB although Falcon's own tensors are 47 MB; PHANTOM calls
`torch.mps.empty_cache()` after every offline extraction (6.3 GB → 0.36 GB, no speed cost).

## Live mode latency budget

| Part | Value | Why |
|---|---|---|
| Window | 2 s | Falcon's training context; shorter windows lose quality |
| Hop | 0.5 s | one inference round per hop per target |
| Guard | 80 ms | output is taken 80 ms before the window end (right edge is unreliable) |
| Falcon window | ≈157 ms on MPS (p95 ≈160 ms) | measured in Live Studio |
| End to end | ≈1.0–1.3 s | measured in Chrome from capture clock to the scheduled play time incl. jitter buffer; excludes microphone input latency |

That is why the page says **BUFFERED** and "near-real-time". MAX mode (3 targets) uses ≈95 % of the
hop budget on an M-series Air; the engine drops the lowest-priority target after four overloaded hops
and says so. Stale windows are skipped rather than queued, so latency never grows over time.

Camera frames are timestamped with `requestVideoFrameCallback` `captureTime`, mapped onto the
`AudioContext` clock through `getOutputTimestamp()`. JPEG frames are dropped (not queued) when the
socket backs up.

## DeepFilterNet3

The PyPI `deepfilternet` package pins `numpy<2` and an old `torchaudio`, which would have downgraded the
environment. PHANTOM uses the official `deep-filter` 0.5.6 aarch64 release binary instead (hash
pinned, linked only against libSystem and libiconv, no URLs inside). Audio is resampled 16 k → 48 k,
processed with `-D` (delay compensation) and resampled back, so the enhanced track stays sample-aligned.
Measured effect on SI-SDR: −0.9 to +0.2 dB across all 15 synthetic scenarios, i.e. no objective gain
(see BENCHMARKS). It is therefore an A/B option, off by default; perceived benefit was not measured.

## Identity verification

WeSpeaker features use a numpy port of Kaldi fbank (25/10 ms, Povey window, pre-emphasis 0.97, int16
scaling, 80 bins, CMN), verified to produce embeddings with the expected same/different-speaker
separation on GRID. Each 3 s segment of an extracted track is compared with all session voiceprints:
VERIFIED (own voiceprint best, margin ≥ 0.08), UNCERTAIN, MISMATCH or SILENT. Scores are cosine
similarities, **not calibrated probabilities**, and are shown as such.

## Transcription confidence

faster-whisper's `avg_logprob` and `no_speech_prob` are computed once per 30 s decoding window and are
identical for every segment in it. PHANTOM therefore flags a segment as low-confidence from its own mean
word probability (< 0.6) and lists words below 0.4; window-level values are kept only as context.

## Capturing other apps' audio (optional, manual)

PHANTOM never installs drivers or changes routing. If you want to process a video call or another app:
install a virtual loopback device yourself (for example BlackHole 2ch), create a Multi-Output Device in
Audio MIDI Setup that includes your headphones and BlackHole, set it as the system output, and pick
BlackHole as the microphone in Live Studio. Undo it by switching the system output back. Settings →
Devices shows whether such a device is present (`/api/devices`).

## Port

8790 by default (`PHANTOM_PORT` to change). The server picks the next free port if 8790 is busy and
writes it to `runtime/phantom.port`; the scripts read that file.
