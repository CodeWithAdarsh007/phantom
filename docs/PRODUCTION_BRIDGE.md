# Production bridge

How to get footage and data out of PHANTOM for an edit (screen recording or Blender).

## 1. Production mode (screen capture)

Open **Production ▶** in the nav (or `/#/production?session=<id>&layout=mixer&aspect=9x16`). The app chrome
disappears; one frame in 9:16 (default) or 16:9 is drawn for a screen recorder.

| Key | Action |
|---|---|
| Space | play / pause |
| ← / → | seek 5 s |
| 1–6 | solo that speaker (press again for everyone) |
| 0 | restore all, back to processed audio |
| O | original audio A/B (the frame shows ORIGINAL AUDIO in red) |
| L / Shift+L | next / previous layout |
| P | 9:16 ↔ 16:9 |
| C | fit (all faces visible) ↔ crop (fill frame) |
| G | Instagram Reels safe zones (top 14 %, bottom 20 %, right 14 %) |
| H | hide the control bar |
| F | fullscreen |

Layouts: clean video · tracking overlay · lip crops (the real 96×96 Falcon input, refreshed from the
session) · reality mixer (live gain bars driven by the mixer and meters) · waveform original vs separated ·
model sizes (from the registry) · scorecard (session metrics; SI-SDRi only for synthetic benchmark clips).
Every layout shows whether the clip is SYNTHETIC or real and whether you hear processed or original audio.

Audio for the edit: record the system output, or better, export the exact mix (**EXPORT MIX MP4** renders
the current mixer state server-side, sample-accurate) and lay it under the screen capture.

## 2. Asset export (Blender / motion graphics)

**EXPORT ASSETS** (or `POST /api/sessions/<id>/production`) writes `production_assets/<id>/`:

| Folder | Contents | Authenticity class |
|---|---|---|
| `audio/` | original mix, each speaker, residual, enhanced variants (float32 WAV, 16 kHz) | SOURCE_MEDIA / AUTHENTIC_MODEL_OUTPUT / AUTHENTIC_MEASUREMENT |
| `clean_video/` | source video aligned so t = 0 is the first audio sample | SOURCE_MEDIA |
| `source/frames/` | JPEG frames at 25 fps + index (optional) | SOURCE_MEDIA |
| `tracking/` | `tracks.json` (boxes, mouth crops, lips per slot), events, speaker thumbnails | AUTHENTIC_MEASUREMENT |
| `landmarks/` | per-speaker `npz`: lips (slots × points × 2 px), face box, mouth crop box, visibility | AUTHENTIC_MEASUREMENT |
| `mouth_crops/` | the exact crops fed to Falcon (`npz`) + contact sheets | AUTHENTIC_MEASUREMENT |
| `spectrograms/` | dB spectrograms per track (`npz`, float16) | AUTHENTIC_MEASUREMENT |
| `waveforms/` | min/max envelopes per track (`npy`) | AUTHENTIC_MEASUREMENT |
| `synchronization/` | slot→frame mapping, model input/kept windows | AUTHENTIC_MEASUREMENT |
| `benchmarks/`, `comparisons/` | benchmark results and session metrics | AUTHENTIC_MEASUREMENT |
| `architecture/` | pipeline diagram description, model registry | EDUCATIONAL_DIAGRAM |
| `speaker_embeddings/` | voiceprints + identity timeline — **only if you tick "incl. voiceprints"** in the Production bar (biometric, off by default) | AUTHENTIC_MODEL_OUTPUT |

`manifest.json` lists every file with SHA-256, size, model revisions, processing settings, sample rate,
time span and intended use, plus the session's classification (SYNTHETIC or real) and a privacy note.
Use the authenticity class to keep illustrative graphics (EDUCATIONAL_DIAGRAM) visually distinct from
measured data in the edit.

Loading in Blender: `numpy.load()` works in Blender's bundled Python for `npy`/`npz`; WAVs import as
sound strips; `tracks.json` boxes are in pixels of `frame_size` at 25 fps.
