# Benchmarks

All numbers below were produced by the code in `backend/benchmarks/` and are stored in
`artifacts/benchmarks/*.json` (shown in the Benchmark Arena page). Regenerate with `python scripts/benchmark.py`.

**Data: SYNTHETIC.** Each scenario places 1–3 GRID corpus speakers (real faces, real clean speech,
CC BY 4.0) side by side in a 1280×720 canvas (faces ≈100 px), sums their audio at known gains, optionally
adds a noise bed, and keeps the clean sources as exact references. This makes SI-SDR measurable; it is
not a substitute for real conversations (see "Not measured").

**Metric.** SI-SDRi = SI-SDR(extracted, reference) − SI-SDR(mixture, reference), in dB, over the full
16 s clip. Each extracted speaker is associated with a reference **by face position at first sight**,
never by picking the best-scoring reference, so identity errors show up as bad scores.

**Hardware.** Apple M-series MacBook Air (fanless), PyTorch MPS; details in the hardware section.

## 1. Offline extraction, 15 scenarios

| Scenario | Spk | Detected | Per-speaker SI-SDRi (dB) | Mean | +DFN3 SI-SDR change | TIGER oracle mean | Identity checks |
|---|---|---|---|---|---|---|---|
| S01 one_speaker — One speaker + fan noise | 1 | 1 | +4.6 | **+4.6** | -0.7 | +5.0 | VERIFIED 5 |
| S02 two_speakers — Two speakers overlapping (M+F) | 2 | 2 | +11.8 / +11.8 | **+11.8** | -0.2 / -0.6 | +12.4 | VERIFIED 10 |
| S03 three_speakers — Three speakers overlapping (M+F+F) | 3 | 3 | +11.3 / +4.8 / +3.8 | **+6.6** | -0.2 / -0.1 / -0.2 | +3.9 | VERIFIED 14, UNCERTAIN 1 |
| S04 volume_gap — Three speakers, 14 dB level spread | 3 | 3 | +8.7 / +2.5 / +3.5 | **+4.9** | -0.1 / -0.9 / -0.1 | +3.8 | VERIFIED 14, UNCERTAIN 1 |
| S05 similar_voices — Two male voices | 2 | 2 | +1.6 / +2.5 | **+2.1** | -0.4 / -0.2 | +5.8 | VERIFIED 9, UNCERTAIN 1 |
| S06 three_similar — Three speakers incl. two males | 3 | 3 | +3.6 / +3.3 / +6.6 | **+4.5** | -0.4 / -0.2 / +0.0 | +2.5 | VERIFIED 13, SILENT 1, UNCERTAIN 1 |
| S07 music — Three speakers + music bed (synthetic) at 5 dB | 3 | 3 | +2.9 / +6.0 / +5.4 | **+4.8** | -0.1 / -0.1 / -0.1 | +1.5 | VERIFIED 14, MISMATCH 1 |
| S08 fan_keyboard — Three speakers + fan + keyboard at 5 dB | 3 | 3 | +11.2 / +6.2 / +5.2 | **+7.6** | +0.1 / -0.1 / -0.1 | +3.3 | VERIFIED 15 |
| S09 cafe — Three speakers + cafe babble at 5 dB | 3 | 3 | +11.0 / +5.5 / +4.7 | **+7.0** | +0.0 / -0.2 / -0.3 | +3.0 | VERIFIED 14, UNCERTAIN 1 |
| S10 swap — Speakers 1 and 3 swap seats at 7-9 s | 3 | 3 | +11.1 / +4.8 / +3.8 | **+6.6** | -0.1 / -0.1 / -0.2 | +3.9 | VERIFIED 15 |
| S11 occlusion — Speaker 2 mouth covered 5-9 s | 3 | 3 | +11.2 / +3.4 / +3.9 | **+6.2** | -0.2 / -0.1 / -0.2 | +3.9 | VERIFIED 14, UNCERTAIN 1 |
| S12 exit_return — Speaker 3 leaves 6-11 s, returns | 3 | 3 | +11.2 / +4.8 / +0.2 | **+5.4** | -0.2 / -0.1 / -0.2 | +3.9 | VERIFIED 13, SILENT 2 |
| S13 snr_0 — Three speakers + cafe babble at 0 dB | 3 | 3 | +10.8 / +5.8 / +4.8 | **+7.1** | +0.2 / +0.0 / -0.1 | +1.9 | VERIFIED 12, UNCERTAIN 2, MISMATCH 1 |
| S14 snr_10 — Three speakers + cafe babble at 10 dB | 3 | 3 | +11.1 / +5.0 / +4.5 | **+6.9** | -0.0 / -0.1 / -0.1 | +3.9 | VERIFIED 15 |
| S15 snr_20 — Three speakers + cafe babble at 20 dB | 3 | 3 | +11.2 / +4.7 / +4.2 | **+6.7** | -0.2 / -0.1 / -0.1 | +3.8 | VERIFIED 15 |

* All 15 scenarios: correct number of speakers detected, one face ↔ one source (association unique).
* "+DFN3": change in SI-SDR after DeepFilterNet3 on the extracted track. It never helped objectively.
* "TIGER oracle": the audio-only TIGER-speech tiny baseline (2 outputs) with each reference matched to
  its best output — the most favourable possible reading for it. It beats Falcon on 2 speakers
  (+12.4 vs +11.8) and clearly on similar voices (+5.8 vs +2.1); Falcon wins every 3-speaker scenario
  (TIGER can only return two voices) and every noisy one. TIGER runs on CPU at ≈2× real time
  (it fails on MPS); Falcon's offline RTF is ≈0.1 per speaker on MPS.
* Identity checks: WeSpeaker verification of each 3 s segment of each extracted track against the
  session voiceprints.

### Per-event windows

| Scenario | Event | Score inside the window | Same speaker outside |
|---|---|---|---|
| S10 swap (speakers 1↔3 at 7–9 s) | after swap, speaker 1's track vs each reference | +7.5 own / −24.2 / −18.8 dB | — |
| S11 occlusion (speaker 2's mouth covered 5–9 s) | SI-SDR in window | +0.2 dB | +1.1 dB |
| S12 exit (speaker 3 off screen 6–11 s, still talking) | SI-SDR in window | **−14.3 dB** | −0.7 dB |

Tracks stay with their person through a seat swap. A hidden or absent face cannot be extracted (Falcon
gets the held last crop): this is the motivation for PHANTOM LOCK (deferred, `lock.json`).

## 2. A/V sync tolerance

The mouth-crop sequence was shifted against the audio in whole frames (40 ms). Positive = video late.
Mean SI-SDRi (per speaker in brackets):

| Offset (video late +) | S02_two_speakers | S03_three_speakers |
|---|---|---|
| -400 ms | -12.4 (-24.8, +0.1) | -10.9 (-20.4, -1.6, -10.8) |
| -200 ms | -3.5 (-6.1, -0.8) | -8.0 (-12.8, -1.2, -10.1) |
| -120 ms | -13.7 (-7.3, -20.0) | -11.1 (-15.6, -11.0, -6.8) |
| -80 ms | +8.5 (+11.8, +5.2) | +2.5 (+9.8, -0.7, -1.6) |
| -40 ms | +12.0 (+12.3, +11.7) | +6.3 (+11.1, +4.6, +3.2) |
| +0 ms | +11.8 (+11.8, +11.8) | +6.7 (+11.3, +4.9, +3.8) |
| +40 ms | +1.8 (+0.4, +3.1) | +3.8 (+4.6, +4.1, +2.6) |
| +80 ms | -10.3 (-0.4, -20.2) | -5.5 (+1.4, -15.0, -2.9) |
| +120 ms | -16.0 (-4.2, -27.8) | -16.7 (-12.1, -26.4, -11.7) |
| +200 ms | +0.6 (-0.5, +1.7) | -4.5 (+1.4, -0.7, -14.3) |
| +400 ms | -14.8 (-19.3, -10.2) | -10.8 (-14.4, -4.8, -13.2) |

**Tolerance is narrow and asymmetric**: video up to 40 ms early is harmless, 80 ms early starts to fail,
and video only **40 ms late** loses most of the separation. PHANTOM corrects container start offsets
automatically (`sync.json` per session), maps slots by real frame timestamps, and offers a manual offset;
Live Studio warns when the browser cannot provide camera capture timestamps.

## 3. Ablation: is the face really steering the extraction?

Same audio, weights and chunking; only the visual input changes. Mean SI-SDRi:

| Visual input | S02_two_speakers | S03_three_speakers |
|---|---|---|
| correct | +11.8 | +6.7 |
| static | -29.4 | -28.0 |
| wrong_face | -27.6 | -17.9 |
| blank | -25.4 | -25.4 |

Without lip motion (static crop), with another person's lips, or with no picture, the output
collapses to around −25 dB: Falcon extracts nothing useful, or extracts the *other* speaker
(wrong_face). The visual cue is what selects the voice.

Contribution of the other models, from the measurements above: YuNet is required for multi-face shots
(MediaPipe alone found all three faces in 0 of 400 frames, YuNet + MediaPipe in 388); WeSpeaker adds
identity verification but no quality; DeepFilterNet3 adds no measured quality (kept as an optional A/B);
TIGER is a baseline only.

## 4. Live engine

Real-time harness (`backend/benchmarks/live_bench.py`): the S03 three-speaker clip is pushed in 20 ms
audio blocks and 25 fps JPEG frames on one clock, faces are selected from tracker output, streamed
chunks are reassembled and scored from 4–6 s onward. "Engine compute latency" = from the last sample of a
window being pushed to its output leaving the engine (excludes network, jitter buffer and audio device;
Chrome measured ≈1.0–1.3 s end to end at 2 s context).

| Config | Faces served | SI-SDRi per served face (dB) | Falcon ms / window | Engine compute latency (median) | Overload |
|---|---|---|---|---|---|
| ECO@2s | 1 of 3 | +4.8 | 170 | 190 ms | no |
| BALANCED@2s | 2 of 3 | +4.8 / +4.6 | 152 | 339 ms | no |
| MAX@2s | 2 of 3 | +4.8 / +4.6 | 151 | 340 ms | yes → dropped to 2 |
| ECO@4s | 1 of 3 | +9.3 | 309 | 319 ms | no |
| BALANCED@3s | 2 of 3 | +6.1 / +4.5 | 220 | 460 ms | no |


* MAX (3 faces at 2 s context) exceeds the hop budget on this machine; the engine dropped the
  lowest-priority face with a warning, as designed. No windows were skipped in any configuration.
* 2 s context (Falcon Studio's live setting) gives much less than offline (+4.8 vs +11.3 dB for the
  strongest S03 speaker). Offline attribution with identical crops: 2 s windows +4.9 dB, 4 s windows
  +10.1 dB, offline 8+4 s chunks +10.7 dB; using 640-px frames instead of 1280-px changed results by
  < 0.5 dB. Context length, not resolution, is the cause, hence the CONTEXT control (2/3/4 s).

## 5. Hardware

Machine: Apple M4 · 17.2 GB · macOS 27.2.1 · Python 3.11.13 · PyTorch 2.14.1.

| Measurement | Value | Notes |
|---|---|---|
| Falcon load (MPS) | 0.97 s | checkpoint read + strict load + to(device) |
| Falcon load (CPU) | 0.68 s | checkpoint read + strict load + to(device) |
| Face pipeline load (YuNet + MediaPipe) | 0.61 s | CPU |
| WeSpeaker load | 0.09 s | ONNX Runtime CPU, 2 threads |
| Falcon 2 s window (MPS) | 152 ms | median; p95 153 ms; live hop budget 500 ms |
| Falcon batch of 2 windows (MPS) | 302 ms | vs 2× single = 304 ms |
| Falcon batch of 3 windows (MPS) | 429 ms | vs 3× single = 456 ms |
| Falcon 2 s window (CPU) | 520 ms | median; p95 652 ms; live hop budget 500 ms |
| Face detection + landmarks, 3 faces, 1280×720 | 20 ms | per analysed frame, CPU |
| WeSpeaker embedding of 3 s | 41 ms | CPU |
| Offline extraction, 1 speaker (MPS) | 2.2 s | 16 s clip · RTF 0.137 total |
| Offline extraction, 2 speakers (MPS) | 2.9 s | 16 s clip · RTF 0.184 total |
| Offline extraction, 3 speakers (MPS) | 4.5 s | 16 s clip · RTF 0.278 total |
| Offline extraction, 1 speaker (CPU) | 6.6 s | 16 s clip · RTF 0.413 total |
| Offline extraction, 2 speakers (CPU) | 11.6 s | 16 s clip · RTF 0.726 total |
| Offline extraction, 3 speakers (CPU) | 17.5 s | 16 s clip · RTF 1.092 total |
| Process RSS after loading models | 2204 MB | 227 MB before Falcon, 950 MB after Falcon on mps+cpu |
| MPS driver memory | 8354 MB | torch.mps.driver_allocated_memory() |
| Sustained live BALANCED, 10 min | 213 → 236 ms | Falcon window median first vs last minute · skipped windows 0 · degraded True |
| MPS memory, Falcon only (separate process) | 47 MB allocated | after 3-speaker offline extraction; driver reserve 6331 MB; process RSS 450 MB. The 8.4 GB driver figure above was measured after the whole hardware suite (reserved cache, not live tensors). |
| Sustained run: degradation | transient | the engine dropped to 1 face at least once (flag degraded_ever) and recovered; all 10 per-minute snapshots show degraded=false, 0 skipped windows |
| Sustained run: Falcon window drift | 166 → 236 ms | minute 2 vs minute 9 (+42 %); pmset reported no thermal warning, so throttling is suspected but not confirmed |
| MPS reserve after one 16 s extraction → after empty_cache() | 6323 → 360 MB | PHANTOM now releases the MPS cache after every offline extraction (same speed: 1.64 vs 1.63 s, bit-identical output) |

Sustained live run: BALANCED, 2 faces, 2 s context, looping S03 fed in real time for 10 minutes.

| Minute | Falcon window median (ms) | p95 (ms) | Compute per hop (ms, budget 500) | Skipped windows | Process RSS (MB) |
|---|---|---|---|---|---|
| 1 | 213 | 270 | 398 | 0 | 746 |
| 2 | 166 | 189 | 333 | 0 | 468 |
| 3 | 170 | 197 | 334 | 0 | 487 |
| 4 | 180 | 199 | 360 | 0 | 425 |
| 5 | 219 | 309 | 345 | 0 | 384 |
| 6 | 252 | 310 | 369 | 0 | 302 |
| 7 | 215 | 286 | 330 | 0 | 385 |
| 8 | 236 | 289 | 335 | 0 | 413 |
| 9 | 236 | 281 | 347 | 0 | 422 |

pmset reported no thermal or performance warning before or after. Window time rose ≈40 % over the run
while compute per hop stayed under the 500 ms budget and no window was skipped.

## 6. Not measured yet (contributions welcome)

* Real conversations with real people, including **English/Hindi/Hinglish** (T04–T06).
* Real head turns (T12), real webcam capture and device changes (T16, T26, T27 with hardware).
* Perceptual quality (listening tests, MOS). SI-SDR is not perceived quality.
* Validation against the authors' own output was done once, on their demo clip: SI-SDR 16.82 dB vs the
  published Falcon output (MODEL_REGISTRY.md).
