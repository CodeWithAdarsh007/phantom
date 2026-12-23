# Test report

Status of the mandatory tests T01–T28, the automated suite and browser QA, as of 2026-12-23.

**Read this first.** Every audio-quality number below comes from **synthetic mixtures**: real GRID
audio-visual recordings of single speakers, tiled side by side and mixed by PHANTOM's benchmark builder
(see [BENCHMARKS.md](BENCHMARKS.md)). They have exact references, which is why they can be scored, but
they are not real conversations. Nothing here was measured on real people talking over each other,
on Hindi or Hinglish, or with a real webcam. Those tests are marked **PENDING** with instructions, and are good first contributions.
No result in this file was estimated or filled in by hand. Each one comes from a test, a benchmark
artifact in `artifacts/benchmarks/`, or a browser run.

Machine: Apple M4, 16 GB unified memory (reported as 17.2 GB), Falcon on MPS unless stated otherwise.

## Status legend

| Status | Meaning |
|---|---|
| **PASS** | Automated check or benchmark passed on this machine |
| **PASS (synthetic)** | Passed on synthetic GRID mixtures; real-recording behaviour unknown |
| **PARTIAL** | Mechanism verified, but not under the conditions the test names |
| **WEAK** | Runs correctly, but the quality is poor enough that you should know before relying on it |
| **PENDING** | Needs real recordings, a real webcam or physical interaction; instructions below |

## Summary

| Test | What | Status | Evidence |
|---|---|---|---|
| T01 | One speaker | PASS (synthetic) | S01: speaker found, SI-SDR +10.0 → +14.6 dB (fan noise) |
| T02 | Two English speakers | PASS (synthetic) | S02: +11.8 / +11.8 dB SI-SDRi; integration test |
| T03 | Three English speakers | PASS (synthetic), WEAK for 2 of 3 | S03: +11.3 / +4.8 / +3.8 dB |
| T04 | Two Hinglish speakers | **PENDING** | needs a consented real recording |
| T05 | Three Hinglish speakers | **PENDING** | needs a consented real recording |
| T06 | English + Hindi + Hinglish | **PENDING** | needs a consented real recording |
| T07 | Large volume differences | PASS (synthetic), WEAK for the quiet speaker | S04: quiet speaker −14.8 → −12.3 dB |
| T08 | Similar voices | **WEAK** (synthetic) | S05: +1.6 / +2.5 dB; S06: +3.6 / +3.3 / +6.6 dB |
| T09 | Background music | PASS (synthetic) | S07: +2.9 / +6.0 / +5.4 dB |
| T10 | Fan, keyboard, café noise | PASS (synthetic) | S08: +11.2 / +6.2 / +5.2; S09: +11.0 / +5.5 / +4.7 dB |
| T11 | Speakers change position | PASS (synthetic) | S10 seat swap: tracks follow their person |
| T12 | Speaker turns away | **PARTIAL → PENDING** | GRID faces are frontal; only the occlusion proxy (S11) was run |
| T13 | Occlusion | PASS (synthetic), extraction degrades as expected | S11 + tracker and state-machine unit tests |
| T14 | Speaker leaves frame | PASS (behaviour as designed), no extraction while absent | S12: −14.3 dB inside the absence window |
| T15 | Speaker returns | PASS (synthetic) | S12: same channel resumes, no duplicate speaker |
| T16 | Live webcam + mic | PARTIAL; real webcam **PENDING** | full live path in Chrome with file-backed fake devices |
| T17 | Rapid target switching | PASS | engine test with a new face every 0.5 s |
| T18 | Sustained streaming | PASS (engine, 10 min); real long session **PENDING** | 0 skipped windows; window time 166 → 236 ms |
| T19 | Offline after setup | PASS | all models + tests run with network blocked |
| T20 | Exported A/V sync | PASS | flash/click test: 0.0 ms error (200 ms without the fix) |
| T21 | Cancel during inference | PASS | job cancel + pipeline cleanup tests |
| T22 | Cached replay | PASS | cache-hit integration test |
| T23 | Consecutive uploads | PASS | two queued uploads both finish |
| T24 | Invalid / corrupted files | PASS | media IO and API tests |
| T25 | Clipping protection | PASS | limiter tests; export reports 0 clipped samples |
| T26 | Device changes | PARTIAL; real devices **PENDING** | `devicechange` handling written, cannot be exercised headless |
| T27 | Reconnect after interruption | PARTIAL; real unplug **PENDING** | engine restarts cleanly after stop |
| T28 | Memory pressure / overload | PASS | queue refuses past 8 jobs; live engine degrades rather than lags |

Totals: 20 PASS (10 of them on synthetic data only; T18 on the engine only), 4 PARTIAL, 1 WEAK,
3 PENDING. T03 and T07 count as PASS but carry a WEAK note. Real-hardware follow-ups are still pending
for T12, T16, T18, T26 and T27.

## Automated suite

```
.venv/bin/python -m pytest -q          # 85 passed (2026-12-23)
```

| Group | Files | Tests | Needs models |
|---|---|---|---|
| Unit | `tests/unit/` (mixer, state machine, tracker, commands, sessions, jobs, metrics, media IO, API, export A/V sync, experiment isolation) | 74 | no |
| Model | `tests/model/test_models_real.py`, `test_live_engine.py` | 6 | yes, skipped if absent |
| Integration | `tests/integration/test_pipeline.py` | 5 | yes, plus the S02/S03 benchmark data |

Tests never write to `data/`. `PHANTOM_DATA_DIR` points at a temp directory.

One fix was found while writing this report: `tests/conftest.py` could be imported twice (once by pytest,
once as `tests.conftest`). That created a second temp data directory and made one sessions test fail when
run in the full suite. Both directories were temporary and no real data was touched. The temp dir is now
created once.

## Details

### Separation: T01–T03, T07–T10

Synthetic GRID mixtures, 16 s, scored against the exact clean sources. "a → b" is SI-SDR of the raw
mixture → SI-SDR of PHANTOM's track, against that speaker's reference. Speaker count and the
face-to-source association were correct and unique in all 15 scenarios.

| Scenario | Test | Speaker 1 | Speaker 2 | Speaker 3 |
|---|---|---|---|---|
| S01 one speaker + fan | T01 | +10.0 → +14.6 | | |
| S02 two speakers | T02 | +0.0 → +11.8 | +0.0 → +11.9 | |
| S03 three speakers | T03 | −3.1 → +8.2 | −2.8 → +2.0 | −3.0 → +0.8 |
| S04 14 dB level spread | T07 | −4.3 → +4.4 | **−14.8 → −12.3** | +3.5 → +7.1 |
| S05 two similar male voices | T08 | −0.1 → +1.5 | −0.1 → +2.4 | |
| S06 three, incl. two similar | T08 | −3.3 → +0.3 | −3.0 → +0.3 | −2.9 → +3.7 |
| S07 music bed at 5 dB | T09 | −4.8 → −2.0 | −4.5 → +1.5 | −4.7 → +0.8 |
| S08 fan + keyboard at 5 dB | T10 | −4.8 → +6.4 | −4.6 → +1.7 | −4.7 → +0.6 |
| S09 café babble at 5 dB | T10 | −4.9 → +6.2 | −4.6 → +0.9 | −4.6 → +0.0 |

What this means in practice:

* **Two speakers work well** (about +12 dB).
* **With three speakers, one track is clean and the other two still contain a lot of the others.**
  Absolute SI-SDR is around 0 to +2 dB on those two. You hear the right person louder, not alone.
* **A much quieter speaker stays buried** (S04 speaker 2 ends at −12.3 dB).
* **Similar voices are the weakest case.** The TIGER audio-only baseline, given oracle output matching,
  does better on S05 (+5.8 vs +2.1 dB mean).
* DeepFilterNet3 did not improve SI-SDR anywhere (−0.9 to +0.2 dB). It stays an optional A/B toggle.

### Identity and tracking: T11–T15

| Scenario | Event | Result |
|---|---|---|
| S10 (T11) | speakers 1 and 3 swap seats at 7–9 s | After the swap, speaker 1's track scores +7.5 dB against speaker 1 and −24.2 / −18.8 dB against the other two: the channel followed the person. WeSpeaker: 15 of 15 segments VERIFIED. |
| S11 (T13) | speaker 2's mouth covered 5–9 s | Speaker 2 at +0.2 dB inside the window vs +1.1 dB outside, and +0.5 dB overall vs +2.0 dB in uncovered S03. The state machine marked one segment UNCERTAIN instead of relabelling. |
| S12 (T14) | speaker 3 off screen 6–11 s, still talking | −14.3 dB inside the window: no face, no extraction. This is the documented limitation PHANTOM LOCK would address (deferred). |
| S12 (T15) | speaker 3 returns at 11 s | Same channel resumes, no duplicate speaker, association still unique. Two segments marked SILENT (absence), none relabelled. |

Unit tests cover the same logic without models: occlusion → VOICE_LOCKED → LOST, a voiceprint mismatch
forces UNCERTAIN instead of relabelling, the tracker keeps IDs while faces move, re-acquires the same
identity after occlusion and merges fragmented tracklets.

**T12 (turns away) is not covered.** GRID speakers face the camera. S11 covers the mouth but does not turn
the head, so the profile-face path (YuNet losing the face, MediaPipe failing at yaw) is untested.

### Live: T16–T18, T27

**Browser run.** Real Chrome, Chrome's file-backed fake camera and microphone playing the synthetic S03
clip, BALANCED mode, 2 s context, two faces selected, 40 s. Two runs today, both passed.

| Metric | Value |
|---|---|
| Status label | LIVE · BUFFERED |
| Falcon window | 153 ms (p95 156 ms) |
| Compute per hop | 306 ms of the 500 ms budget (61 %) |
| End-to-end latency | 1112–1180 ms, capture clock → output, excluding microphone input latency |
| Vision | 18–19 ms per frame, camera 22.4–22.7 fps |
| Windows | 71–92 run, 0 skipped, 0 audio gaps, 0–2 underruns |
| Dropped frames | 0 in one run, 23 in the other (cause not investigated; no audio gaps in either) |
| Console errors | none |

**Engine harness.** The same engine fed the S03 clip in real time, scored against the references
(`live.json`):

| Mode @ context | Faces served | SI-SDRi per face | Compute per window |
|---|---|---|---|
| ECO @ 2 s | 1 | +4.8 dB | 170 ms |
| BALANCED @ 2 s | 2 | +4.8 / +4.6 dB | 339 ms per hop |
| MAX @ 2 s | degraded 3 → 2 | — | over budget, as designed |
| ECO @ 4 s | 1 | +9.3 dB | 309 ms |
| BALANCED @ 3 s | 2 | +6.1 / +4.5 dB | 460 ms per hop |

Live quality is well below offline: +4.8 vs +11.3 dB for the strongest S03 speaker. The cause is the
short window, not camera resolution. Offline with identical crops, speaker 1 gets +10.7 dB with 8 s
chunks, +4.9 dB with 2 s windows, and +4.5 dB with 640 px frames. The S03 mean is +4.2 dB at 2 s, +6.2 dB
at 3 s and +6.9 dB at 4 s. The CONTEXT
control in Live Studio exposes this trade.

* **T17 (rapid switching):** `test_live_engine.py` changes the selected face every 0.5 s for 8 s. At
  least 6 switches happened, at least 2 different faces were served, at least 10 windows ran and there
  were 0 audio gaps.
* **T18 (sustained):** 10-minute BALANCED run on the engine (`hardware.json`). 0 skipped windows. The
  engine dropped to one face at least once and recovered: every per-minute snapshot shows
  degraded=false. Falcon window time drifted from 166 ms (minute 2) to 236 ms (minute 9), still inside
  the hop budget. `pmset` reported no thermal warning, so throttling is suspected but not confirmed.
  The longest browser run was 40 s.
* **T27 (engine side):** the same engine object starts again cleanly after a stop and runs at least 10
  windows.

**Found during QA.** On one run a bare Web Audio context in headless Chrome froze (its clock advanced
0.005 s in 1.5 s) while the Mac was idle. That starves the capture worklet, so no audio reached the
engine. It is not a PHANTOM bug, and system audio was not touched. The browser QA now runs Chrome with
`--disable-audio-output`. The app shows an error notice if its audio clock stops advancing. It also no
longer calls `setSinkId('default')`.

### Offline: T19

On 2026-12-23 HTTP(S) was routed to a dead proxy (`127.0.0.1:9`) and these ran:

* the model and integration tests (Falcon, WeSpeaker, DeepFilterNet3, TIGER, full pipeline): 11 passed;
* `python -m backend.selftest`: checksums OK, Falcon window 151 ms;
* Whisper-small transcription of a GRID clip (correct text).

`HF_HUB_OFFLINE=1` is the default in `backend/config.py`. Models load from `models/` by path. Disconnecting
Wi-Fi entirely was not tested.

### Exports, jobs and robustness: T20–T25, T28

* **T20 A/V sync:** `test_av_export_sync.py` puts a white flash and an audio click at the same moment, in
  a source whose audio stream starts 200 ms after its video. It runs the audio through PHANTOM's
  decode → mix → mux path and finds both again in the exported MP4. Measured error: **0.0 ms**. With
  PHANTOM's offset correction disabled the same test measures −200 ms and fails. A second unit test checks
  that a known 300 ms container offset is measured to within 10 ms.
* **T21:** cancelling a running job marks it cancelled, and a cancelled pipeline leaves no `audio/` or
  `analysis/` folder behind.
* **T22:** reprocessing the same input with the same settings is a cache hit.
* **T23:** two uploads queued back to back both reach ready.
* **T24:** missing, empty, corrupted and video-without-audio inputs raise clear errors. The API returns
  400/415 for a bad type or corrupted upload. Path traversal and cross-origin requests are refused.
* **T25:** the limiter never exceeds −1 dBFS. A hot sum is limited, gain ramps have no steps, and the mix
  export reports 0 clipped samples.
* **T28:** the job queue refuses a ninth job instead of piling it up. The live engine degrades (drops the
  lowest-priority face, with a warning) instead of letting latency grow. After every extraction the MPS
  cache is released: driver reserve 6323 → 360 MB, identical output.

### Browser visual QA

`tests/browser/qa_screenshots.py` opened every page at 1366×768 and 1440×900 in real Chrome, plus all
six Production layouts. There were **no console errors or warnings**. I looked at the screenshots
myself (they are in `artifacts/qa/`, gitignored). Fixed along the way:

* a CSS class collision that put a violet overlay on every page;
* low-contrast controls in Live Studio;
* the portrait crop hiding faces (added contain/cover);
* a wrongly sized lip strip at clip start;
* a 404 in Benchmark Arena's audio player.

Safari and Firefox were not tested.

### Controlled composite (same person ×3)

The composite was processed through the ordinary upload path, and `tests/browser/qa_composite.py` then
drove the Video Lab while the video played:

* clicking each face soloed exactly that channel;
* setting one fader to 40 % and muting another worked;
* there were no console errors.

I looked at the screenshots myself. They showed one defect: with faces this close together, one speaker's
label covered another's. Labels are now placed after all boxes are drawn and move below the box when they
would collide. Results and failures are in [EXPERIMENTS.md](EXPERIMENTS.md).

`tests/unit/test_experiment_isolation.py` covers the experiment code:

* no inference module imports `backend.experiments`;
* mixture = sum of stems with one common gain;
* SNR of the optional noise;
* guided filter, layout solver, lag and preservation helpers;
* the session classification allowlist and path confinement.

## PENDING: what to record and how to run it

Wear headphones for everything live. Only record people who agreed to it, and keep the recordings out of
the repo: `data/` is gitignored and nothing leaves your machine.

**T04 / T05 / T06: Hinglish and mixed languages.** Record 30–60 s on a phone or the Mac camera, with
everyone's face visible and lit from the front:

* T04: two people, overlapping in Hinglish.
* T05: three people.
* T06: one English, one Hindi, one Hinglish.

Then:

1. Open http://127.0.0.1:8790 → Video Lab → upload → PROCESS.
2. Solo each channel (S) and note whether you hear only that person, them louder with others behind, or
   the wrong person.
3. Optionally open Transcripts → TRANSCRIBE ALL with language auto-detect. Expect Whisper-small to be
   unreliable on Hinglish.
4. Note the speaker count shown and any UNCERTAIN or MISMATCH badges.

There is no ground truth, so this is a listening test. Falcon has never been evaluated on Hindi here.

**T12: turning away.** Record two people talking. Halfway through, one turns to full profile for about
3 s, then back. Check:

* does the channel badge change to OCCLUDED/UNCERTAIN, and not to a new speaker?
* does the channel resume as the same speaker afterwards?

**T16 / T18: real webcam.** Live Studio → choose the camera and microphone → START. Click a face, talk,
then click a second face. Check the metrics panel, then let it run for 10+ minutes (T18). Write down:

* end-to-end latency;
* compute load %;
* skipped windows and audio gaps;
* whether the DEGRADED warning appeared;
* whether the extracted voice sounds like the person you clicked.

Try CONTEXT 2 s vs 4 s.

**T26: device changes.** While live:

* plug in or unplug a USB camera, or switch the camera in the selector;
* switch the output to AirPods and back.

The device lists should refresh and the session should keep running or stop with a clear notice. It
should not hang.

**T27: interruption.** While live, unplug the camera or revoke camera permission. PHANTOM should show
that capture ended. Pressing START again should resume without reloading the page.

## How to rerun everything

```bash
python scripts/doctor.py --deep            # environment + Falcon smoke test
.venv/bin/python -m pytest -q              # full suite (model/integration tests skip without weights/data)
python scripts/benchmark.py quick          # scenarios + baselines (full: python scripts/benchmark.py)
# browser QA needs a separate venv with playwright==1.49.1 and Google Chrome:
python tests/browser/qa_screenshots.py     # screenshots → artifacts/qa/screenshots
python tests/browser/qa_live.py            # live studio with fake devices
```
