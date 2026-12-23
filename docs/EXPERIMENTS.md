# Controlled experiments

> **CONTROLLED COMPOSITE: not a live multi-person recording.** Separately recorded takes are digitally
> layered into one picture and their audio is summed. That gives exact references for every voice,
> which a real room never does. The cost is realism: the mixture has no shared acoustics, no crosstalk
> into a common microphone and no conversational overlap timing.

## Why

PHANTOM's real recordings have no ground truth, and its synthetic scenes (Benchmark Arena) use
other people's faces. A controlled composite does three things:

- It uses the hardest identity case, the **same person three times**: same voice, same face and same room.
- It is still scored against exact clean references.
- It goes through the **unchanged upload pipeline**.

## Isolation (no leakage of the answers)

| Where | What it can see |
|---|---|
| `backend/experiments/composite.py` | the original takes; writes the composite **and** the references |
| `input/composite.mov` | the only file PHANTOM receives, via the ordinary `POST /api/sessions` upload, using the Video Lab form fields |
| `references/` | clean stems at 48 kHz and 16 kHz, the mixture, the layout and the take hashes. Inference never reads it |
| `backend/experiments/evaluate.py` | PHANTOM's finished session plus `references/` |

`tests/unit/test_experiment_isolation.py` checks this statically:

- No inference module imports `backend.experiments`.
- The API imports it only inside the experiment endpoints.
- Importing the app and the pipeline does not load it.

No model, threshold or code path was changed to recognise these recordings.

## How a composite is built

1. **Registration.** Every take is registered to the take whose head is smallest (the furthest from the
   camera), which becomes the untouched background layer. The method is SIFT keypoints on room pixels
   with person masks excluded, followed by a RANSAC homography per analysis frame, smoothed over time.
   Takes from one tripod session still differ by up to ~20 px, 1 % scale and 0.6° between takes. The
   residual after registration is 0.2–0.3 px.
2. **Person masks.** MediaPipe Selfie Multiclass (Apache-2.0, pinned, `fetch_models.py --experiments`)
   gives a soft person mask. A guided filter refines it against the frame, and it is smoothed over time.
   No generative model touches any face or lip pixel. Front layers are composited with alpha only.
3. **Layout.** Layers are stacked back to front by head size. A front layer moves sideways only as far as
   it must so that the 99th-percentile share of any face behind it covered by its mask stays ≤ 3 %.
4. **Exposure.** A per-channel linear-light gain is measured on room pixels visible in both takes and
   applied to the person layer, so its skin and clothes match the background take's exposure.
5. **Audio.** Each take's audio is placed at its own container offset, so lip sync is exactly as
   recorded. Levels are natural by default (`--levels equal` and per-take `--gain-db` are optional). One
   common gain, applied to every stem, puts the mixture peak at −3 dBFS. Because that gain is the same
   for every take, no voice is suppressed and the stems remain exact references. Pink or file noise at a
   chosen SNR is optional and stored separately.
6. **Length.** The composite is as long as the shortest take.

```bash
python scripts/make_composite.py "take1.mov" "take2.mov" "take3.mov" --name "…"   # → data/experiments/<id>/
python -m backend.experiments.submit data/experiments/<id>      # upload composite only, time it, sample RSS
python -m backend.experiments.evaluate data/experiments/<id>    # scores + TIGER baseline + A/B audio
```

The same steps are available in the Benchmark Arena under **Controlled experiments**: generate, process,
evaluate and export.

## Measurements

The evaluator reports each of these:

- **Mapping.** Each PHANTOM track is matched to the take whose face it follows, using Hungarian matching on
  face position in the canvas. The audio-optimal mapping is reported next to it as a cross-check.
- **SI-SDR and SI-SDRi** for the output against its take's clean stem. Lag search covers ±250 ms; gain is
  irrelevant because the metric is scale-invariant. The score is reported both with and without lag
  compensation.
- **Leakage and artifacts.** The output is projected onto every stem. The dB of each other take, and of the
  residual, are given relative to the target component.
- **Speech kept.** The share of 0.5 s target-speech segments that keep ≥ −6 dB of the clip-wide gain. This
  catches dropped words that a single SI-SDR hides.
- **Sync.**
  - Output lag against the reference.
  - Mouth-to-voice correlation, composite against the original take: the same landmarker runs on both.
  - PHANTOM's frame-slot audit.
- **Identity.**
  - WeSpeaker cosine between the clean takes.
  - Session voiceprint similarity.
  - Verification states.
  - Tracking merges and re-acquisitions.
- **Performance.**
  - Upload-to-ready wall time.
  - Stage times.
  - Falcon RTF per speaker.
  - Peak server RSS: CPU side, sampled at 10 Hz. MPS driver memory is not included.
- **Baseline.** TIGER-speech tiny, audio only. Each reference gets its best output, which is an oracle
  pick that favours the baseline.

## First run: the author ×3 (2026-12-23)

Inputs and setup:

- Three takes, 1620×1080 at 30 fps, one fixed camera, one person in three seats, each take a different
  monologue.
- The composite is 23.57 s (the shortest take). The longest take loses its last 2.4 s.
- The right-hand take was moved 140 px right so that it does not cover the centre face. In that frame the
  centre face's p99 cover is 2.75 %.
- The mixture peak is −3.0 dBFS with 0 clipped samples. Generation took 192 s on CPU.

| PHANTOM track (left → right) | SI-SDR mixture → output | SI-SDRi | Leakage from the other two takes | Artifacts | Speech kept | TIGER (oracle) SI-SDRi |
|---|---|---|---|---|---|---|
| 01 (take 3) | −1.8 → **+3.7 dB** | **+5.5 dB** | −9.4 / −15.4 dB | −5.5 dB | 87 % | −1.5 dB |
| 02 (take 2) | −4.8 → **−2.3 dB** | **+2.5 dB** | −6.5 / **−3.1 dB** | −0.1 dB | 84 % | −1.6 dB |
| 03 (take 1) | −2.7 → **+2.6 dB** | **+5.3 dB** | −11.9 / −11.2 dB | −3.9 dB | 94 % | −0.7 dB |
| mean | | **+4.4 dB** | | | | **−1.3 dB** |

Summary of the run:

- **Mapping.** The visual and audio-oracle mappings agree for all three tracks. Each track's face centre
  lies within 8–11 px of its take's face.
- **Input integrity.** PHANTOM's decoded mixture equals the generated mixture sample for sample (max
  difference 0.0), and every output has the same length as the mixture (377,067 samples). The output lag
  is 0 ms for all three tracks.
- **Sync.** Mouth-to-voice timing is the same in the composite as in the original takes (Δ 0 ms, curve
  correlation ≥ 0.994). The left track's mouth-to-voice peak at 265 ms is present in the original take
  too: it is that take's speaking style, not an offset.
- **Tracking.** There are 3 tracks of one tracklet each, with 0 merges, 0 re-acquisitions and 0 dropped
  frame gaps.
- **Identity.**
  - The clean takes score 0.93–0.94 cosine against each other on WeSpeaker, so the voiceprint cannot
    tell them apart.
  - The session voiceprints score 0.83–0.86 against each other.
  - Verification ended with 8 VERIFIED, 13 UNCERTAIN and 3 SILENT segments. In 3 segments another
    voiceprint scored higher.
  - Those segments were flagged UNCERTAIN and nothing was relabelled or merged. Identity stayed with
    the face, which is the intended behaviour, but the voice check adds no information for a single
    speaker.
- **Performance.** Upload to ready took 32.7 s on a cold server (RTF 1.39), of which 17.8 s was tracking
  and 10.8 s extraction. Falcon ran at RTF 0.11–0.17 per speaker on MPS. Peak server RSS was 720 MB.

**Failures and weaknesses:**

- **Track 02 is weak.** Its SI-SDRi is only +2.5 dB. The left take leaks at −3.1 dB, close to the target's
  own level, and the output is quieter than the reference (target gain 0.64). It is the smallest face in
  the frame (204 px against about 230 px for the others) and the most overlapped in time. Falcon
  separates three copies of one voice by lips alone, and on this track that is only partly achieved.
- **The audio-only baseline fails.** TIGER is worse than the unprocessed mixture for every take, even with
  an oracle output pick.
- **Not acoustically real.** A digital sum of three takes has no shared reverberation or crosstalk, so real
  three-person recordings will behave differently.
- **One run, one person.** These numbers are a case study, not a benchmark average.

Outputs from this run stay on the machine and out of Git:

- `data/experiments/<id>/`: composite, references, evaluation, A/B audio.
- `production_assets/<session>/experiment/`: master and share video, mixture, ground-truth stems, PHANTOM
  stems, comparison videos, `benchmark/results.json`.
- Session production assets: tracking, landmarks, mouth crops, waveforms and spectrograms.

No voiceprints are exported.
