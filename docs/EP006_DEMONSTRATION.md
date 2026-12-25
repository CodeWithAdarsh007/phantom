# EP.006 demonstration: what the recording shows

The EP.006 video (Tech Side Quest, Instagram) was recorded live with **two real people in a real room**, a laptop
webcam and the laptop microphone, on an Apple M4 MacBook Air. This page separates what the recording visibly
shows from what was measured elsewhere, what was only tested synthetically, and what has not been validated at
all.

The raw recordings, screen captures, diagnostics and any extracted voice audio from that session are **not
published**, and are not in this repository.

**Build.** The demonstration ran the EP.006 development build. The code published here is that build plus later
fixes from the pre-publication audit: two-hand gesture ambiguity, the Live/Fusion engine lock, restart and
malformed-message handling, and a diagnostics path check (see the [changelog](../CHANGELOG.md)). None of these
change what the recording shows.

## 1. Visible in the recording

Read from the dashboard on screen. These are single observations, not measurements.

**Live Studio (`#/live`)**

* Two faces are detected and tracked, each with its own channel. Clicking a face switches whose voice is
  extracted.
* The MAX preset (several faces per hop) **could not keep up**. The dashboard repeatedly showed "MAX cannot keep up
  (525–567 ms per 500 ms hop). Dropped the lowest-priority speaker until load falls." This is the designed overload
  behaviour on this laptop, and it is visible in the video.

**Fusion Studio (`#/fusion`)**

* Ran at FAST timing (250/80 ms hop/guard, 2 s context). For part of the session the dashboard showed **DEGRADED:
  "fell back to the 500 ms hop"**, the automatic fallback when the short hop overloads.
* Speech recognition was **Whisper small** (faster-whisper int8), as the ECHO panel shows.
* **Selection by gesture worked on screen.** An open palm beside a face moved the selection from nobody to that
  person ("face #2 · gesture"). A pointing selection is also shown. Hand tracking reported 18.5–41.7 ms per frame
  on the CPU.
* **The epoch safeguard is visible.** One utterance ("echo, sound okar") was refused with "stale: utterance from
  epoch 1, the current selection is epoch 2", because the selection had changed in between. Nothing executed.
* **Several utterances failed.** Garbled transcripts ("ka mahalin ba bella bahat marwa"), "(no transcript)" and a
  wake word repeated without a usable command ("echo, echo, phone") did not lead to an action.
* **A command executed for the selected person.** With face #2 selected by gesture (epoch 3), "Echo, stop
  monitoring my phone" was routed to ECHO and transcribed by Whisper small. ECHO ran `delete_watch_rule` and replied
  "Stopped watching phone." while the dashboard showed RESPONDING (PHANTOM not listening, half-duplex). The phone
  was held up to the camera as the watched object.
* One timing breakdown on screen: speech end → transcript 5,221 ms (ASR 3,710 ms), speech end → result 5,428 ms,
  including end-of-speech wait and extraction of 1,510 ms. This is one observation, far slower than the synthetic
  round trips (about 1 s in ECHO). It probably reflects load during the DEGRADED period, but this was not
  investigated.

## 2. Observed but not measured

* In the first physical session (2026-12-24), the developer reported that Live Studio extraction sounded clean on
  headphones. That is a subjective impression. No reference recordings exist, so no SI-SDR or word error rate can be
  computed for any real session.
* An earlier physical session on 2026-12-24 found that Live Studio worked but Fusion's voice commands mostly did
  not. That diagnosis led to the speech-recognition upgrade ([EP006_ASR_RELIABILITY.md](EP006_ASR_RELIABILITY.md)).

## 3. Validated only on synthetic input

These are measured, but only with GRID corpus mixtures and text-to-speech voices
([EP006_BENCHMARKS.md](EP006_BENCHMARKS.md)):

* extraction quality (SI-SDRi) for each timing preset;
* engine and browser latency, switch time, endurance;
* command routing through the real ECHO pipeline (25 Dec: 17/18 with Whisper small, 18/18 with turbo, 15/18 with Whistle; rerun with ECHO v0.2.0 in the benchmarks);
* speech-recognition accuracy under simulated leakage, including Hindi and Hinglish;
* stale-epoch refusal, target-uncertain pause, unsafe-request refusal, half-duplex.

## 4. Not validated

* **Real-world accuracy of anything.** No scored trials were run in the recorded session, so there is no real
  success rate for extraction, recognition, routing or gestures. None is claimed.
* Gesture accuracy on real hands (correct, wrong and missed selections).
* The structured physical rounds in the [integration guide](EP006_INTEGRATION_GUIDE.md#physical-test-protocol),
  including simultaneous conflicting commands scored over repeated attempts.
* Real Hindi and Hinglish speech.
* Barge-in and the half-duplex timing with real speakers.
* More than two people; different rooms, lighting, cameras or microphones.
* Windows, Linux, NVIDIA GPUs and Intel Macs. Fusion Studio needs ECHO, which runs only on Apple Silicon Macs.
* Identity of any kind. Selection is routing, not authentication.

## 5. Known failures seen in the recording

| Failure | What it shows | Status |
|---|---|---|
| MAX overload in Live Studio | the MAX preset exceeded the 500 ms hop budget with two faces on an M4 Air | designed fallback; documented |
| DEGRADED fallback in Fusion at FAST timing | the 250 ms hop overloaded alongside speech recognition and hand tracking | designed fallback; STABLE recommended for commands |
| Garbled or empty transcripts | residual leakage and real speech still defeat the recogniser at times | open; see [EP006_KNOWN_LIMITATIONS.md](EP006_KNOWN_LIMITATIONS.md) |
| About 5.4 s from end of speech to result (one observation) | the real path can be much slower than the synthetic numbers | not investigated |
