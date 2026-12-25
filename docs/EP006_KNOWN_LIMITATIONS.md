# EP.006 known limitations

These limitations cover Fusion Studio and programmable attention. PHANTOM's general limitations (extraction
quality, live mode, hardware) are in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). The numbers behind them are in
[EP006_BENCHMARKS.md](EP006_BENCHMARKS.md).

## Evidence

* **Measurements are synthetic.** They use GRID mixtures and text-to-speech voices. The real two-person recording is
  a demonstration, not a scored test ([EP006_DEMONSTRATION.md](EP006_DEMONSTRATION.md)). There is no real-world
  accuracy figure for extraction, recognition, routing or gestures.
* **One machine.** Everything was measured on an Apple M4 MacBook Air. Fusion Studio needs ECHO, which needs an
  Apple Silicon Mac; Windows, Linux, NVIDIA and Intel Macs are untested and unsupported for Fusion.

## Attention is not identity

* **Selection is routing, not authentication.** Whoever is selected can command ECHO. Nothing verifies who a person
  is. ECHO's own safety rules apply to every command.
* The optional voice enrolment shows an uncalibrated cosine similarity. It is not a probability. In EP.005,
  WeSpeaker could not separate three takes of the same person (0.93–0.94), so it cannot verify identity.
* Track ids can change if the tracker loses a face for longer than its reacquisition window. Enrolment and
  selection are keyed by track id.

## Extraction and leakage

* **The unselected voice still leaks.** On similar voices, SELECTED mode reaches only +3.5 / +4.7 dB SI-SDRi at
  STABLE, and FAST is worse (+2.3 / +0.3 dB). Leaked words can reach the transcript.
* A speaker 10 dB quieter than the others is not recovered (S04).
* A person who speaks off camera cannot be selected. The off-screen-command test was inconclusive about whether
  PHANTOM protects against it.

## Speech recognition and commands

* **A recogniser can confidently hear the opposite command.** Whistle heard "stop monitoring SpongeBob" as "start
  monitoring" (3 of 3 runs on 25 Dec), and ECHO created the rule. ECHO v0.2.0 ([#2](https://github.com/Tech-Side-Quest/project-echo/issues/2))
  re-checks Whistle's rule changes with Whisper small, asks again when they disagree, and needs clear start evidence
  before it creates a rule. This makes opposite actions much rarer on synthetic speech, but it cannot rule them out:
  if the recogniser in use confidently hears the opposite word, the text is a valid command.
* **ASR cannot tell speakers apart.** If enough of the other person's command leaks through, it can be transcribed.
  ECHO's polarity check refuses an utterance that contains both start and stop, but it cannot catch a leaked command
  that replaces the selected person's words entirely.
* **Hindi and Hinglish are weak with the default.** Whisper small got 1/7 Hindi and 3/8 Hinglish clips right even on
  clean synthetic audio. Whisper turbo does better (7/7, 7/8) but competes with Falcon for the GPU and makes playback
  choppy. Real Hindi speech is untested, and the Hinglish vocabulary was tuned on the evaluation clips.
* **FAST timing raises recognition errors** for every recogniser tested. Use STABLE for commands.
* **The wake word is a filter, not a guarantee.** A garbled sentence can start with something heard as "Echo"; the
  parser and router then decide. Needle executes only at confidence ≥ 0.5 and asks for confirmation below that.
* **Latency.** About 2 s from the end of speech to a result on synthetic input (0.8 s end-of-speech wait plus about
  1.2 s recognition). One observation in the real recording took 5.4 s.

## Lifecycle and timing

* **No barge-in.** Half-duplex discards anything said while ECHO speaks. It relies on 5 Hz polling with 300 ms
  margins and has not been tested with real speakers and microphones.
* The energy VAD is not a speech classifier; noise can open an utterance (the wake word then filters it).
* Browser latency figures exclude microphone input latency. Latency drifts upward during long sessions as the
  playback lead grows after underruns.
* The MAX preset in Live Studio and FAST timing in Fusion can overload a laptop; the engine falls back (drops a
  speaker, or returns to the 500 ms hop) and shows DEGRADED.

## Gestures

* Gesture accuracy on real hands is unmeasured.
* The pointing person's face is taken as the one nearest the wrist; arms crossing between people can confuse it.
  AMBIGUOUS prevents a wrong pick only when two faces are near the ray, or when two hands choose different people.

## Privacy

* Diagnostics, when turned on, save voice recordings under `data/diagnostics/`. They are local and gitignored but
  are biometric data: get consent, keep them private, delete them when done.
* ECHO keeps its own logs and database of commands (see ECHO's privacy section).

## Not built

* True stateful streaming of Falcon ([why](EP006_ARCHITECTURE.md#9-stateful-streaming-not-attempted-and-why)).
* A large-model re-check of commands (it would add about 1.4 s and GPU contention for a gain only in Hindi).
* Lip–audio sync scoring (SyncNet) and speaker-conditioned extraction (WeSep): licence terms unclear, not
  downloaded.
* Falcon-Big: evaluated, no measurable gain, not integrated.
