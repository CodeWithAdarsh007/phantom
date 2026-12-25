# EP.006 — speech recognition and command reliability upgrade

Written 2026-12-24. **The measurements here are on synthetic audio.** The diagnosis comes from a first physical
test with two people on 2026-12-24, in which Live Studio extraction worked but Fusion's voice commands did not.
After these fixes the EP.006 demonstration was recorded with two people; what that recording does and does not
show is in [EP006_DEMONSTRATION.md](EP006_DEMONSTRATION.md). The physical test protocol is in the
[integration guide](EP006_INTEGRATION_GUIDE.md#physical-test-protocol).

## 1. Root causes (from the physical session)

Evidence comes from ECHO's own database (`tool_calls`, read from a scratch copy) and the bridge stats for the session:
accepted 13, not_addressed 15, stale_after_transcript 1.

| Layer | Finding | Evidence |
|---|---|---|
| **A. Extraction** | Not the main cause. The user reported clean extraction live. Offline, the larger Falcon-Big checkpoint did not lower word errors (§4). | user report; GRID table below |
| **B. Segmentation** | A short pause after "Echo," ended the utterance. The 0.7 s hangover cut "Echo," off as a 0.18–0.22 s fragment, which was discarded as too short. The rest then arrived without the wake word ("Missing wake word"). | discarded 0.18 / 0.22 s utterances followed by not_addressed rows |
| **C. ASR** | Whistle is excellent on clean English but degrades quickly when another voice leaks through. It has no Hindi. On ECHO's fallback path, faster-whisper small was **forced to Hindi**, so it produced doubled or garbled English ("Eko, start watching my phone. Start watching my phone."). | ids 53, 58, 63; synthetic table below |
| **D. Wake word** | Mostly a consequence of B. Devanagari "इको" was not recognised as the wake word. | not_addressed 15 |
| **E. Command interpretation** | **The main cause of "correct transcript, no tool".** The parser only matched `\bwatch\b`, so "watching" failed. That sent the text to the Hindi-forced fallback, and then to Needle, which offered `delete_watch_rule` (**the opposite action**) at 0.14 confidence. "Phone" also silently added a Discord alert. "Echo starts with you, Michael" was routed to Needle as delete "Michael" and was rejected. | ids 53, 58, 62, 63 |

"Selection changed during the utterance" is the epoch safeguard working as designed. A target change invalidates
stale utterances. This behaviour is kept.

## 2. Fixes

**ECHO** ([project-echo](https://github.com/Tech-Side-Quest/project-echo), see its `docs/PHANTOM_BRIDGE.md`)

* Parser: inflected verbs (watch/watching/monitoring/tracking/guarding/keep an eye…), natural phrasings, Hinglish
  (`nazar rakho`, `nigrani`, `dekhte raho`), and stop forms (`stop/stopped/quit/cancel/don't … watching`,
  `no longer`, `dekhna band`).
* Explicit polarity detection.
  * If a transcript contains both start and stop, ECHO **asks** ("I heard both start and stop. Please say it
    again.") instead of guessing. "Don't stop" counts as both.
  * There is no fuzzy correction between start and stop.
* Needle is never followed into the opposite action. A bare start/stop cue word in the transcript vetoes it, and
  ECHO asks for a repeat.
* "Stop watching" with no object removes the rule only if exactly one rule exists.
* Status questions ("are you watching…?") never create rules.
* Discord.
  * It is added only when the user names a channel outside the object's own words, so "phone" no longer adds it.
  * Fusion input denies Discord unless the user turns on **Discord alerts** in the dashboard. Default: off.
* Devanagari wake word and vocabulary map (इको → echo, फ़ोन → phone, …). Spelling variants are mapped only where
  they are phonetic duplicates. A word that could flip the action is never mapped.
* Optional speech backend **Whisper large-v3-turbo (MLX, fp16)**.
  * Selected per request. Preloaded or unloaded via `POST /api/phantom/asr`.
  * Language detection is limited to English/Hindi. One encoder pass is shared by language ID and decoding.
  * The token cap is proportional to duration, which stops repetition loops. Repetitive output is flagged by
    compression ratio.
  * Whistle remains ECHO's default and fallback. If the turbo weights are missing, ECHO uses Whistle and says so
    in the trace.

**PHANTOM** (this repository)

* Segmenter: 500 ms pre-roll, 0.8 s hangover, and a 1.5 s hangover while fewer than 0.8 s have been voiced. This
  keeps "Echo, … start watching my phone" as one utterance. Long speech still splits. Short isolated noise is still
  discarded. Only final utterances reach ECHO. Interim captions are display-only.
* Fusion speech model selector.
  * Default **Whisper small** (faster-whisper small, int8, CPU: ECHO's existing fallback model, forced Hindi with
    its prompt, no new download).
  * **Whisper large-v3-turbo** (MLX, opt-in; best for Hindi) and **Whistle** (fastest) are one click away. The
    dashboard warns about turbo's measured playback cost (§5).
  * **Compare** mode (D) runs both on the same audio and shows both transcripts with their latencies.
* **Diagnostics recording**: off by default, with an explicit consent dialog.
  * Saves `<uid>_asr_input.wav`, `<uid>_raw_mic.wav`, the transcript and the result to
    `data/diagnostics/<session>/`.
  * Stops at END SESSION.
  * The saved audio can be replayed through any backend from the dashboard or `scripts/replay_diagnostics.py`.
* ECHO panel: speech model and load state, extraction settings, wake status, routed/rejected, tool result, and
  per-stage latency (ASR, speech end → transcript, ECHO reasoning). No confidence values are invented: only what
  ECHO returns is shown.
* A FAST-timing warning appears when ECHO commands are active (§4).
* Live Studio is **unchanged**: no shared defaults were touched. Falcon-Big is evaluated through an exporter hook,
  not wired into the engine.

## 3. Speech recognition benchmark (synthetic)

**What it is.** 311 clips made with macOS `say`:

* 240 English commands: 6 voices (Aman, Rishi, Tara, Samantha, Daniel, plus Lekha for Hindi). 60 per condition.
* 28 Hindi-voice commands (7 per condition).
* 32 romanised Hinglish commands (8 per condition).
* 11 negatives: silence, noise, and non-command speech.

**Conditions:**

* clean: the command alone.
* leak12 / leak6: a competing command mixed in at −12 / −6 dB, as residual leakage after extraction.
* mix0: the raw 0 dB mix, with no extraction.

**How it is scored.** Every transcript goes through **ECHO's real parser**. "Correct" means the right tool with the
right action and object. "Wrong action" means a tool was chosen but it is not the expected one.

**Limits.**

* These are TTS voices, not people.
* The competitor is a *different command*, so a transcript of the competitor counts as a wrong action. That is a
  deliberately harsh case.
* The Hindi spelling variants were added after inspecting these transcripts, so the Hinglish and Hindi rows are
  optimistic.

Cells are **correct / wrong action** (n = 60 per English condition, 8 Hinglish, 7 Hindi). Negatives: actions
taken on 11 silence/noise/non-command clips. Latency is per clip on the M4 Air (median / p95).

| Backend | en clean | en leak12 | en leak6 | en mix0 | Hinglish clean | Hinglish leak12 | Hinglish leak6 | Hindi clean | Hindi leak12 | Hindi leak6 | Negatives acted | Latency ms | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Whistle (original) | 59/0 | 42/1 | 31/4 | 20/6 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 14 / 25 | 114 |
| **faster-whisper small, forced Hindi + prompt (Fusion default)** | 59/1 | 58/0 | 57/1 | 46/7 | 3/0 | 1/0 | 1/0 | 1/0 | 1/1 | 1/0 | 0 | 1184 / 1315 | 930 |
| Whistle with ECHO's fallback chain (ECHO's own default; simulated from the two rows above) | 60/0 | 44/1 | 38/4 | 39/8 | 3/0 | 1/0 | 1/0 | 1/0 | 0/1 | 1/0 | 0 | 15 / 1265 | — |
| faster-whisper small, auto language | 60/0 | 60/0 | 58/2 | 40/15 | 1/1 | 1/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 2666 / 5544 | 936 |
| Whisper large-v3-turbo, English only | 58/0 | 60/0 | 57/2 | 44/16 | 3/0 | 1/2 | 0/3 | 2/0 | 0/3 | 0/6 | 0 | 1352 / 1491 | 1680 |
| Whisper large-v3-turbo, en\|hi + vocabulary prompt | 59/0 | 59/1 | 55/4 | 42/16 | 5/0 | 7/0 | 2/3 | 6/0 | 0/4 | 1/5 | 0 | 1352 / 1424 | 1281 |
| **Whisper large-v3-turbo, en\|hi (opt-in)** | 58/0 | **60/0** | **57/2** | 44/16 | **7/0** | 6/0 | **4/0** | **7/0** | **5/1** | 1/5 | 0 | 1403 / 1536 | 1766 |

English word error rate (clean / leak12 / leak6 / mix0): Whistle 0.023 / 0.273 / 0.377 / 0.741; turbo en|hi
0.006 / 0.003 / 0.014 / 0.166.

**The Whistle fallback-chain row.** It replays ECHO's own rule on the stored transcripts: when Whistle heard the
wake word but its text did not parse, use faster-whisper small's text if that parses. The chain is limited by
Whistle missing the wake word under leakage, because the fallback never runs then. Needle routing is not simulated in
any row.

**How the Fusion default was chosen.** Accuracy alone pointed to turbo:

* Under leakage it is the best or tied for best in English: 60 correct at −12 dB vs Whistle's 42.
* It is the only backend that handles both Hinglish and Hindi.
* It never acted on a negative.

The Chrome contention check (§5) then showed that turbo **degrades Fusion's extracted-audio playback**, because it
shares the Apple GPU with Falcon. Under the regression-protection rules, it therefore became opt-in. faster-whisper
small (forced Hindi + prompt) runs on the CPU, did not change playback at all, and is within one or two clips of
turbo in English at −12 and −6 dB (58/0 and 57/1 vs 60/0 and 57/2).

* On the raw 0 dB mix it takes fewer wrong actions (7 vs 16), because it garbles the competitor's words rather than
  transcribing them cleanly. Fusion feeds extracted audio, which is the leak regime, not the raw mix.
* What it gives up is Hindi and Hinglish (1/7 and 3/8 clean, vs turbo's 7/7 and 7/8). For Hindi commands, choose
  turbo and accept the playback cost.
* The vocabulary prompt made results worse under leakage (en leak6 55/4, Hindi leak12 0/4), so it was not adopted.
* English-only turbo matches en|hi in English but loses Hindi, so it was not adopted either.

## 4. Extraction × ASR (GRID, synthetic)

18 GRID spans exported from PHANTOM: clean, raw mix, and Falcon output with each timing preset. Two runs used
Falcon-Big. Word error rate is normalised (letter/digit tokens split; digit and letter names canonicalised). The
sample is small: 18 spans, about 108 words.

Word error rate, lower is better; 108 reference words per cell. Turbo's STABLE result was re-run once:
0.667 and 0.722.

| Backend | clean | raw mix | FAST | STABLE | QUALITY | BIG_STABLE | BIG_QUALITY |
|---|---|---|---|---|---|---|---|
| Whistle | 0.426 | 1.000 | 0.954 | 0.833 / 0.843 | 0.898 | 0.917 | 0.833 |
| faster-whisper small, forced Hindi + prompt | 0.296 | 0.796 | 0.769 | 0.731 | 0.861 | — | — |
| faster-whisper small, auto | 0.093 | 0.750 | 0.972 | 0.722 | 0.963 | — | — |
| Turbo, en\|hi + vocabulary prompt | 0.120 | 1.296 | 0.759 | 0.704 | 0.759 | — | — |
| **Turbo, en\|hi** (English-only identical) | 0.093 | 0.704 | **1.389** | **0.667 / 0.722** | 0.750 | 0.713 | 0.769 |

**Findings.**

* **FAST timing hurts recognition for every backend tested.** FAST's WER is higher than STABLE's in all six rows.
  The size of the gap depends on the model: 0.04 for forced-Hindi small, 0.12 for Whistle, 0.25 for small auto, and
  0.67 to 0.72 for turbo (1.389 vs 0.667–0.722). The likely cause is the 250 ms hop: it produces more boundary
  artefacts, and turbo turns them into insertions. The dashboard now warns about this.
  Use **STABLE** for ECHO commands. FAST is still fine for listening.
* **Falcon-Big brings no measurable benefit.**
  * Speech recognition with turbo: BIG_STABLE 0.713 vs STABLE 0.667–0.722; BIG_QUALITY 0.769 vs QUALITY 0.75.
  * With Whistle: BIG_STABLE 0.917 vs STABLE 0.833–0.843.
  * Speed, at a 2 s context, 500 ms hop, on the M4 Air while the benchmark was also running: Falcon-Big takes
    322 ms median per window with 0 skipped windows.
  * At a 4 s context it takes 620 ms median, and 32 windows were skipped.
  * It is therefore **not integrated** into the live engine. It remains in `models/falcon/` (verified, gitignored)
    and can be evaluated with `--big`.
* Extraction recovers less than it appears to. On GRID's letter/digit grammar, turbo's WER on extracted audio is
  close to its WER on the raw mix. The command benchmark (§3, leak rows) is the more relevant measure: recognition
  holds up at −12 dB and −6 dB leakage, which is the regime extraction puts you in.

## 5. Resources and latency (MacBook Air M4, measured)

| Backend | Load | Peak memory | Latency per command (median / p95) |
|---|---|---|---|
| Whistle (Cactus) | 63 ms | RSS 114 MB | 13.5 / 24.8 ms |
| Whisper large-v3-turbo (MLX fp16) | 0.6 s (weights cached) | RSS 1766 MB, MLX peak 2039 MB | 1403 / 1536 ms |
| faster-whisper small (int8, CPU) | loads on first use | RSS ~930 MB | 1184 / 1315 ms |

Whisper small adds about 1.2 s between the end of speech and the transcript, and turbo about 1.4 s. Commands still execute about 2 s after the
speaker stops, because the hangover adds 0.8 s. The dashboard shows each stage separately.

### Playback regression check (Chrome, synthetic)

Setup:

* Real Chrome with fake camera and microphone fed from the synthetic S02 GRID clip.
* Mode B, STABLE timing, 30 s per run.
* ECHO is the headless harness on :8766.
* GRID speech never says "Echo", so every utterance is transcribed and then refused: 7 per run.

That makes this a worst case for contention: speech recognition runs after every utterance.

| Speech model | Runs | Playback latency median / p95 (ms) | Underruns | Falcon window median / p95 (ms) |
|---|---|---|---|---|
| Whistle | 2 | 910–942 / 910–942 | 1, 1 | 164–166 / 183 |
| **Whisper small (CPU)** | 3 (one with the default) | 910–942 / 910–942 | 1, 1, 2 | 165–167 / 179–186 |
| Whisper large-v3-turbo (GPU) | 2 | 914–972 / **1534–1572** | **7, 6** | 164–167 / **680–693** |

Turbo's decoding competes with Falcon on the Apple GPU. Falcon's slowest windows stretch to about 0.7 s, and the
browser's playback queue runs dry. This is reproducible, and it is why turbo is not the default. Live Studio
(`#/live`) runs no speech recognition, so it is unaffected by any of these choices. Results are in
`artifacts/ep006/qa_asr_*/result.json` (gitignored).

## 6. What was deliberately not done

* No hard-coded test sentences, no fabricated responses, and no fuzzy correction between start and stop.
* The wake-word requirement is not relaxed. Selection-epoch invalidation is unchanged.
* Discord is not enabled for Fusion. It needs the dashboard toggle.
* The dual-quality architecture (a fast model plus a re-check by a large model) was not built. Whistle already
  provides the fast interim captions, and one final Whisper pass decides the command. A second, larger pass would
  add 1.4 s and the GPU contention measured in §5, for a gain only in Hindi. Turbo is available for that case.
* No automatic model downloads. Turbo's weights were already in the local HF cache. Only Falcon-Big was downloaded,
  once, and verified.

## 7. Known limitations

* **A competitor's command can still be transcribed.** With the raw mix (0 dB), turbo transcribes whichever voice
  dominates, so it scored 44/60 correct and 16 wrong. Hindi at −6 dB scored 1/7. Extraction quality and the
  selection epoch are the guard. ASR cannot tell speakers apart.
* Turbo outputs "you" on silence or noise. The wake word stops it from acting (0 actions on all negatives).
* The Hinglish and Hindi results are tuned on the evaluation set. Expect lower accuracy with real voices.
* With the Whisper small default, Hindi and Hinglish commands are weak (1/7 and 3/8 even when clean). Use turbo
  for Hindi, and expect choppier listening while it decodes.
* Nothing here was tested on Windows, Linux or NVIDIA hardware. MLX is Apple-silicon only, and Whistle remains the
  backend everywhere else.
* **Whistle can mishear "stop" as "start".** Re-measured on 2026-12-25 with the routing suite (synthetic voice
  "Daniel", three runs): Whistle transcribed "Echo, stop monitoring SpongeBob" as "Echo, start monitoring
  Spongebob", and ECHO created the rule. Whisper small and turbo heard it correctly. This is one reason Whisper
  small is Fusion's default; see [EP006_KNOWN_LIMITATIONS.md](EP006_KNOWN_LIMITATIONS.md).
* Physical evidence is limited to the recorded EP.006 demonstration ([EP006_DEMONSTRATION.md](EP006_DEMONSTRATION.md)).
