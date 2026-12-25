# EP.006 architecture: programmable attention

PHANTOM decides **whose voice** to keep. ECHO decides **what to do** with what that person said. A click, a key or
a hand gesture decides **who to listen to**. Everything runs on one computer. The only network traffic is loopback
HTTP between PHANTOM (127.0.0.1:8790) and ECHO (127.0.0.1:8765).

Fusion Studio (`http://127.0.0.1:8790/#/fusion`) is the page that ties these together. Live Studio (`#/live`) and
every EP.005 page work exactly as before; Fusion is an additional page, not a replacement.

## 1. The abstraction: attention as a routing decision

In a room with several people talking, a voice assistant normally hears everyone and acts on whatever it
transcribes. Programmable attention adds one explicit, inspectable decision in front of it:

> **Exactly one visible person is selected at a time, or nobody. Only speech extracted for that person, produced
> while they were selected, can reach the assistant.**

That decision has four properties, and each one is enforced in code rather than by convention:

| Property | What it means | Where it is enforced |
|---|---|---|
| **Single source of truth** | Selection changes in one place, whatever caused it (mouse, keyboard, gesture, clear, end of session). | `backend/fusion/attention.py` (`AttentionController.select`) |
| **Versioned** | Every change increments a *selection epoch*. Audio, utterances and ECHO requests all carry the epoch they were produced under. | `LiveEngine` (`backend/streaming/live.py`), `segmenter.py`, ECHO bridge |
| **Fail-closed** | If the selected face is lost, routing pauses (`TARGET_UNCERTAIN`). The selection is never moved to someone else automatically. Two hands choosing different people select nobody. | `attention.py`, `gestures.py` |
| **Checked twice** | ECHO checks the session and epoch when an utterance arrives *and again after transcription, before any tool is chosen*. | ECHO `backend/integrations/phantom.py` (`why_not`, `gate`) |

**Selection is routing, not authentication.** It answers "whose speech should the assistant consider right now?",
not "who is this person?". Anyone who stands in front of the camera and is selected can give commands. The
optional voice enrolment shows an uncalibrated similarity score; it is not identity verification. ECHO's own
safety rules (validated tool arguments, confirmation for consequential actions, no shell, file, payment or
messaging tools) apply to every command, selected or not.

## 2. Components

```mermaid
flowchart LR
    subgraph Browser["Chrome · Fusion Studio (#/fusion)"]
        MIC[Microphone<br/>20 ms blocks]
        CAM[Camera<br/>JPEG frames, capture-time stamped]
        UI[Attention / ECHO / gesture panels<br/>playback of extracted voice]
    end

    subgraph PHANTOM["PHANTOM server · 127.0.0.1:8790"]
        WS["/ws/fusion<br/>Host + Origin checks"]
        ENG["LiveEngine, SELECTED mode<br/>Falcon on the selected face only"]
        VIS["Vision thread<br/>YuNet + Face Landmarker + tracker"]
        HAND["HandWorker<br/>MediaPipe Hand Landmarker, CPU ~12 Hz"]
        GES[GestureSelector]
        ATT["AttentionController<br/>selection + epoch"]
        SEG["UtteranceSegmenter<br/>energy VAD, half-duplex"]
        EC["EchoClient<br/>loopback only"]
    end

    subgraph ECHO["ECHO server · 127.0.0.1:8765"]
        BR["PHANTOM bridge<br/>session + epoch gate"]
        ASR["Speech recognition<br/>Whisper small (default) · Whisper turbo · Whistle"]
        PAR["Deterministic parser → Needle 3 fallback"]
        REG["Validated tool registry<br/>watch rules, find object, …"]
    end

    MIC --> WS
    CAM --> WS
    WS --> ENG
    WS --> VIS
    VIS --> ATT
    WS --> HAND --> GES --> ATT
    UI -- "click / keys" --> WS --> ATT
    ATT -- "switch target, epoch+1" --> ENG
    ENG -- "chunks (track, epoch)" --> SEG
    ENG -- "extracted audio" --> UI
    SEG -- "final utterance" --> EC
    SEG -- "interim (text only)" --> EC
    ATT -- "attention changes" --> EC
    EC --> BR --> ASR --> PAR --> REG
    BR -- "state, phase, speaking (5 Hz poll)" --> EC
```

| Part | File | Notes |
|---|---|---|
| SELECTED live mode, hop/guard timing, selection epochs, chunk hooks | `backend/streaming/live.py` | Live Studio's own modes are unchanged |
| Attention controller | `backend/fusion/attention.py` | one selection path; occlusion → `TARGET_UNCERTAIN` |
| Utterance segmenter | `backend/fusion/segmenter.py` | epoch-tagged; 500 ms pre-roll; 0.8 s hangover (1.5 s after a short opener such as "Echo,") |
| Gesture selection | `backend/fusion/gestures.py` | pointing dwell, open palm, ambiguity rules |
| Consent enrolment (memory only) | `backend/fusion/enroll.py` | WeSpeaker cosine similarity, labelled uncalibrated |
| Session, lifecycle, diagnostics | `backend/fusion/session.py`, `diagnostics.py` | diagnostics are opt-in and stay on disk locally |
| ECHO client | `backend/fusion/echo_client.py` | refuses any non-loopback URL |
| WebSocket endpoint, Live/Fusion engine lock | `backend/api/app.py` | |
| Fusion Studio page and 9:16 recording views | `frontend/src/pages/fusion.ts` | |
| ECHO side | [project-echo](https://github.com/Tech-Side-Quest/project-echo) `backend/integrations/phantom.py`, `docs/PHANTOM_BRIDGE.md` | |

**Relation to PROJECT KINETIC.** KINETIC (the EP.005 hand-and-voice desk) is **not** a runtime dependency and is not
needed to run Fusion. `gestures.py` re-implements KINETIC's hand-feature definitions (which fingers are extended,
where the index finger points) in Python, and both projects use the same public MediaPipe Hand Landmarker model,
which `scripts/fetch_models.py --all` downloads from Google with a pinned SHA-256.

## 3. Selection, epochs and why stale speech cannot act

* `AttentionController` is the only place a selection changes. Every change asks the live engine to switch
  target, which increments the **selection epoch**. Each extracted audio chunk carries the epoch it was produced
  under.
* The segmenter never joins audio from two epochs: an utterance in progress when the selection changes is
  discarded ("selection changed during the utterance"). Chunks from a face that is no longer selected are dropped
  before segmentation.
* A final utterance is checked locally (session, epoch, state) before it is sent. PHANTOM waits up to 1 s until ECHO
  has acknowledged that epoch.
* ECHO checks session and epoch on arrival and again after transcription, before any tool is chosen (`gate`). A
  change of epoch also drops ECHO's pending "say yes to confirm".
* Occlusion or loss of the selected face gives `TARGET_UNCERTAIN`: routing pauses, and the selection is never
  transferred. It recovers only when the tracker reacquires the same track id or someone selects again.
* Hands-free speech must address ECHO by name ("Echo, …") in the first three words of the transcript, before ECHO's
  parser, fallback or router runs. This was added after a measured failure: ECHO's Hinglish fallback once
  hallucinated a command from ordinary speech ([benchmarks](EP006_BENCHMARKS.md#5-command-routing-on-the-real-echo-pipeline)).
  The wake word is a filter, not a security boundary.
* Interim captions use ECHO's `/api/phantom/transcribe`, which only returns text and never acts.

### Walkthrough: two people give opposite commands at once

Two people sit in front of the camera. Person A is selected. A says "Echo, start watching my phone" while B says
"Echo, stop watching my phone" at the same moment.

1. The microphone hears both. PHANTOM's live engine runs Falcon **only for A's face**, so the audio it emits is A's
   voice with some of B's leaking through (how much depends on the voices; see the benchmarks).
2. Each chunk is tagged with A's track id and the current epoch, say 3. The segmenter collects A's chunks into one
   utterance and ends it after 0.8 s of quiet.
3. PHANTOM checks the session and epoch are still current and sends the utterance (audio, epoch 3, track A) to ECHO.
4. ECHO's bridge checks epoch 3 is still current, transcribes it with Whisper small, checks the wake word, and
   checks epoch 3 again. Only then does the parser read "start watching my phone" and create a watch rule.
5. B's command was never extracted as an utterance of its own, so it never reached ECHO as a command. If enough of
   B leaked into A's audio to produce both "start" and "stop", ECHO's polarity check refuses to guess and asks the
   user again instead of acting.
6. Now someone selects B (click or gesture). The epoch becomes 4. Anything A was still saying is discarded, and any
   epoch-3 utterance still queued or being transcribed is refused as stale. B's next "Echo, stop watching my phone"
   removes the rule.

The automated version of this walkthrough is `backend/benchmarks/ep006_fusion.py routing`, against a headless ECHO
with synthetic voices ([results](EP006_BENCHMARKS.md#5-command-routing-on-the-real-echo-pipeline)). It is a test of
the routing logic, not evidence about real rooms.

## 4. Lifecycle states (shown live)

`IDLE · LISTENING · EXTRACTING · TRANSCRIBING · THINKING · ACTION_EXECUTING · RESPONDING · TARGET_UNCERTAIN ·
DEGRADED`. TRANSCRIBING, THINKING and ACTION_EXECUTING come from ECHO's own trace of the command in progress
(`/api/phantom/state.phase`), not from timers. RESPONDING means ECHO's speech output is active (plus a short tail);
PHANTOM is half-duplex then and discards captured speech. DEGRADED means ECHO is unreachable while routing, the
engine is overloaded, or a short hop fell back to 500 ms.

## 5. Modes and timing

| Mode | Speech recognition | Gestures | What it shows |
|---|---|---|---|
| A · LIVE | off | off | extraction and playback only |
| **B · ECHO** (default) | route | off | extracted, epoch-gated utterances drive ECHO |
| C · GESTURE | route | on | as B, with selection by pointing or open palm |
| D · COMPARE | compare | off | extracted vs raw-microphone transcript of the same span; nothing is routed |

Timing presets (SELECTED mode, one face): **FAST** 250/80 ms hop/guard, **STABLE** 500/80 ms (default), **QUALITY**
500/80 ms with 4 s context instead of 2 s. Hop and guard never change the model's context length. FAST lowers
latency but raises speech-recognition errors, so the dashboard recommends STABLE for commands.

Speech recognition for commands: **Whisper small** (faster-whisper int8, CPU) by default. **Whisper large-v3-turbo**
(MLX, Apple GPU) is opt-in for Hindi, because it competes with Falcon for the GPU and makes playback choppier.
**Whistle** (ECHO's push-to-talk recogniser) can be chosen for comparison. See the
[model manifest](EP006_MODEL_MANIFEST.md).

## 6. Gesture rules

* **Point** (index straight, ring and pinky curled) at a face for 0.7 s, or hold an **open palm** beside your own
  face for 1.0 s.
* The pointing person's own face (nearest the wrist) is excluded. A second face within 0.45 face widths of the
  ray makes the gesture AMBIGUOUS, which selects nobody.
* **Two hands choosing different people** in the same frame (two raised palms, or a point and a palm at different
  faces) are also AMBIGUOUS. Two hands choosing the same person still select them.
* 1.5 s cooldown; the hand must be lowered before the next selection.
* All geometry is in the camera's own pixel coordinates, so the mirrored preview cannot swap left and right.

## 7. Engine ownership: Live Studio and Fusion Studio

Both pages drive the same live engine, so only one can use it at a time. Fusion holds a lock while it runs. If
Live Studio is opened in another tab during a Fusion session, its WebSocket is closed with code 1013 and the page
says that Fusion Studio is using the live engine. Starting Fusion twice in one session restarts its workers
instead of duplicating them. Malformed WebSocket messages get an error reply instead of closing the session.

## 8. Privacy and safety

* Audio, transcripts and voice references stay in memory. Enrolment needs a consent tick per recording.
  END SESSION stops capture, clears the selection, references, transcripts and buffers, and tells ECHO.
* **Diagnostics are opt-in** (the dashboard asks for confirmation). When on, each utterance's audio and transcript
  are saved under `data/diagnostics/` on this computer for later replay (`scripts/replay_diagnostics.py`). That
  folder contains voice recordings: keep it private, and delete it when no longer needed. It is gitignored.
* Both servers bind 127.0.0.1 and check the Host and Origin headers; `/ws/fusion` uses PHANTOM's existing checks.
* ECHO never sends a Discord alert for a rule created by voice through PHANTOM unless the user enables it in the
  dashboard.

## 9. Stateful streaming: not attempted, and why

Falcon is run statelessly on overlapping windows. Making it truly streaming would need per-layer caches for the
frequency BiLSTM, the time-direction LSTM, causal attention keys and values and every convolution, plus handling of
the stride-2 U-Net (upsampling depth 4: each output frame depends on a pyramid of past frames), cumulative layer
norm statistics and STFT framing (n_fft 256, hop 128). The checkpoint was trained on whole windows, so cached
inference would also need numerical validation against windowed output. Measurements show the model uses right
context (shorter hops, i.e. less right context per emitted sample, cost up to 4 dB on similar voices), so a
strictly causal stream would probably lose quality as well. The hop/guard presets offer the latency choice instead.
