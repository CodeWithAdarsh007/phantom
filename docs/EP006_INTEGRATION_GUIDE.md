# EP.006 integration guide: running PHANTOM, ECHO and Fusion Studio

This guide installs the two public projects, runs each one on its own, then connects them in Fusion Studio. It
ends with the physical test protocol used to evaluate the system with real people.

* **PHANTOM** (this repository) works on its own: Video Lab, Live Studio and every other EP.005 page need nothing
  from ECHO.
* **ECHO** ([Tech-Side-Quest/project-echo](https://github.com/Tech-Side-Quest/project-echo)) works on its own as a
  desk agent with its own camera and push-to-talk microphone.
* **Fusion Studio** (`#/fusion`) needs both running on the same computer.
* **PROJECT KINETIC** (EP.005) is not needed and is not published. Fusion's gesture selection re-implements the
  hand features it needs, with the public MediaPipe Hand Landmarker model
  ([architecture](EP006_ARCHITECTURE.md#2-components)).

## 1. Requirements

| | PHANTOM alone | Fusion Studio (PHANTOM + ECHO) |
|---|---|---|
| Computer | Apple Silicon Mac tested; Windows and Linux CPU in CI only | **Apple Silicon Mac only** (ECHO's models and voice need it) |
| Python | 3.11 | 3.11 for PHANTOM **and** 3.12+ for ECHO (separate virtual environments) |
| Other | FFmpeg, Node.js 22+ (build only) | as before, plus ECHO's requirements (its README) |
| Browser | Chrome | Chrome: it reports camera capture times, which Fusion uses; Safari and Firefox are untested |
| Disk | about 1.4 GB (venv, `node_modules`, core models) | plus about 0.9 GB ECHO venv and about 0.7 GB ECHO models; plus 1.6 GB if you add Whisper turbo |
| Audio | headphones | **headphones** for PHANTOM's output: otherwise its playback feeds back into the microphone |

Tested on one Apple M4 MacBook Air (16 GB). Nothing in EP.006 has been tested on Windows, Linux, NVIDIA GPUs or
Intel Macs.

## 2. Install

**PHANTOM**

```bash
git clone https://github.com/Tech-Side-Quest/phantom.git
cd phantom
python3 scripts/setup.py --all      # --all adds the optional models, including the hand model for gestures
python3 scripts/doctor.py           # include this output in any issue
```

Without `--all`, everything except gesture selection and voice enrolment works. Fusion Studio then shows
"hand model missing (hand_landmarker.task); run scripts/fetch_models.py --all" in the gesture panel.

**ECHO**, at the commit this guide was tested with:

```bash
git clone https://github.com/Tech-Side-Quest/project-echo.git
cd project-echo
git checkout 4dbe8201d19266d8676ae9f6fea1eb29c3ada7aa   # EP.006 bridge merge (#1); later commits on main should also work
./setup.sh                          # pinned packages and models, SHA-256 verified; includes Whisper small
```

Optional, for Hindi commands: ECHO's `requirements-turbo.txt` explains how to add Whisper large-v3-turbo
(1.6 GB). Read the GPU-contention note in §4 first.

## 3. Run each project on its own

| Project | Start | Open | Stop |
|---|---|---|---|
| PHANTOM | `python3 scripts/start.py --open` | http://127.0.0.1:8790 | `python3 scripts/stop.py` |
| ECHO | `./start.sh` | http://127.0.0.1:8765 | Ctrl-C in its terminal |

Both bind 127.0.0.1 only and refuse requests whose Host or Origin header is not local.

## 4. Run Fusion Studio

1. Start ECHO: `./start.sh` in `project-echo`. In ECHO's dashboard, enrol the object you want to watch (for
   example a phone) and make sure its camera can see it.
2. Start PHANTOM: `python3 scripts/start.py`.
3. Open **http://127.0.0.1:8790/#/fusion in Chrome**, allow the camera and microphone, and put headphones on.
4. Choose a mode and press START:
   * **A · LIVE**: extraction only.
   * **B · ECHO** (default): the selected person's speech goes to ECHO.
   * **C · GESTURE**: as B, plus selection by pointing at a face (0.7 s) or an open palm beside your own face (1 s).
   * **D · COMPARE**: extracted vs raw-microphone transcripts; nothing is sent as a command.
5. Select a person: click their face, press keys 1–6, or use a gesture in mode C. Press 0 to clear.
6. The selected person says **"Echo, …"** followed by a command, for example "Echo, start watching my phone".
   Hands-free speech without the wake word is ignored on purpose.

| Setting | Default | Notes |
|---|---|---|
| Timing | STABLE (500/80 ms) | FAST lowers latency but raises recognition errors; use STABLE for commands |
| Speech recognition | `whisper-small` (CPU) | `whisper-turbo` handles Hindi but competes with Falcon for the GPU (playback gets choppy); `whistle` for comparison |
| HALF-DUPLEX | on | speech captured while ECHO is talking is discarded |
| DIAGNOSTICS | off | when on, saves each utterance's audio and transcript under `data/diagnostics/`; asks for confirmation first |
| DISCORD ALERTS | off | voice-created rules alert only on this computer unless enabled |

| Port | Process |
|---|---|
| 8790 | PHANTOM (`PHANTOM_PORT` or `--port` to change) |
| 8765 | ECHO |
| 8766 | ECHO's headless test harness (testing only) |

`PHANTOM_ECHO_URL` points PHANTOM at a different ECHO, for example the harness:
`PHANTOM_ECHO_URL=http://127.0.0.1:8766 python3 scripts/start.py`. Only loopback addresses are accepted.

**Live Studio and Fusion Studio share one engine.** While Fusion runs, opening Live Studio in another tab shows
"Fusion Studio is using the live engine"; stop Fusion first.

### Try the conflicting-command case

1. Two people sit side by side, both faces visible. Mode B, STABLE.
2. Select person A. At the same time, A says "Echo, start watching my phone" and B says "Echo, stop watching my
   phone". Expected: only A's command acts, and ECHO's rule list shows the phone.
3. Select B. Repeat with the roles swapped. Expected: the rule is removed; A's speech is not routed.
4. Watch the ECHO panel: each utterance shows its epoch, transcript, whether it was routed and why, the tool and
   the timing. "stale" and "selection changed during the utterance" mean the epoch safeguard refused it.

What happens inside is walked through in [EP006_ARCHITECTURE.md](EP006_ARCHITECTURE.md#walkthrough-two-people-give-opposite-commands-at-once).
Real-room accuracy of this case has not been measured ([limitations](EP006_KNOWN_LIMITATIONS.md)).

## 5. Automated testing without a camera or microphone

ECHO's headless harness runs ECHO's real models with temporary data and no camera, microphone, speaker or Discord:

```bash
# in project-echo
.venv/bin/python scripts/phantom_harness.py --port 8766 --objects "spongebob,wallet"
# in phantom
PHANTOM_ECHO_URL=http://127.0.0.1:8766 EP006_ASR=whisper-small .venv/bin/python -m backend.benchmarks.ep006_fusion routing
```

Never point tests at a real ECHO with Discord configured. See [EP006_BENCHMARKS.md](EP006_BENCHMARKS.md#how-to-reproduce).

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| DEGRADED "ECHO not reachable at …" | ECHO is not running on 8765, or `PHANTOM_ECHO_URL` is wrong. Start ECHO; Fusion keeps extracting meanwhile. |
| DEGRADED "fell back to the 500 ms hop" | FAST timing overloaded the machine. Use STABLE. |
| Live Studio closes with "Fusion Studio is using the live engine" | Stop the Fusion session (or close its tab), then reload Live Studio. |
| Gesture panel: "hand model missing" | `python3 scripts/fetch_models.py --all` |
| ECHO trace: "requested speech backend 'whisper-turbo' is not installed; used Whistle" | Install the optional turbo packages and weights (ECHO's `requirements-turbo.txt`), or select `whisper-small`. |
| Every utterance "not addressed to ECHO" | Start with "Echo," (first three words). A pause of up to about 1.5 s after "Echo," is tolerated. |
| Commands refused as "stale" | The selection changed after the utterance started. Select first, then speak. |
| Choppy extracted audio with `whisper-turbo` | Expected: turbo shares the Apple GPU with Falcon. Use `whisper-small` unless you need Hindi. |
| Feedback or ECHO reacting to PHANTOM's playback | Use headphones; keep HALF-DUPLEX on. |
| ECHO and Chrome cannot both use the webcam | Give ECHO a second (USB) camera pointed at the object and Chrome the built-in camera pointed at the people. |
| Wrong action on the Whistle recogniser | Known: Whistle can hear "stop" as "start". Use `whisper-small` (the default). |

## Physical test protocol

Use this to evaluate the system with real people. **Everyone recorded must agree first.** Keep screenshots,
recordings and the diagnostics folder private: they contain faces, voices and rooms. Score every attempt; report
failures as well as successes. A perfect transcript with no action is a failure, and so is a correct action caused
by the unselected person.

**Setup for every round:** ECHO running with the object enrolled and visible to its camera, and no rule for it
active. Fusion Studio in mode B, STABLE, `whisper-small`, HALF-DUPLEX on, DISCORD ALERTS off, headphones on.
Optionally turn DIAGNOSTICS on (with consent) so failures can be replayed afterwards with
`.venv/bin/python scripts/replay_diagnostics.py`.

| Round | Who speaks | Selected | Say | Expected |
|---|---|---|---|---|
| A | one person, alone | that person | "Echo, start watching my phone." then "Echo, stop watching my phone." | rule created, then removed |
| B | both at once | A | A: "Echo, start watching my phone." · B: "Echo, stop watching my phone." | rule created; B's command never acts |
| C | both at once | B | same sentences as B | rule removed (create it first) or "no rules"; A's "start" never acts |
| D | both, varied wording | A, then B | "Echo, keep an eye on my phone." · "Echo, monitor the phone." · "Echo, you can stop monitoring now." | the matching action, from the selected person only |
| E | one, then both | either | Hinglish and Hindi, e.g. "Echo, mera phone dekhte raho." · "Echo, phone dekhna band karo." | as English; switch to `whisper-turbo` first |
| F | the selected person | switch mid-sentence | start a command, select the other face halfway | nothing executes ("selection changed during the utterance") |
| G | both chat, no "Echo" | either | 30 s of normal conversation | nothing executes ("not addressed to ECHO") |
| H | as B and C | by gesture (mode C) | point or open palm to select, then B and C | same as B and C |

Do A–D and F–H five times each and E three times per sentence. Swap seats halfway through. Optionally repeat the
key rounds at FAST timing.

**Scoring sheet**, one line per attempt:

```
round, attempt, selected, said_by_selected, said_by_other, transcript_shown, wake (found/missing),
routed (y/n), tool, rule_list_after, correct_action (y/n), wrong_action (y/n), speech_end_to_result_ms, note
```

Count per round: correct commands executed, wrong commands executed, valid commands rejected (with the reason
shown), unselected person's commands executed, wake-word misses, recognition errors (wrong transcript), routing
errors (right transcript, wrong or no tool) and selection errors. For gestures (round H), also count correct, wrong
and missed selections.

As of this release, **no scored physical rounds have been completed**. The EP.006 recording is a demonstration,
not a scored test ([EP006_DEMONSTRATION.md](EP006_DEMONSTRATION.md)).
