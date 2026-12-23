# Privacy

PHANTOM processes faces and voices, which are biometric data. It is built so that none of it leaves
your computer.

## What stays local

* **All inference runs on this machine** (Falcon, MediaPipe, YuNet, WeSpeaker, DeepFilterNet3, TIGER,
  Whisper). There are no cloud APIs, accounts, API keys or paid services.
* **The server listens on `127.0.0.1` only** and refuses cross-origin requests (`Origin` must be the
  same local host and port), so other websites open in your browser cannot drive it.
* **No telemetry.** Hugging Face Hub is forced offline with telemetry disabled; OpenTelemetry export is
  disabled; FastAPI's tracing hooks are switched off; the frontend bundles its fonts and loads nothing
  from a CDN.
* **No internet needed after setup.** `scripts/setup.py` downloads the pinned model files once and verifies
  their SHA-256; at runtime nothing is downloaded.

## What is stored, and where

| Data | Location | Delete with |
|---|---|---|
| Uploaded media (copy) and session results | `data/sessions/<id>/` | Video Lab → delete session |
| Mouth crops fed to Falcon | `data/sessions/<id>/analysis/crops/` | Settings → delete crops |
| Voiceprints (256-d speaker embeddings) | `data/sessions/<id>/embeddings/` | Settings → delete embeddings |
| Transcripts | `data/sessions/<id>/transcripts/` | Settings → delete transcripts |
| Production exports | `production_assets/<id>/` | delete the folder |
| Live mode | **nothing is written** unless you press REC OUTPUT, which downloads a file in the browser | — |
| UI preferences | browser `localStorage` (device, mode, last session) | Settings → reset |

Nothing is deleted automatically: retention is "keep until you delete". Deleting a session removes its
whole folder. The `data/`, `production_assets/` and `runtime/` folders are excluded from git.

## Camera and microphone

They are opened only while Live Studio runs (the header shows `CAM / MIC: LIVE ●`) and released when
you press STOP or leave the page. Frames and audio go to the local server over the loopback interface,
are processed in memory and dropped.

## Consent

Only process recordings of people who agreed to it. Voiceprints and production exports that include
embeddings are biometric; the export is off by default for embeddings and the manifest carries a
privacy notice. Do not publish exports of people who have not consented.

## System audio

PHANTOM does not install drivers or change audio routing. Capturing other apps' audio (for example
with BlackHole) is documented in `TECHNICAL_NOTES.md` as a manual, optional step you would do yourself.
