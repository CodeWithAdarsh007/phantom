# Model licences

**No model weights are stored in this repository.** `scripts/fetch_models.py` downloads each file from its
publisher at a pinned URL or revision and verifies its SHA-256. The publisher's licence applies to your copy.
PHANTOM's MIT licence covers PHANTOM's own code only.

Licences below are as declared by each publisher (model card, repository licence file or download page), checked
on 2026-12-25. This is a summary, not legal advice; read the publisher's terms before redistributing anything.

## Models PHANTOM downloads

| Model | Source (pinned) | Licence declared | Fetched by |
|---|---|---|---|
| Falcon (`falcon.pt`) | huggingface.co/JusperLee/Falcon @ `e50af934` | Apache-2.0 | `fetch_models.py` (required) |
| MediaPipe Face Landmarker float16 v1 | storage.googleapis.com/mediapipe-models | Apache-2.0 | `fetch_models.py` (required) |
| YuNet 2023mar | github.com/opencv/opencv_zoo | MIT | `fetch_models.py` (required) |
| **MediaPipe Hand Landmarker float16 v1** (EP.006) | storage.googleapis.com/mediapipe-models | Apache-2.0 | `fetch_models.py --all` (gesture selection) |
| WeSpeaker ResNet34-LM ONNX | huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM @ `f0c48c29` | **CC BY 4.0** (attribution required) | `fetch_models.py --all` |
| DeepFilterNet3 (`deep-filter` 0.5.6, macOS arm64) | github.com/Rikorose/DeepFilterNet releases | MIT OR Apache-2.0 | `fetch_models.py --all` |
| TIGER-speech tiny | huggingface.co/JusperLee/TIGER-speech-tiny @ `63c431b0` | Apache-2.0 | `fetch_models.py --all` |
| Whisper small (faster-whisper int8) | huggingface.co/Systran/faster-whisper-small, tested @ `536b0662` | MIT | `fetch_models.py --whisper` |
| MediaPipe Selfie Multiclass | storage.googleapis.com/mediapipe-models | Apache-2.0 | `fetch_models.py --experiments` |
| Falcon-Big (evaluation only, EP.006) | huggingface.co/JusperLee/Falcon-Big @ `676a37c0` | Apache-2.0 | not fetched by any script; place it at `models/falcon/falcon-big.pt` to repeat the evaluation (`docs/EP006_ASR_RELIABILITY.md`) |

## Models ECHO uses in Fusion Studio

Fusion Studio sends audio to ECHO, which runs its own models. They are installed by ECHO's `setup.sh`, never by
PHANTOM. ECHO documents them in its own
[MODEL_LICENSES.md](https://github.com/Tech-Side-Quest/project-echo/blob/v0.2.0/MODEL_LICENSES.md):

| Model | Licence declared |
|---|---|
| Whisper small (faster-whisper int8, Systran) | MIT |
| Whistle, Needle 3 (Cactus) and the Cactus engine | Apache-2.0 |
| Mirage (Cactus) | Apache-2.0 (the current card; the file is byte-identical to ECHO's pinned revision, whose card stated none) |
| Whisper large-v3-turbo, MLX conversion (optional) | none stated on the conversion's card; OpenAI's original weights are MIT |
| Hima TTS Nano Hindi (optional ECHO voice, opt-in since ECHO v0.2.0) | "other", with no terms stated |
| Kokoro-82M (optional voice) | Apache-2.0 |

## Evaluated and not downloaded

| Model | Reason |
|---|---|
| SyncNet | weights offered for research use; terms for other use could not be confirmed |
| WeSep and other speaker-conditioned extraction checkpoints | licence unclear |

## Datasets used by the benchmarks (never redistributed)

GRID corpus (CC BY 4.0) and ESC-50 (CC BY-NC 3.0, non-commercial). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
