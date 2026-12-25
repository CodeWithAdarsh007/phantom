<p align="center"><img src="docs/assets/banner.png" alt="PROJECT PHANTOM: control what you hear. Tech Side Quest EP.005" width="100%"></p>

# PROJECT PHANTOM

**Control what you hear.**

PROJECT PHANTOM is an experimental, local **audio-visual target-speaker extraction** system. Give it a
video of several people talking over each other. It finds every visible face, follows each person's lips,
and uses those lip movements to pull that person's voice out of the mixed audio. Every voice gets its
own channel, with a fader, mute and solo, as on a mixing console.

It combines computer vision (face detection, landmarks and tracking), visual speech features (mouth crops
fed to the Falcon audio-visual model) and audio processing (chunked extraction, voiceprints, mixing).
Everything runs on your own machine: no cloud, no accounts, no telemetry.

*Tech Side Quest · EP.005, EP.006* · [Instagram](https://www.instagram.com/tech_sidequest/) · [GitHub](https://github.com/Tech-Side-Quest)

> **Status: experimental.** Latest release **v0.2.0 "Programmable Attention"** (EP.006 Fusion Studio,
> [what's new](#new-in-ep006-programmable-attention)), which works with ECHO v0.2.0. Tested on an Apple Silicon Mac. On Windows and Linux the real models
> pass automated tests on GitHub's CPU-only virtual machines, but nobody has confirmed them on a real PC or
> an NVIDIA GPU yet: [help validating them](#hardware-support) is very welcome.

## What you can do with it

* **Select a visible speaker** by clicking their face, and hear only them.
* **Isolate voices from overlapping speech.** Each face gets its own extracted track.
* **Set each speaker's volume** (0–200 %), mute or solo them, and switch while the video keeps playing.
* **Compare** the original mixture and the extracted audio with one key (A/B).
* **Export** each person's WAV, or the mix you made as WAV or MP4 with the original video.
* **Look inside:** spectrograms, the exact mouth crops the model saw, identity timelines, cross-track leakage.
* **Benchmark** on synthetic mixtures with exact references (SI-SDR, leakage, an audio-only baseline).
* **Run everything locally.** The server listens only on `127.0.0.1`.

## Quick start

You need **Python 3.11**, **FFmpeg** and **Node.js 22+** (Node only builds the dashboard). Platform
guides: [macOS](docs/INSTALL_MACOS.md) · [Windows](docs/INSTALL_WINDOWS.md) · [Linux](docs/INSTALL_LINUX.md).

```bash
git clone https://github.com/Tech-Side-Quest/phantom.git
cd phantom
python3 scripts/setup.py          # Windows: py scripts\setup.py
python3 scripts/start.py --open   # → http://127.0.0.1:8790
```

* `scripts/setup.py` is safe to rerun. It creates `.venv`, installs the pinned packages, downloads the
  core models with SHA-256 checks (51.1 MB), builds the dashboard and runs an offline self-test.
  Add `--all` for the optional models (about 63 MB more).
* On Linux and Windows, setup installs the CPU build of PyTorch. Use `--torch cuda` for an NVIDIA GPU;
  that build is experimental and untested.
* Stop the server with `python3 scripts/stop.py`. It stops only PHANTOM's own server.
* If something fails, run `python3 scripts/doctor.py` and include its output in your issue.

**Try it without your own footage.** Build a synthetic two-speaker clip from the public GRID corpus
(about 26 MB, CC BY 4.0, downloaded from the official host):

```bash
python3 scripts/fetch_benchmark_sources.py
.venv/bin/python -m backend.benchmarks.generator S02_two_speakers   # Windows: .venv\Scripts\python
# then upload data/benchmarks/S02_two_speakers/mixture.mp4 in Video Lab
```

## New in EP.006: programmable attention

EP.006 connects PHANTOM to **[PROJECT ECHO](https://github.com/Tech-Side-Quest/project-echo)**, a local desk agent
that watches objects and takes voice commands. In a new dashboard page, **Fusion Studio**, you choose one visible
person, with a click or a hand gesture. PHANTOM extracts only that person's voice and sends only their finished
sentences to ECHO. When two people give ECHO opposite commands at the same time, the selected person's command is
the one ECHO acts on.

```mermaid
flowchart LR
    CAM[Webcam + microphone] --> PH[PHANTOM<br/>Falcon extracts the selected face's voice]
    SEL[Click · keys · point · open palm] --> ATT[Attention controller<br/>one selection, versioned by an epoch]
    ATT --> PH
    PH -- "selected person's utterance + epoch" --> EC[ECHO<br/>checks epoch · Whisper small · parser · tools]
    EC -- "state, replies" --> UI[Fusion Studio dashboard]
    PH -- "extracted voice" --> UI
```

* **One selection, versioned.** Every change of selection increments an *epoch*. Speech that started under an old
  selection is discarded, and ECHO re-checks the epoch after transcription, before it chooses any tool.
* **Fail-closed.** If the selected face disappears, routing pauses; it never jumps to someone else. Two hands
  choosing different people select nobody.
* **Gestures.** Point at a face for 0.7 s, or raise an open palm beside your own face for 1 s (MediaPipe Hand
  Landmarker on the CPU). The hand features come from the EP.005 project KINETIC; KINETIC itself is not needed.
* **Speech recognition for commands:** Whisper small on the CPU by default; Whisper large-v3-turbo on the GPU as an
  opt-in for Hindi.
* **Live Studio is unchanged.** Fusion is an extra page; the two share the engine and never run at once.

**Selection is routing, not authentication.** It decides whose speech ECHO considers, not who someone is.

| Measured on synthetic input (Apple M4) | Result |
|---|---|
| Two-speaker extraction (S02), selected face, SI-SDRi per speaker | STABLE +11.2 / +12.5 dB · FAST +10.7 / +13.4 · QUALITY +12.4 / +14.1 |
| Similar voices, STABLE | +3.5 / +4.7 dB (weak) |
| Browser playback latency, STABLE / FAST (excludes mic input) | 910–942 ms / 652–708 ms |
| Command routing through real ECHO, 18 cases (TTS voices) | 25 Dec: Whisper small 17/18 · turbo 18/18 · Whistle 15/18 (one opposite action). 26 Dec, ECHO v0.2.0: small 14/18 (wake word lost, nothing wrong executed; same with older ECHO) · turbo 18/18 · Whistle 15/18 (no opposite action). [Details](docs/EP006_BENCHMARKS.md#5-command-routing-on-the-real-echo-pipeline) |
| Hand tracking | 6.4–7.1 ms per frame, CPU |

**About the EP.006 video.** It was recorded live with two real people, a laptop webcam and its microphone. It
shows gesture selection, the epoch safeguard refusing a stale utterance, failed and garbled transcripts, the
engine falling back under load, and one command executed for the selected person. It is a demonstration, not a
scored test: **no real-world accuracy is claimed**. Details: [what the recording shows](docs/EP006_DEMONSTRATION.md).
The recordings are not published.

**Try it:** Fusion Studio needs ECHO, which needs an **Apple Silicon Mac**. Follow the
[integration guide](docs/EP006_INTEGRATION_GUIDE.md): install both, run `./start.sh` in ECHO and
`python3 scripts/start.py` here, then open http://127.0.0.1:8790/#/fusion in Chrome with headphones on.

EP.006 docs: [Architecture](docs/EP006_ARCHITECTURE.md) · [Benchmarks](docs/EP006_BENCHMARKS.md) ·
[Integration guide](docs/EP006_INTEGRATION_GUIDE.md) · [Model manifest](docs/EP006_MODEL_MANIFEST.md) ·
[Known limitations](docs/EP006_KNOWN_LIMITATIONS.md) · [Speech-recognition study](docs/EP006_ASR_RELIABILITY.md) ·
[Demonstration](docs/EP006_DEMONSTRATION.md)

## How it works

```mermaid
flowchart TD
    A[Video file or webcam + mic] --> B[Decode: 16 kHz mono audio + frames on the audio clock]
    B --> C[YuNet: detect every face]
    C --> D[MediaPipe landmarks → 96×96 mouth crop per face]
    D --> E[Tracker: one identity per face over time]
    B --> F[Mixed audio]
    E --> G[Falcon audio-visual extraction, once per face]
    F --> G
    G --> H[One voice track per speaker]
    H --> I[WeSpeaker voiceprints: flags identity doubts]
    H --> J[Browser mixer: fader · mute · solo · A/B]
    J --> K[Playback, WAV and MP4 export]
```

Each component is used as follows:

* **Offline (Video Lab).** The whole clip is processed once, in 8 s chunks with 4 s of left context.
  After that, mixing is pure DSP in the browser, so faders respond instantly without re-running a model.
* **Live (Live Studio).** The same chain runs on sliding 2–4 s windows every 0.5 s. Falcon is not a
  streaming model, so live output trails the input by about 1.1–1.3 s, and the UI labels it **BUFFERED**.

More detail: [Architecture](docs/ARCHITECTURE.md) · [Technical notes](docs/TECHNICAL_NOTES.md) ·
[Development guide](docs/DEVELOPMENT.md).

## Model stack

| Model | What it does in PHANTOM | Parameters | Weights | Required | Licence (weights) |
|---|---|---|---|---|---|
| [Falcon](https://huggingface.co/JusperLee/Falcon) (JusperLee et al.) | Audio-visual target-speaker extraction, one pass per face | 11.7 M | 47.2 MB | yes | Apache-2.0 |
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Google) | 478 landmarks per face → mouth crops, lips | not published | 3.76 MB | yes | Apache-2.0 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (Shiqi Yu et al.) | Finds every face, including small ones | 53 k | 0.23 MB | yes | MIT |
| [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) | Voiceprints: checks that a channel is still the same person | 6.6 M | 26.5 MB | optional | CC BY 4.0 |
| [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) | Residual-noise suppression, A/B (macOS arm64 binary only) | — | 27.9 MB | optional | MIT / Apache-2.0 |
| [TIGER-speech tiny](https://huggingface.co/JusperLee/TIGER-speech-tiny) | Audio-only baseline in the Benchmark Arena | 102 k | 0.49 MB | optional | Apache-2.0 |
| [Whisper small](https://huggingface.co/Systran/faster-whisper-small) (faster-whisper) | Optional transcripts | 244 M | ~480 MB | optional | MIT |

* The **core weights total 51.1 MB** (51,147,528 bytes, measured from the files). That is the weights only.
* A full install also needs the Python environment (about 1.3 GB on macOS, more with CUDA builds), the
  optional models, and the `node_modules` used to build the dashboard (about 75 MB).
* Weights are **downloaded from their official sources** and never redistributed here. Details and hashes:
  [Model registry](docs/MODEL_REGISTRY.md) · [models/README.md](models/README.md).

## Dashboard

| Page | What it does |
|---|---|
| **Video Lab** | Upload a video (MP4, MOV, MKV, WebM) and process it. You get one channel per face, each with a fader, mute (M), solo (S), reset and WAV download. Click a face in the video to solo it. ORIGINAL switches to the untouched mixture. EXPORT renders your mix as WAV or MP4; its A/V sync is tested to 0.0 ms. |
| **Live Studio** | Webcam and mic in the browser: click faces to extract their voices into your headphones. **Experimental**, about 1.1–1.3 s behind real time (BUFFERED), with no echo cancellation. Use headphones. |
| **Fusion Studio** (EP.006) | Select one person by click or gesture; their extracted speech drives [ECHO](https://github.com/Tech-Side-Quest/project-echo). Shows the selection and epoch, each utterance's transcript, routing decision, tool and timing. Needs ECHO running (Apple Silicon Mac). [Guide](docs/EP006_INTEGRATION_GUIDE.md) |
| **Signal Lab** | Spectrograms, the exact mouth crops Falcon received, the identity timeline and cross-track leakage. |
| **Model Stack** | Every model with its measured size, SHA-256, parameter count, licence, device and load state. |
| **Benchmark Arena** | 15 synthetic scenarios with exact references: SI-SDR(i), leakage, a TIGER audio-only baseline, sync tolerance, ablation and hardware. Includes A/B listening, plus [controlled experiments](docs/EXPERIMENTS.md) built from separately recorded takes. |
| **Transcripts** | Optional local Whisper transcription per extracted speaker, with per-segment confidence (needs `fetch_models.py --whisper`). |
| **Settings** | Inference device, defaults, storage, and deletion of sessions, mouth crops, voiceprints and transcripts. |
| **Production ▶** | Full-screen 16:9 / 9:16 layouts without app chrome, for screen recording, and a data export (WAV, NPY, JSON) for motion graphics. |

![Benchmark Arena](docs/screenshots/benchmark_arena.png)

## About the Instagram demo

The EP.005 video shows three versions of the same person speaking at once. It is a **controlled
composite**, not a live three-person conversation:

* **Recording:** three monologues were recorded separately, from three seats, with one fixed camera.
* **Compositing:** the takes were layered into one picture with alpha masks (no generative AI on faces or
  lips), and the three audio tracks were summed.
* **Processing:** PHANTOM received only the finished video and its mixed audio, through the ordinary
  upload pipeline.

What you see and hear is the result of these modes:

| What happens | Mode |
|---|---|
| Extracting each voice | **Offline**: 32.7 s of processing for the 23.6 s clip on an Apple M4 |
| Playing the voices back | **Precomputed** tracks, played in sync with the video |
| Faders, mute, solo, click-a-face | **Instant**: gain changes on precomputed tracks, no model inference |
| Live webcam extraction | **Experimental**, about 1.1–1.3 s delay; not what the demo shows |

Against the clean original takes, the extracted voices improved by +5.5, +2.5 and +5.3 dB SI-SDR.
The middle speaker still leaks noticeably. An audio-only model scored −1.3 dB on the same mixture,
because it cannot tell three copies of one voice apart. The method, numbers and failures are in
[Controlled experiments](docs/EXPERIMENTS.md). The recordings themselves are not published.

## Performance

All numbers were measured on an **Apple M4 MacBook Air, 16 GB**, macOS, PyTorch 2.14.1. Other hardware will differ.

| Measurement | MPS | CPU |
|---|---|---|
| Falcon load + warm-up (fresh install self-test) | 2.8 s | — |
| Falcon, one 2 s window | 152–156 ms | 520 ms |
| Offline, 3 speakers, real-time factor (Falcon only) | 0.28 | 1.09 |
| Fresh install, synthetic GRID clip: 16.0 s, 2 faces, upload → ready (first job after start) | 17.3 s (Falcon 3.6 s + 2.2 s) | — |
| Controlled composite: 23.6 s clip, 3 faces, upload → ready (cold server) | 32.7 s (RTF 1.39; tracking 17.8 s, extraction 10.8 s) | — |
| Falcon per speaker on that clip | 2.6–3.9 s (RTF 0.11–0.17) | — |
| Peak server memory during that job (CPU-side RSS, excludes GPU driver memory) | 720 MB | — |
| Process memory with every model loaded | ≈2.2 GB RSS | |
| Live end-to-end delay (Chrome, BALANCED, 2 faces) | 1.1–1.2 s | — |

Extraction quality on **synthetic GRID mixtures** with exact references, as mean SI-SDR improvement:

| Mixture | Result |
|---|---|
| 2 speakers | +11.8 dB |
| 3 speakers | +6.6 dB (one voice clean, two partly leaky) |
| 3 speakers with café babble, or fan + keyboard (5 dB SNR) | +7.0 / +7.6 dB |
| 2 similar voices | +2.1 dB (weak; the audio-only baseline does better here) |

Every number and failure case: [Benchmarks](docs/BENCHMARKS.md) · [Test report](docs/TEST_REPORT.md).

## Hardware support

| OS | Hardware | Backend | Status |
|---|---|---|---|
| macOS (Apple Silicon) | M-series | MPS | **Tested**: M4, 16 GB, full suite and end-to-end inference |
| macOS (Apple Silicon) | M-series | CPU | **Tested**: benchmarks and model tests on the M4 CPU |
| macOS (Intel) | x86_64 | — | **Unsupported**: no PyTorch 2.14 / ONNX Runtime / MediaPipe wheels |
| Windows | x86_64 CPU | CPU | **CI-verified on a hosted VM**: real models run (Falcon 500 ms per 2 s window); real PCs unconfirmed |
| Windows 11 | NVIDIA GPU | CUDA | **Untested**: code paths exist; [help wanted](docs/HARDWARE_COMPATIBILITY.md) |
| Linux (x86_64) | CPU | CPU | **CI-verified on a hosted VM**: real models run (Falcon 605 ms per 2 s window); real PCs unconfirmed |
| Linux (x86_64) | NVIDIA GPU | CUDA | **Untested**: code paths exist; help wanted |
| Linux (aarch64) | CPU | CPU | **Untested**: wheels exist for every dependency |
| Browsers | Chrome | — | **Tested** · Safari and Firefox untested |

* **CPU-only:** offline extraction works; Live Studio is not real-time on a CPU
  ([details](docs/HARDWARE_COMPATIBILITY.md#cpu-only-machines)).
* **Device selection** is automatic: CUDA, then MPS, then CPU. Override it with
  `PHANTOM_DEVICE=cuda|mps|cpu`, or in Settings.
* Each model is **warmed up on its device before use**. In auto mode, a GPU that fails falls back to the
  CPU with a warning. The Model Stack page shows the device each model really uses.
* Hosted CI cannot test Apple MPS or NVIDIA CUDA, so passing CI is not evidence that GPU inference works.
  Details: [Hardware compatibility](docs/HARDWARE_COMPATIBILITY.md).

## Limitations

* **Voices still leak.** With three or more overlapping voices, or similar voices, other people remain
  audible in a channel (see the benchmark numbers above).
* **No face, no extraction.** Occluded faces, profile views, small faces and poor lighting degrade
  extraction. A person who talks off-camera cannot be isolated.
* **Audio–video misalignment** hurts quality. Video Lab measures the container offset and has a manual
  A/V offset control.
* **Speed depends on hardware.** On a CPU, offline processing is about real time for 3 speakers on an M4,
  and slower on smaller CPUs.
* **Live mode is experimental:** buffered (about 1.1–1.3 s), tested only with simulated devices, with no
  echo cancellation.
* **Not a hearing aid.** PHANTOM is not a medical or certified hearing-assistance device.
* **Smart glasses are a concept,** not a feature.
* **Fusion Studio (EP.006)** is measured on synthetic input only; selection is not identity verification; the
  unselected voice can still leak into a command; Hindi is weak with the default recogniser
  ([EP.006 limitations](docs/EP006_KNOWN_LIMITATIONS.md)).

More: [Known limitations](docs/KNOWN_LIMITATIONS.md).

## Privacy and ethical use

* PHANTOM processes everything locally, binds only to `127.0.0.1`, makes no network calls after setup and
  sends no telemetry.
* Recordings, mouth crops, voiceprints and transcripts stay in `data/` on your machine. You can delete
  them from Settings.
* **Get consent** before recording or processing other people's conversations. Voiceprints are biometric
  data, and the law where you live may require consent.
* PHANTOM is **not** intended for covert surveillance or eavesdropping. Muting someone changes only what
  *you* hear through PHANTOM.

More: [Privacy](docs/PRIVACY.md) · [Security policy](SECURITY.md).

## Contributing

Contributions are welcome, especially **real-hardware validation** on Windows, Linux and NVIDIA GPUs,
benchmarks (including Hindi and Hinglish), and installation fixes. Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and the issues labelled
[good first issue](https://github.com/Tech-Side-Quest/phantom/labels/good%20first%20issue). Using an AI
coding agent? Point it at [AGENTS.md](AGENTS.md).

## Credits

PHANTOM is an application and systems-integration project by **Tech Side Quest**. The pretrained models
are the work of their authors; PHANTOM does not claim them:

* **Falcon** audio-visual target-speaker extraction: Kai Li (JusperLee) et al.
  ([code](https://github.com/JusperLee/Falcon), [weights](https://huggingface.co/JusperLee/Falcon)). PHANTOM
  vendors its inference runtime unmodified.
* **TIGER**: JusperLee et al. ([code](https://github.com/JusperLee/TIGER)).
* **MediaPipe**: Google. **YuNet**: Shiqi Yu et al., OpenCV Zoo.
* **WeSpeaker**: Wang et al. **DeepFilterNet**: Schröter et al.
* **Whisper**: OpenAI, CTranslate2 conversion by Systran.
* **GRID corpus**: Cooke, Barker, Cunningham and Shao. **ESC-50**: Piczak. Both are used for the benchmarks.
* **EP.006:** MediaPipe Hand Landmarker (Google). Fusion Studio's commands are handled by
  [PROJECT ECHO](https://github.com/Tech-Side-Quest/project-echo), which runs Whisper small (OpenAI, Systran
  conversion), Whistle, Needle and Mirage (Cactus), and optionally Whisper large-v3-turbo (OpenAI, MLX community
  conversion). Model licences: [MODEL_LICENSES.md](MODEL_LICENSES.md).
* **Community:** thanks to [@CodeWithAdarsh007](https://github.com/CodeWithAdarsh007) for PHANTOM's first community
  contribution and Linux validation ([#10](https://github.com/Tech-Side-Quest/phantom/pull/10)).

Licences and notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence

PHANTOM's own code is under the [MIT licence](LICENSE). Vendored code and downloaded models keep their own
licences ([notices](THIRD_PARTY_NOTICES.md)):

* The vendored Falcon code is Apache-2.0; the vendored TIGER code is MIT.
* The WeSpeaker weights are CC BY 4.0, which requires attribution.
* The benchmark noise clips (ESC-50) are CC BY-NC 3.0, non-commercial. They are never committed.

---

**Tech Side Quest** · Small models. Ridiculous systems. ·
[Instagram @tech_sidequest](https://www.instagram.com/tech_sidequest/) · [github.com/Tech-Side-Quest](https://github.com/Tech-Side-Quest)
