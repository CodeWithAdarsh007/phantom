# Troubleshooting

Start with `python scripts/doctor.py` (`py scripts\doctor.py` on Windows). It lists every problem it finds.
Server logs are in `runtime/server.log`.

| Symptom | Cause and fix |
|---|---|
| `Python 3.11 was not found` | Install 3.11: macOS `brew install python@3.11`; Windows `winget install Python.Python.3.11`; Linux `python3.11` + `python3.11-venv`, or [uv](https://docs.astral.sh/uv/). Then rerun setup. |
| `MISSING ffmpeg` | Install FFmpeg, then **open a new terminal** so PATH updates: `brew install ffmpeg`, `winget install Gyan.FFmpeg`, `sudo apt install ffmpeg`. |
| `ImportError: libGL.so.1` (Linux) | `sudo apt install libgl1 libglib2.0-0` |
| `OSError: libEGL.so.1: cannot open shared object file` (Linux) | MediaPipe face landmarks need EGL: `sudo apt install libegl1 libgles2`. `python scripts/doctor.py` and the setup self-test check for this up front and print the same hint. |
| `PortAudio library not found` (Linux) | Only the server-side device list needs it: `sudo apt install libportaudio2`. Capture runs in the browser. |
| `pip` cannot find `torch==2.14.1` | Your Python is not 3.11, or the platform is unsupported (Intel Mac). Check `python scripts/doctor.py`. |
| Setup stopped halfway | Rerun it. Finished steps are skipped or repeated safely. |
| `BAD HASH` for a model | The download was corrupted or the upstream file changed. Delete that file in `models/` and rerun `python scripts/fetch_models.py`. Never edit the pinned hash to make it pass. |
| `The frontend is not built` | `cd frontend && npm ci && npm run build` (needs Node.js 22+). |
| `Port 8790 was busy; using 8791` | Another program uses 8790. PHANTOM picks the next free port and prints it. Set `PHANTOM_PORT` to choose one. |
| Page loads but says `Only same-origin local requests are allowed` | Open PHANTOM at `http://127.0.0.1:8790` or `http://localhost:8790`, not through another host name or proxy. |
| Falcon runs on CPU although you have a GPU | `python scripts/doctor.py --deep` shows `torch_cuda_build`. If it is `None`, rerun `python scripts/setup.py --torch cuda`. A `warning` line means the GPU warm-up failed; please open a hardware issue with the output. |
| `CUDA is unavailable in this Python process` | You forced `PHANTOM_DEVICE=cuda` (or chose it in Settings) on a build or machine without CUDA. Use `auto` or `cpu`. |
| Processing is slow | Expected on CPU: about real time for 3 speakers on an Apple M4 CPU, slower elsewhere. Lower **max speakers**, or use a GPU. |
| Voices still bleed into each other | Expected to some degree (see [Known limitations](KNOWN_LIMITATIONS.md)). Faces must be visible, frontal and reasonably large; check the A/V offset in Video Lab. |
| Transcripts fail with `Whisper small is not downloaded` | `python scripts/fetch_models.py --whisper` (~480 MB, once). |
| NOISE SUPPRESS does nothing on Windows/Linux | DeepFilterNet3 is downloaded only for macOS arm64 at the moment. |
| Live Studio: no camera or microphone | Capture runs in the browser. Allow permissions for `127.0.0.1`; on macOS also check System Settings → Privacy → Camera/Microphone for your browser. |
| Live Studio: audio clock stopped | The browser's audio output is not rendering. Check the output device, then reload. Use headphones. |
| macOS log: `Class AVFFrameReceiver is implemented in both …` | OpenCV and PyAV each bundle FFmpeg's `libavdevice`. The warning is harmless for PHANTOM, which never uses AVFoundation capture from Python. Note that it prints full paths: remove them before posting a log. |
| `stop.py` says the PID is not PHANTOM | The PID file was stale (e.g. after a reboot). It is removed; nothing else is touched. |

Still stuck? Open a [bug report](https://github.com/Tech-Side-Quest/phantom/issues/new?template=bug_report.yml)
with the doctor output. Review it first and remove anything personal.
