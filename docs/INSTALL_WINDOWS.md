# Install on Windows 11

> **Status: untested on real hardware.** PHANTOM was built on macOS. On Windows the same Python scripts run
> natively in PowerShell, without Bash or WSL. So far only the unit tests have run, in CI on a hosted
> Windows runner. If you try it, please report the result with the
> [hardware report template](https://github.com/Tech-Side-Quest/phantom/issues/new?template=hardware_report.yml).

## Requirements

| | |
|---|---|
| Windows | 11, x86_64 (Windows on Arm is untested) |
| Python | 3.11 from python.org or `winget` (`py -3.11` must work) |
| FFmpeg | `ffmpeg.exe` and `ffprobe.exe` on your PATH |
| Node.js | 22 LTS or newer: only to build the dashboard |
| Disk | about 2 GB with CPU PyTorch, or about 5–6 GB with CUDA PyTorch |
| RAM | 8 GB minimum; 16 GB recommended |
| GPU (optional) | NVIDIA with a recent driver that supports CUDA 12.6 |

## Steps (PowerShell)

```powershell
winget install Python.Python.3.11
winget install Gyan.FFmpeg
winget install OpenJS.NodeJS.LTS
# close and reopen PowerShell so the new PATH is picked up

git clone https://github.com/Tech-Side-Quest/phantom.git
cd phantom
py scripts\setup.py                 # CPU PyTorch (works everywhere, slower)
# or, with an NVIDIA GPU (experimental):
py scripts\setup.py --torch cuda    # PyTorch 2.14.1 + CUDA 12.6 wheels (~2.5 GB)

py scripts\start.py --open          # → http://127.0.0.1:8790
py scripts\stop.py
py scripts\doctor.py --deep         # shows whether Falcon really ran on CUDA or fell back to CPU
```

* `--torch cuda130` uses the CUDA 13.0 wheels instead. Pick it if your driver is new and the 12.6 build fails.
* To force a device, run `$env:PHANTOM_DEVICE="cuda"` before `start.py`, or use Settings → device.
  Forcing CUDA fails loudly if it does not work, instead of quietly using the CPU.
* The optional DeepFilterNet3 noise suppression is not available on Windows yet: setup downloads only
  the macOS binary.
* Camera and microphone are captured **by the browser**, not by Python. Allow access when Live Studio asks.
  Windows privacy settings must allow desktop apps (your browser) to use the camera and microphone.

## WSL2 (alternative)

Running PHANTOM inside WSL2 Ubuntu also works in principle. Follow the [Linux guide](INSTALL_LINUX.md) and
open `http://127.0.0.1:8790` in your Windows browser (WSL2 forwards localhost). Because capture happens
in the Windows browser, the webcam and microphone are not affected by WSL's lack of USB devices. CUDA in
WSL2 needs NVIDIA's WSL driver. This path is untested too.

## If something fails

* Run `py scripts\doctor.py` and paste the output into an issue. It removes your user name, host name and paths.
* See [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
