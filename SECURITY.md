# Security policy

## Reporting a vulnerability

Please report vulnerabilities **privately** through GitHub's private vulnerability reporting: open the
repository's **Security** tab and choose **Report a vulnerability**. Do not open a public issue.

Include the affected version or commit, steps to reproduce and the impact you expect. You should get a
first response within 7 days. This is a community project, so fixes are best-effort.

## Supported versions

Only the latest release on `main` is supported.

## Security model

PHANTOM is a **single-user, local application** with no login. It is meant to run on your own computer
and be reached only from that computer.

* **Network**
  * The server binds to `127.0.0.1` by default.
  * Requests must carry a local `Host` header (`127.0.0.1`, `localhost` or `[::1]`), which blocks
    DNS-rebinding pages.
  * Requests with an `Origin` must be same-origin. The live WebSocket applies the same checks.
  * Do not bind it to other interfaces or expose the port. Use an SSH tunnel for remote access.
* **Files**
  * Uploads are limited to known media types and 4 GB.
  * Session IDs are validated.
  * File-serving routes use allow-lists and are tested against path traversal.
* **Processes**
  * FFmpeg and the optional DeepFilterNet3 binary run as subprocesses with argument lists, never a shell.
  * `scripts/stop.py` stops only the PID it recorded, after checking that it is this project's server.
* **Supply chain**
  * Model files are pinned to exact revisions and verified by size and SHA-256 before use.
  * PyTorch checkpoints load with `weights_only=True` and strict keys.
  * Python dependencies are pinned in `requirements-lock.txt`, and npm dependencies in `package-lock.json`.
  * Runtime Hugging Face access is offline.
* **Secrets:** none are needed. There are no API keys, tokens or accounts.
* **Privacy:** recordings, mouth crops, voiceprints and transcripts stay in `data/`. See
  [docs/PRIVACY.md](docs/PRIVACY.md).
