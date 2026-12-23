# Contributing to PHANTOM

Thanks for helping. Small, well-scoped pull requests are the easiest to review and merge. You do not need
write access: fork, branch, and open a pull request.

## The workflow

1. **Fork** `Tech-Side-Quest/phantom` on GitHub and clone your fork:
   ```bash
   git clone https://github.com/<you>/phantom.git && cd phantom
   git remote add upstream https://github.com/Tech-Side-Quest/phantom.git
   ```
2. **Set up:**
   ```bash
   python3 scripts/setup.py --all                          # Windows: py scripts\setup.py --all
   .venv/bin/python -m pip install -r requirements-dev.txt  # Windows: .venv\Scripts\python -m pip ...
   ```
3. **Branch:** `git switch -c fix/short-description`.
4. **Change, then test:**
   ```bash
   .venv/bin/python -m pytest tests/unit -q        # always
   .venv/bin/python -m pytest -q -rs               # if you touched models, pipeline or API
   cd frontend && npm run build                    # if you touched the frontend
   ```
5. **Open a pull request** against `main` using the template. Say what you tested, and on which hardware.

Keep your fork current with `git fetch upstream && git rebase upstream/main`.

## Good ways to help

* **Hardware validation.** Run PHANTOM on Windows, Linux or an NVIDIA GPU and file a
  [hardware report](https://github.com/Tech-Side-Quest/phantom/issues/new?template=hardware_report.yml).
* **Installation fixes.** Follow the install guide on a clean machine and fix whatever was unclear.
* **Benchmarks.** Add synthetic or openly licensed scenarios, especially Hindi, Hinglish and other languages.
* **Quality and latency** research (leakage, live mode). Measure against a reproducible baseline.

Look for [`good first issue`](https://github.com/Tech-Side-Quest/phantom/labels/good%20first%20issue) and
[`help wanted`](https://github.com/Tech-Side-Quest/phantom/labels/help%20wanted).

## Reporting bugs and hardware issues

Use the issue templates. Include the output of `python scripts/doctor.py`, which removes your user name,
host name and paths. Read it before posting anyway. Do not attach recordings of people who have not agreed.

## Rules this project keeps

* **No fabricated numbers.** Metrics come from files the code wrote. Not measured means "not measured".
* **Hardware changes need evidence.** A PR that touches device handling must include `doctor.py --deep`
  output and a processed video from the hardware it claims to support. CI cannot test GPUs.
* **Local only.** No runtime network calls, no telemetry, no CDN assets. The server binds to 127.0.0.1.
* **Privacy.** Never commit recordings, `data/`, voiceprints, transcripts, `.env` files or tokens. Test
  fixtures must be synthetic or openly licensed.
* **Models.**
  * Never commit weights.
  * New models need an official source at a pinned revision, a SHA-256 in `configs/model_checksums.json`,
    and a verified licence for both the code and the weights.
  * Load checkpoints with `weights_only=True` or safetensors.
* **Vendored code** keeps its licence. Record every change in its `UPSTREAM.md` / `PROVENANCE.md`.
* **Honest labels:** BUFFERED for live output, SYNTHETIC for generated data.
* **Cross-platform code:** `pathlib`, `subprocess` argument lists, no `shell=True`, no hardcoded user paths.
* **Keep the design language** in `frontend/src/styles/tokens.css`.

By contributing you agree that your contribution is licensed under the [MIT licence](LICENSE), and you
agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

More: [Development guide](docs/DEVELOPMENT.md) · [AGENTS.md](AGENTS.md) (also useful for humans).
