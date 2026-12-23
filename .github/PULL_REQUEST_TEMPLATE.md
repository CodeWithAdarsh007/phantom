## What does this change?

<!-- One or two sentences. Link the issue: Fixes #123 -->

## How was it tested?

- [ ] `pytest tests/unit -q` passes
- [ ] Model / integration tests run (`pytest -q -rs`), or not relevant
- [ ] `cd frontend && npm run build` passes, or no frontend change

**Hardware this was tested on** (OS, CPU/GPU, backend). Hardware-related changes need `python scripts/doctor.py --deep` output and a real processed clip:

```
```

## Checklist

- [ ] No recordings, personal data, tokens, `.env` files or model weights in the diff
- [ ] Numbers in docs/UI come from real measurements; untested things are labelled untested
- [ ] Docs updated (README tables, `docs/HARDWARE_COMPATIBILITY.md`, `CHANGELOG.md`) where relevant
- [ ] Any new model or dependency has a verified licence and is recorded in `THIRD_PARTY_NOTICES.md`
