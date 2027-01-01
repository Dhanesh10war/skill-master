## Summary

- Entry path:
- Kind: `[ ] MCP server` | `[ ] Standalone skill` | `[ ] Shared benchmark` | `[ ] Repo maintenance`
- Problem solved & deterministic backbone:

## Production-Ready Gate Checklist

- [ ] **Deterministic core** — Real solver, parser, verifier, or script handles what LLMs fail on.
- [ ] **Self-correction contract** — Structured JSON errors (`status`, `error_type`, `field`, `message`, `details`).
- [ ] **Automated tests** — Unit & invariant tests pass (`pytest` / `npm test`).
- [ ] **Frozen benchmark (`dev` + `held-out`)** — Held-out set was never inspected for prompt tuning.
- [ ] **Zero-friction packaging** — `pyproject.toml` (`uvx`) or `package.json` (`npx`), no hardcoded local paths.
- [ ] **Explicit limits & honesty** — Bounds, failure modes, model/version, and caveats documented.
- [ ] **Safety surface** — Local/read-only by default, timeouts/bounds enforced, zero secrets in diff.

## Measured Results

| Metric | Value | Notes (model, seed, runtime) |
| :--- | :--- | :--- |
| Tests | | |
| Dev benchmark | | |
| Held-out benchmark | | |
| Latency / limits | | |

## Verification Commands Run

```text
python3 scripts/check_repo.py
```
