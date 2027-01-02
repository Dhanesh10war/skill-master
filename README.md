# Skill Master

Production-ready AI agent skills, MCP servers, and reproducible benchmarks.

**One rule:** every published entry ships with proof — a deterministic tool or script where LLMs fail, structured validation errors, automated tests, and a frozen benchmark (`dev` + `held-out`) with explicit limits and caveats. No copied prompt dumps, no beginner stubs, no hype.

## Production-Ready Gate

Nothing merges into `skills/` or `mcp-servers/` unless it passes all six checks defined in [CONTRIBUTING.md](CONTRIBUTING.md):

1. **Deterministic core** — Real solver, parser, verifier, or runtime script behind the skill where frontier LLMs fail on their own.
2. **Self-correction contract** — Strict input validation returning machine-readable JSON errors (`field`, `message`, `details`).
3. **Frozen benchmark + tests** — Unit/invariant tests in CI plus separate `dev` and `held-out` eval sets (never tuned on `held-out`).
4. **Zero-friction packaging** — `pyproject.toml` (`uvx`) or `package.json` (`npx`), optional extras for heavy dependencies, zero hardcoded local paths, and no committed secrets.
5. **Explicit limits & honesty** — Documented bounds, failure modes, model/version used for evals, and negative results where applicable.
6. **Safety surface** — Local/read-only by default, explicit resource caps (input bounds and timeouts), and pinned dependency ranges.

## Catalog

| Entry | Kind | Deterministic Backbone | Status | Proof |
| :--- | :--- | :--- | :--- | :--- |
| [`quantum-state-optimizer`](mcp-servers/quantum-state-optimizer) | MCP + Skill | Exact HiGHS MILP (`N <= 500`) + sensitivity analysis (opt-in simulated QAOA, `N <= 14`) | Published | `30/30` exact solver bench (`12.223 ms` at `N=14`, `195.4x` vs v1), `24` tests, `98.33%` dev / `96.67%` held-out (`gemini-3.5-flash-lite`) |
| [`shipgage`](skills/qa/shipgage) | Skill + npm MCP (`shipgage@1.0.0`) | Playwright A11y crawler + `2/2` deterministic replay gate + read-only fix diffs | Published | `6/6` contract tests; local fixture bench `5/7` default, `6/7` with `QAFORGE_FF_ENGINE_V2=true` (`0` FPs; dead-end CTA caveat documented) |
| [`schema-portability-compiler`](mcp-servers/schema-portability-compiler) | MCP + Skill | JSON Schema Draft 2020-12 / Draft-07 compiler + `Draft202012Validator`-verified witness generator (OpenAI strict, Anthropic, Gemini, MCP) | Published | `20/20` unit/invariant/CLI tests (PR #3 CI green: `repo-gate`, `entry-tests`, `node-entry-tests`), `12/12` schema bench (`31` witnesses, `0` invalid, `2.413 ms` median), pre-build baseline `dev`: `flash_lite 64.1%`, `flash 71.8%`, `pro 87.2%` (`held-out` frozen/unrun) |

*Entries appear in `mcp-servers/` and `skills/` only after passing packaging, CI, and the Production-Ready Gate.*

## Repository Layout

```text
skill-master/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md   # Gate checklist for every submission
│   └── workflows/ci.yml           # Hygiene checks + auto-discovery test runner
├── scripts/
│   └── check_repo.py              # Enforces frontmatter, path hygiene, and entry layout
├── templates/
│   ├── mcp-template/              # Starter for production MCP servers (uvx-ready)
│   └── skill-template/            # Starter for standalone deterministic skills
├── CONTRIBUTING.md                # Production-Ready Gate & benchmark discipline
├── SECURITY.md                    # Secret handling, resource caps, vulnerability reporting
├── LICENSE                        # MIT License
└── README.md
```

As entries graduate into the repo, they live in:

- `mcp-servers/<name>/` — Installable MCP servers with `SKILL.md`, `README.md`, `pyproject.toml` (or `package.json`), `tests/`, and `bench/`
- `skills/<category>/<name>/` — Standalone deterministic skills with `SKILL.md`, `README.md`, scripts, tests, and `bench/`
- `benchmarks/<name>/` — Shared, frozen evaluation harnesses and graders

## Automated Repository Checks

Run the same gate check that executes in CI:

```bash
python3 scripts/check_repo.py
```

## Contributing & Security

- Review the full submission bar in [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.
- Read [SECURITY.md](SECURITY.md) for secret hygiene, permission defaults, and reporting security issues.
- Licensed under the [MIT License](LICENSE).
