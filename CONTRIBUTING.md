# Contributing to Skill Master

Skill Master accepts **production-ready entries only**. Every skill or MCP server must pass the gate below before merging.

## 1. The Production-Ready Gate

1. **Deterministic core**
   - Include real executable logic (solver, static analyzer, validator, parser, verifier, or runtime check) for the part LLMs get wrong.
   - Pure prompt wrappers without measurable improvement over a bare model are out of scope.
2. **Self-correction contract**
   - Validate all inputs explicitly.
   - Return structured JSON errors containing `status`, `error_type`, `field`, `message`, and `details` so callers can fix malformed calls cleanly.
3. **Frozen benchmark + automated tests**
   - Include unit and invariant tests under `tests/` (or `test_*.py`).
   - Freeze a reproducible `bench/` directory with separate `dev` and `held-out` sets.
   - **Never edit `held-out` or tune `SKILL.md` by inspecting held-out failures.**
   - Run evaluation models statelessly with zero tools and zero repo access when measuring `SKILL.md` encoding quality.
4. **Zero-friction packaging**
   - Python MCPs ship a `pyproject.toml` installable via `uvx`; Node/TS MCPs ship a `package.json` runnable via `npx`.
   - Keep heavy optional engines (e.g., simulators, GPU libs) in optional dependency extras.
   - Never hardcode absolute local paths, machine usernames, or manual `.venv` paths in docs or configs.
5. **Explicit limits & honesty**
   - Document hard bounds (input sizes, runtimes, timeouts), unsupported cases, and exact model names/versions used for evaluation.
   - Report real measured numbers, including caveats and negative results. Do not redefine targets after measurement.
6. **Safety surface**
   - Default to local and read-only operations.
   - Enforce explicit bounds and wall-clock timeouts.
   - Read credentials strictly from environment variables; never commit, log, or echo tokens.

## 2. Directory Conventions

- MCP servers: `mcp-servers/<slug>/`
  - Required: `README.md`, `SKILL.md`, `pyproject.toml` (or `package.json`), `tests/` (or `test_*.py`), and `bench/`.
- Standalone skills: `skills/<category>/<slug>/`
  - Required: `README.md`, `SKILL.md`, deterministic scripts, `tests/` (or `test_*.py`), and `bench/`.
- `SKILL.md` must begin with YAML frontmatter containing non-empty `name` and `description`.

Start from [templates/mcp-template](templates/mcp-template) or [templates/skill-template](templates/skill-template).

## 3. Before Opening a PR

1. Run `python3 scripts/check_repo.py` and confirm it exits `0`.
2. Run your entry's full test suite (`pytest` / `npm test`) and report the exact output.
3. Fill out the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
4. Confirm no `.env` files, API keys, or local absolute paths are present in your diff.
