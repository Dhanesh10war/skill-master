# quantum-state-optimizer

An AI agent skill (`SKILL.md`) and local `FastMCP` server (`server.py`) that solves coupled binary decision problems across **architecture trade-offs**, **debugging**, **product/GTM strategy**, and **combinatorial math/logic puzzles** using exact **HiGHS MILP** by default (plus an optional classical QAOA simulation).

## Solver Routing & Limits

- **`solver="auto"` (default) and `solver="milp"`:** Always use exact **HiGHS MILP** (`scipy.optimize.milp` with McCormick linearization, `"solver": "milp_exact"`). Supports up to **`500` binary variables** with zero penalty distortion and proven global optimality.
- **`solver="qaoa"`:** Runs **only** when explicitly requested and the optional `[qaoa]` extra is installed. Supports up to **`14` binary variables** via a classical NumPy statevector simulation of a `reps=3` QAOA ansatz (`COBYLA(maxiter=120)`, `CVaR(alpha=0.25)`, `4096` Born-rule shots, ranked by constraint validity then exact objective score). **QAOA here is a classical simulation with no speed or quality advantage over MILP.**

Every response explicitly names the solver executed (`"milp_exact"` or `"qaoa"`). `qaoa` metadata is included only when QAOA actually runs.

## Benchmark Summary

Frozen benchmark under [`bench/`](bench/) (`30` solver problems `N=6..150`, `30` word problems split `20` dev / `10` held-out; never modified after freeze):

| Metric | Baseline (`v1` QAOA) | Current (`milp_exact` default) | Notes |
| :--- | :--- | :--- | :--- |
| Solver capacity | `14` vars (`12/30` solved) | `150` solved (`30/30`), `500` cap | `qaoa` remains capped at `14` |
| Exact optima | `4/12` (`33.3%`) | `30/30` (`100%`) | `0` constraint violations in both |
| Optimality gap (med / mean / max) | `9.20%` / `16.98%` / `47.51%` | `0.00%` / `0.00%` / `0.00%` | Independently re-scored |
| Median solve time at `N=14` | `2,387.794 ms` | **`12.223 ms`** (`195.4x` faster) | Pure vectorized `qaoa` alone: `776.798 ms` (`3.07x`) |
| Encoding accuracy — Dev (`gemini-3.5-flash-lite`) | `53/60` (`88.33%`) | `59/60` (`98.33%`) | Stateless, zero-tool REST eval (`3` runs/problem) |
| Encoding accuracy — Held-out (`gemini-3.5-flash-lite`) | `27/30` (`90.00%`) | `29/30` (`96.67%`) | Never inspected for `SKILL.md` edits |
| Encoding accuracy — Overall / majority | `80/90` (`88.89%`), `27/30` | `88/90` (`97.78%`), `30/30` | See variance note below |

**Honest caveats:**
- Speed and capacity gains come from switching the default solver to exact HiGHS MILP, not from QAOA.
- On the Round 3 encoding run, held-out `w30` rose from `0/3` to `2/3` after a dev-only reminder to emit bare JSON numbers (`w06`), so part of the held-out gain is plausibly sampling variance.
- Sensitivity analysis on Max-Cut varies node (linear) and edge (quadratic) terms independently rather than graph edge weights, so its output on Max-Cut encodings is not meaningful.

## Sensitivity Analysis (Optional, MILP Only)

- Controlled by `sensitivity_runs` (default **`0`**, range `0..1000`) and `sensitivity_time_limit_s` (default **`10.0`** seconds).
- Per `SKILL.md`, callers pass `sensitivity_runs=200` for **architecture, strategy, and debugging** decisions and leave it at `0` for **math/logic puzzles**.
- Re-solves with HiGHS MILP under seeded independent perturbations of up to `±25%` on each nonzero linear and quadratic weight (hard constraints are never varied).
- Leads output with per-variable **`firm_variables`** (match rate `>= 80%`) and **`uncertain_variables`** (match rate `< 80%`), followed by whole-answer `stability` and `most_common_alternative`. If the time limit cuts runs short, `partial_sample` is `true` and `sample_note` reports how many runs completed.

## Directory Structure

```text
quantum-state-optimizer/
├── server.py          # FastMCP server exposing optimize_decision_space
├── SKILL.md           # Lean routing & operational workflow (progressive disclosure)
├── scripts/
│   └── validate_payload.py  # Zero-dep preflight validator (--normalize, --dry-run, --json)
├── references/
│   └── algebraic-and-sensitivity.md  # Max-Cut/SAT expansion & sensitivity synthesis
├── examples/
│   └── payloads.json  # Golden mutex, exact_k, and Max-Cut JSON payloads
├── tests/
│   └── test_validate_payload.py  # Zero-dep validator unit tests
├── test_solver.py     # pytest suite (24 tests; QAOA tests auto-skip without [qaoa])
├── bench/             # Frozen 30-problem solver & 30-problem word benchmark
├── pyproject.toml     # Standard package metadata with optional [qaoa] extra
├── requirements.txt   # Exact pinned versions from the benchmark environment
├── LICENSE            # MIT License
└── README.md
```

## Installation & MCP Registration

### Recommended: `uvx` (zero manual venv)

Base install (exact HiGHS MILP only — no Qiskit download):

```json
{
  "mcpServers": {
    "quantum-state-optimizer": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Dhanesh10war/skill-master#subdirectory=mcp-servers/quantum-state-optimizer",
        "quantum-state-optimizer"
      ]
    }
  }
}
```

With optional simulated QAOA (`[qaoa]` extra):

```json
{
  "mcpServers": {
    "quantum-state-optimizer": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Dhanesh10war/skill-master#subdirectory=mcp-servers/quantum-state-optimizer",
        "--with",
        "qiskit>=2.1.0,<3.0.0",
        "--with",
        "qiskit-aer>=0.17.0,<1.0.0",
        "quantum-state-optimizer"
      ]
    }
  }
}
```

### Local Development & Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[qaoa,dev]"   # or -e ".[dev]" for MILP only
.venv/bin/pytest -v
.venv/bin/python bench/run.py
```

For local stdio registration, replace `<PATH_TO_REPO>` with your clone path (keep the literal `.venv/bin/python` symlink path rather than resolving to `/usr/bin/python3`):

```bash
claude mcp add --transport stdio quantum-state-optimizer -- "<PATH_TO_REPO>/.venv/bin/python" "<PATH_TO_REPO>/server.py"
```

### Skill Registration

Copy or symlink `SKILL.md` into your agent's skills directory (for example, `.agents/skills/quantum-state-optimizer/SKILL.md`).

## Tool Reference: `optimize_decision_space`

| Parameter | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `variables` | `list[str]` | `1..500` unique names (`1..14` for `solver="qaoa"`) | Binary decision labels (`0` = Excluded, `1` = Selected) |
| `linear_weights` | `list[float]` | `len == len(variables)`, `[-10.0, 10.0]` | Standalone value of selecting each variable |
| `quadratic_interactions` | `list[[int, int, float]]` | Optional, `idx_a != idx_b`, weight `[-10.0, 10.0]` | Positive = synergy, negative = conflict |
| `hard_constraints` | `list[dict]` | Optional (`mutex`, `exact_k`, `requires`) | Strict rules (native linear constraints in MILP; penalty `50.0` in QAOA) |
| `shots` | `int` | Optional, default `4096` | Born-rule samples when `solver="qaoa"` (unused for MILP) |
| `seed` | `int` | Optional, default `42` | Deterministic seed for QAOA sampling and sensitivity perturbations |
| `solver` | `str` | Optional, default `"auto"` | `"auto"` (always `milp_exact`), `"milp"`, or `"qaoa"` (`N <= 14`, requires `[qaoa]`) |
| `sensitivity_runs` | `int` | Optional, default `0` (`0..1000`) | Seeded `±25%` MILP sensitivity re-solves (pass `200` for arch/strategy/debug) |
| `sensitivity_time_limit_s` | `float` | Optional, default `10.0` (`> 0`) | Wall-clock time limit in seconds for sensitivity re-solves |

Malformed inputs (and missing `[qaoa]` extras) return a JSON error object with `"status": "error"`, `"error_type": "validation_error"`, `"field"`, `"message"`, and `"details"` so callers can self-correct.

## License

Licensed under the [MIT License](LICENSE).
