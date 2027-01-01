# quantum-state-optimizer

A self-contained AI agent skill (`SKILL.md`) and local `FastMCP` server (`server.py`) that solves coupled binary decision problems across **architecture trade-offs**, **debugging**, **product/GTM strategy**, and **combinatorial math/logic puzzles**.

## Solver Routing & Limits

- **`solver="auto"` (default) and `solver="milp"`:** Always use exact **HiGHS MILP** (`scipy.optimize.milp` with McCormick linearization, `"solver": "milp_exact"`). Supports up to **`500` binary variables** with zero penalty distortion and proven global optimality.
- **`solver="qaoa"`:** Runs **only** when explicitly requested (`"solver": "qaoa"`). Supports up to **`14` binary variables** via a classical NumPy statevector simulation of a `reps=3` QAOA ansatz (optimized with `COBYLA(maxiter=120)`, `CVaR(alpha=0.25)`, and `4096` sampled Born-rule shots, ranked by constraint validity then exact objective score). **QAOA here is a classical simulation with no speed or quality advantage over MILP.**

Every response explicitly names the solver executed (`"milp_exact"` or `"qaoa"`). `qaoa` metadata is included only when QAOA actually runs.

## Sensitivity Analysis (Optional, MILP Only)

- Controlled by `sensitivity_runs` (default **`0`**, range `0..1000`) and `sensitivity_time_limit_s` (default **`10.0`** seconds).
- Per `SKILL.md`, callers pass `sensitivity_runs=200` for **architecture, strategy, and debugging** decisions and leave it at `0` for **math/logic puzzles**.
- Re-solves with HiGHS MILP under seeded independent perturbations of up to `±25%` on each nonzero linear and quadratic weight (hard constraints are never varied).
- Leads output with per-variable **`firm_variables`** (match rate `>= 80%`) and **`uncertain_variables`** (match rate `< 80%`), followed by whole-answer `stability` as a secondary number and `most_common_alternative`. If the time limit cuts runs short, `partial_sample` is `true` and `sample_note` reports how many runs completed.
- **Max-Cut caveat:** Sensitivity analysis on Max-Cut varies node (linear) and edge (quadratic) terms independently rather than underlying graph edge weights, so its results on Max-Cut encodings are not meaningful.

## Directory Structure

```text
quantum-state-optimizer/
├── server.py          # FastMCP server exposing optimize_decision_space
├── SKILL.md           # Agent skill instructions for decomposition & synthesis
├── test_solver.py     # pytest suite covering solvers, invariants, and sensitivity
├── bench/             # Frozen 30-problem solver & 30-problem word benchmark
├── requirements.txt   # Exact pinned runtime & test dependencies
└── README.md          # Setup and MCP registration instructions
```

## Setup & Verification

```bash
cd quantum-state-optimizer
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v
```

## MCP Registration

### JSON Config (`mcp_config.json` / `claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "quantum-state-optimizer": {
      "command": "/home/drago/dev/Skills library/quantum-state-optimizer/.venv/bin/python",
      "args": [
        "/home/drago/dev/Skills library/quantum-state-optimizer/server.py"
      ]
    }
  }
}
```

> Keep the literal `.venv/bin/python` path (do not resolve the symlink to `/usr/bin/python3`), so Python activates the virtual environment's `site-packages`.

### One-Command Registration (Claude Code CLI)

```bash
claude mcp add --transport stdio quantum-state-optimizer -- "/home/drago/dev/Skills library/quantum-state-optimizer/.venv/bin/python" "/home/drago/dev/Skills library/quantum-state-optimizer/server.py"
```

### Skill Registration

Copy or symlink this directory (or `SKILL.md`) into your agent's skills directory (for example, `.agents/skills/quantum-state-optimizer/SKILL.md` or `~/.gemini/config/skills/quantum-state-optimizer/SKILL.md`).

## Tool Reference: `optimize_decision_space`

| Parameter | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `variables` | `list[str]` | `1..500` unique names (`1..14` for `solver="qaoa"`) | Binary decision labels (`0` = Excluded, `1` = Selected) |
| `linear_weights` | `list[float]` | `len == len(variables)`, `[-10.0, 10.0]` | Standalone value of selecting each variable |
| `quadratic_interactions` | `list[[int, int, float]]` | Optional, `idx_a != idx_b`, weight `[-10.0, 10.0]` | Positive = synergy, negative = conflict |
| `hard_constraints` | `list[dict]` | Optional (`mutex`, `exact_k`, `requires`) | Strict rules (native linear constraints in MILP; penalty `50.0` in QAOA) |
| `shots` | `int` | Optional, default `4096` | Born-rule samples when `solver="qaoa"` (unused for MILP) |
| `seed` | `int` | Optional, default `42` | Deterministic seed for QAOA sampling and sensitivity perturbations |
| `solver` | `str` | Optional, default `"auto"` | `"auto"` (always `milp_exact`), `"milp"`, or `"qaoa"` (`N <= 14`) |
| `sensitivity_runs` | `int` | Optional, default `0` (`0..1000`) | Seeded `±25%` MILP sensitivity re-solves (pass `200` for arch/strategy/debug) |
| `sensitivity_time_limit_s` | `float` | Optional, default `10.0` (`> 0`) | Wall-clock time limit in seconds for sensitivity re-solves |

Malformed inputs return a JSON error object with `"status": "error"`, `"error_type": "validation_error"`, `"field"`, `"message"`, and `"details"` so callers can self-correct.
