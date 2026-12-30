# quantum-state-optimizer

A self-contained AI agent skill (`SKILL.md`) and local `FastMCP` server (`server.py`) that solves coupled binary decision problems across **architecture trade-offs**, **product/GTM strategy**, and **combinatorial math/logic puzzles** using Qiskit QAOA phase interference.

## How It Works

1. **QUBO Formulation** — Maximizing standalone values (`linear_weights`) and pairwise interactions (`quadratic_interactions`) becomes minimizing $E(x) = x^\top Q x + c$ with $Q_{ii} = -w_i$ and $Q_{ij} = -J_{ij}$ ($i < j$).
2. **Algebraic Hard Constraints (`P = 50.0`)** — Enforced without extra ancilla qubits:
   - `mutex`: $\sum_{i<j \in S} x_i x_j$ (zero iff at most one variable is `1`)
   - `exact_k`: $(\sum_{i \in S} x_i - k)^2$ (zero iff exactly `k` variables are `1`)
   - `requires`: $x_a (1 - x_b)$ (zero unless `a = 1` and `b = 0`)
3. **Ising Mapping** — Substitutes $x_i = \frac{1 - z_i}{2}$ ($z_i \in \{+1, -1\}$) to construct a Qiskit `SparsePauliOp` Hamiltonian in little-endian qubit order.
4. **QAOA Optimization** — Optimizes a `reps=3` QAOA circuit (`qiskit.circuit.library.qaoa_ansatz`, the non-deprecated Qiskit 2.x factory for `QAOAAnsatz`) on `AerSimulator` via `COBYLA(maxiter=120)` with deterministic seed control, adiabatic ramp initialization ($\gamma > 0, \beta < 0$), Hamiltonian max-coefficient scaling, and a CVaR tail objective ($\alpha = 0.25$, Barkoutsos et al., *Quantum* 4, 256, 2020) so heavy `50.0` constraint penalties do not flatten the feasible-subspace objective landscape.
5. **Quantum Sampling** — Runs `4096` measurement shots and returns the top 3 collapsed states (bitstrings in variable order `x_0...x_{N-1}`, Qiskit little-endian bitstrings, probabilities, exact classical objective scores, constraint satisfaction checks, and `SELECTED (1)` / `EXCLUDED (0)` mappings).

## Directory Structure

```text
quantum-state-optimizer/
├── server.py          # FastMCP server exposing optimize_decision_space
├── SKILL.md           # Agent skill instructions for decomposition & synthesis
├── test_solver.py     # pytest suite covering all 3 domains + math invariants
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

### One-Command Registration (Claude Code CLI)

```bash
claude mcp add --transport stdio quantum-state-optimizer -- "/home/drago/dev/Skills library/quantum-state-optimizer/.venv/bin/python" "/home/drago/dev/Skills library/quantum-state-optimizer/server.py"
```

### Skill Registration

Copy or symlink this directory (or `SKILL.md`) into your agent's skills directory (for example, `.agents/skills/quantum-state-optimizer/SKILL.md` or `~/.gemini/config/skills/quantum-state-optimizer/SKILL.md`).

## Tool Reference: `optimize_decision_space`

| Parameter | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `variables` | `list[str]` | `1..14` unique names | Binary decision labels (`0` = Excluded, `1` = Selected) |
| `linear_weights` | `list[float]` | `len == len(variables)`, `[-10.0, 10.0]` | Standalone value of selecting each variable |
| `quadratic_interactions` | `list[[int, int, float]]` | Optional, `idx_a != idx_b`, weight `[-10.0, 10.0]` | Positive = synergy, negative = conflict |
| `hard_constraints` | `list[dict]` | Optional (`mutex`, `exact_k`, `requires`) | Strictly penalized rules (`weight = 50.0`) |
| `shots` | `int` | Optional, default `4096` | Measurement shots on the optimized QAOA circuit |
| `seed` | `int` | Optional, default `42` | Deterministic seed for optimizer init & simulator |

Malformed inputs return a JSON error object with `"status": "error"`, `"error_type": "validation_error"`, `"field"`, `"message"`, and `"details"` so callers can self-correct.
