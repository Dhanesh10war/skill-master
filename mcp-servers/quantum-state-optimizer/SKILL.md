---
name: quantum-state-optimizer
description: >-
  Formulates and solves coupled binary optimization problems (mutex, exact_k,
  requires, pairwise synergies or conflicts, SAT, Max-Cut, constrained
  allocation) via `optimize_decision_space` (exact HiGHS MILP up to 500
  variables; optional QAOA up to 14). Do not use for qualitative prose
  comparisons, JSON Schema checks, or browser QA.
---

# quantum-state-optimizer

## Fast-Path Selector

- **Architecture, debugging, or product/GTM trade-off** -> `solver="auto"`, `sensitivity_runs=200` (read `references/algebraic-and-sensitivity.md` before summarizing `sensitivity`).
- **Math/logic puzzle (SAT, Max-Cut, coloring)** -> `solver="auto"`, `sensitivity_runs=0` (read `references/algebraic-and-sensitivity.md` for expansion formulas).
- **QAOA requested explicitly (`N <= 14`)** -> `solver="qaoa"` (note: classical simulation, no advantage over MILP).

## Workflow

1. Extract orthogonal binary variables (`0` = Excluded, `1` = Selected) with unique names (`examples/payloads.json` shows minimal shapes).
2. Map constraints literally:
   - *at most one / skipping allowed* -> `{"type": "mutex", "indices": [...]}`
   - *exactly k / must pick one* -> `{"type": "exact_k", "indices": [...], "k": k}`
   - *A depends on B* -> `{"type": "requires", "if_index": a, "then_index": b}`
   - *soft friction / synergy* -> negative / positive `quadratic_interactions` `[i, j, w]`
3. Normalize all weights uniformly into `[-5.0, +5.0]` (server hard cap `[-10.0, +10.0]`, penalty `50.0`).
4. **Preflight validate** before calling MCP:
   ```bash
   python3 scripts/validate_payload.py --input payload.json --json
   ```
   Pass `--normalize --dry-run` to preview rescaling. Fix every error before continuing.
5. Call `optimize_decision_space` with exact types: `variables: [str, ...]`, `linear_weights: [float, ...]` (bare numbers, **never** `[name, w]`), `quadratic_interactions: [[int, int, float], ...]` (integer indices `0..N-1`, **never** names), `hard_constraints: [...]`. On `"status": "error"`, fix the reported `field`/`message` and retry once.
6. **Closed-loop check before replying:**
   - Assert `top_states[0].constraints_satisfied == true`. If `false`, re-check constraints, rescale weights into `[-3.0, +3.0]`, and re-run once; if still infeasible, report violations explicitly alongside the best feasible runner-up.
   - Report winning `selected`/`objective_score`, excluded variables, runner-up deltas from `top_states[1:]`, and (if run) `sensitivity` per `references/algebraic-and-sensitivity.md`.

## Pitfalls (`Never -> Always`)

| Never | Always |
| :--- | :--- |
| Downgrade *"strictly one"* to `mutex` | Use `exact_k` with `k: 1` |
| Add `requires` beside `mutex` on conflicting pairs | Emit `mutex` alone |
| Quote numeric weights (`"1.5"`), use `[name, w]`, or reuse `i == j` | Emit bare finite JSON numbers and integer indices `0..N-1` with `i != j` |
| Label the whole decision `"fragile"` from `sensitivity` | Lead with `firm_variables` (`>= 80%`) and `uncertain_variables` (`< 80%`) |
| Run `sensitivity_runs > 0` on Max-Cut | Leave `sensitivity_runs=0` on puzzles |

## Conditional Pointers

- Read `references/algebraic-and-sensitivity.md` **only** for Weighted Max-Cut/SAT expansion or `sensitivity` synthesis.
- Read `examples/payloads.json` **only** if unsure about `mutex`, `exact_k`, or Max-Cut JSON structure.
