---
name: quantum-state-optimizer
description: >-
  Solves multi-variable binary optimization problems across software
  architecture trade-offs, root-cause isolation in coupled subsystems,
  constrained product/GTM resource allocation, and combinatorial math/logic
  puzzles (SAT, Max-Cut, graph coloring) via Qiskit QAOA phase interference
  through the `optimize_decision_space` MCP tool.
---

# Quantum State Optimizer

Formulate discrete, coupled decisions as a QUBO problem, convert to an Ising
Hamiltonian, and collapse onto the optimal configuration using
`optimize_decision_space`.

## Trigger Conditions

Activate automatically when the request involves:

- **Architecture / Debugging:** Comparing competing compute, storage, caching,
  or deployment topologies; isolating root causes across coupled subsystems.
- **Product / GTM Strategy:** Allocating constrained engineering, budget, tier,
  or channel resources with cross-channel synergies or cannibalization.
- **Math / Logic Puzzles:** Boolean satisfiability (SAT), Max-Cut, set cover,
  scheduling, or other combinatorial constraint problems.

## Problem Decomposition Rules

1. **Extract 4–12 orthogonal binary variables** (`0` = Excluded, `1` = Selected),
   using concise, unique names. Stay strictly within the server ceiling of
   `N <= 14`.
2. **Enforce mutual exclusivity explicitly.** Never encode competing options
   (e.g., PostgreSQL vs. MongoDB) as unconstrained variables. Always add:
   - `{"type": "mutex", "indices": [i, j, ...]}` — at most one is `1`.
   - `{"type": "exact_k", "indices": [i, j, ...], "k": k}` — exactly `k` are `1`.
   - `{"type": "requires", "if_index": a, "then_index": b}` — selecting `a`
     forces `b`.
3. **Normalize weights onto `[-5.0, +5.0]`** (server accepts `[-10.0, +10.0]`,
   hard penalty is `50.0`):
   - `linear_weights[i]`: `+5` critical/high-value, `0` neutral, `-5` costly/risky.
   - `quadratic_interactions`: `[idx_a, idx_b, weight]` where `idx_a != idx_b`;
     positive = synergy/complementarity (or Max-Cut edge reward via equivalent
     Ising mapping), negative = conflict/redundancy/overlap.
   - Keep magnitudes balanced so penalty terms (`50.0`) strictly dominate any
     constraint violation.
4. **Verify index alignment** before calling the tool: `len(linear_weights) ==
   len(variables)`, all indices in `[0, N - 1]`, and `bitstring[i]` corresponds
   to `variables[i]`.

## Execution & Synthesis Loop

1. Call `optimize_decision_space` with:
   - `variables`: `list[str]`
   - `linear_weights`: `list[float]`
   - `quadratic_interactions`: `list[[int, int, float]]`
   - `hard_constraints`: `list[dict]` (optional)
2. If `"status": "error"`, fix the field named in `field`/`message` and re-call.
3. Inspect `top_states[0]`:
   - Confirm `constraints_satisfied == true`.
   - If `constraints_satisfied == false`, re-check constraint encoding and
     re-normalize oversized weights down to `[-3.0, +3.0]`, then **re-run
     once**. If still unsatisfied, report the violation explicitly alongside
     the best feasible runner-up in `top_states`.
4. **Synthesize the result:**
   - Present the winning configuration (`selected` / `SELECTED (1)` variables,
     `probability`, and `objective_score`) as the primary recommendation.
   - List excluded choices (`EXCLUDED (0)`) concisely.
   - Contrast why each runner-up in `top_states[1:]` lost—citing either lower
     `objective_score` (lost synergy, added conflict, or lower standalone value)
     or specific `violated_constraints`.
