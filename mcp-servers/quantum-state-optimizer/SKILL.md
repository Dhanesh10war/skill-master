---
name: quantum-state-optimizer
description: >-
  Solves multi-variable binary optimization problems across software
  architecture trade-offs, root-cause isolation in coupled subsystems,
  constrained product/GTM resource allocation, and combinatorial math/logic
  puzzles (SAT, Max-Cut, graph coloring) through the `optimize_decision_space`
  MCP tool (exact HiGHS MILP by default up to 500 variables; optional classical
  QAOA simulation up to 14 variables).
---

# Quantum State Optimizer

Formulate discrete, coupled decisions as binary variables with linear values,
pairwise interactions, and hard constraints, and solve them with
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

1. **Extract orthogonal binary variables** (`0` = Excluded, `1` = Selected)
   using concise, unique names. `solver="auto"` (default) always uses exact
   HiGHS MILP (`milp_exact`, up to `500` variables). `solver="qaoa"` runs only
   when explicitly requested (up to `14` variables) and is a classical
   simulation with no advantage over MILP.
2. **Map hard constraints literally — never swap `mutex`, `exact_k`, or `requires`:**
   - *"at most one" / "cannot both" / "no two adjacent" (skipping all allowed)*
     → `{"type": "mutex", "indices": [i, j, ...]}` **alone**. Do NOT also add
     `requires` between conflicting/adjacent variables.
   - *"strictly/exactly k" / "must pick one" / "pin X to 1" (skipping forbidden)*
     → `{"type": "exact_k", "indices": [i, j, ...], "k": k}` (never downgrade
     *"strictly one"* to `mutex`).
   - *"A depends on / only works with / requires B"*
     → `{"type": "requires", "if_index": a, "then_index": b}` (`a != b`; never
     reverse direction and never emit `if_index == then_index`).
   - Express soft penalties (*"contradicts"*, *"friction"*, *"cannibalizes"*)
     as negative `quadratic_interactions`, NOT hard `mutex` constraints.
3. **Normalize weights onto `[-5.0, +5.0]`** (server accepts `[-10.0, +10.0]`,
   hard penalty is `50.0`):
   - `linear_weights[i]`: `+5` critical/high-value, `0` neutral, `-5` costly/risky.
   - `quadratic_interactions`: `[idx_a, idx_b, weight]` where `idx_a != idx_b`;
     positive = synergy/complementarity, negative = conflict/redundancy/overlap.
   - **Expand algebraic objectives explicitly** before populating arrays:
     - *Weighted Max-Cut* edge `(u, v)` of weight `w`: add `+w` to
       `linear_weights[u]`, add `+w` to `linear_weights[v]`, and add
       `[u, v, -2 * w]` to `quadratic_interactions` (sum over all edges, then
       rescale *all* entries uniformly if any exceeds `[-5, +5]`).
     - *Weighted Boolean/SAT clauses*: expand each clause into `c_0 + sum c_i x_i
       + sum c_ij x_i x_j`, drop constants, sum coefficients per variable into
       `linear_weights` and per pair into `quadratic_interactions`.
   - Keep magnitudes balanced so penalty terms (`50.0`) strictly dominate any
     constraint violation.
4. **Verify types, index alignment, and rule consistency** before calling the tool:
   emit bare JSON numbers for all weights (e.g., `1.5`, never quoted strings
   like `"1.5"`), `len(linear_weights) == len(variables)`, all indices in
   `[0, N - 1]`, no contradictory `mutex`+`requires` on the same pair, no
   `if_index == then_index`, and `bitstring[i]` corresponds to `variables[i]`.

## Execution & Synthesis Loop

1. Call `optimize_decision_space` with:
   - `variables`: `list[str]`
   - `linear_weights`: `list[float]`
   - `quadratic_interactions`: `list[[int, int, float]]`
   - `hard_constraints`: `list[dict]` (optional)
   - `sensitivity_runs`: pass `200` for **architecture, strategy, and
     debugging** decisions; leave at default `0` for **math/logic puzzles**.
     *(On Max-Cut, sensitivity varies node and edge terms independently, so its
     results there are not meaningful.)*
   - `sensitivity_time_limit_s`: optional wall-clock cap in seconds (default
     `10.0`).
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
   - When `sensitivity` is present, **lead with the two per-variable lists**:
     - **Firm variables** (`sensitivity.firm_variables`, matched the original
       choice in `>= 80%` of runs).
     - **Uncertain variables** (`sensitivity.uncertain_variables`, matched in
       `< 80%` of runs, include each variable's `variable_match_rate`).
     Do **not** apply an overall "fragile" label to the whole decision. Report
     whole-answer `sensitivity.stability` (and `most_common_alternative`) only
     as a secondary number. If `sensitivity.timed_out == true`, explicitly state
     that the figures are based on a **partial sample** (`completed_runs` of
     `requested_runs`).
