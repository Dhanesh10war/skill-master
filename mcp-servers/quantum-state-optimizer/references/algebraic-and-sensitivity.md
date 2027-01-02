# Algebraic Expansion & Sensitivity Synthesis Reference

Read this file only when formulating **Weighted Max-Cut / SAT puzzles** or synthesizing **`sensitivity` output** from `optimize_decision_space`.

## 1. Algebraic Objective Expansion

Expand before populating `linear_weights` / `quadratic_interactions`, then rescale **all** weights uniformly if any exceeds `[-5.0, +5.0]` (never clip individually):

- **Weighted Max-Cut** — edge `(u, v)` with weight `w` contributes `w * (x_u + x_v - 2 * x_u * x_v)`:
  - add `+w` to `linear_weights[u]`
  - add `+w` to `linear_weights[v]`
  - add `[u, v, -2 * w]` to `quadratic_interactions`
  - sum over all edges first, then rescale uniformly if `max(|w_i|, |w_ij|) > 5.0`.
- **Weighted Boolean / SAT clauses** — expand each clause into `c_0 + sum c_i x_i + sum c_ij x_i x_j`, drop `c_0`, accumulate linear terms per variable and quadratic terms per pair `(i, j)`.
- **Why balance matters:** hard constraint penalty is `50.0`. Keep all objective terms in `[-5.0, +5.0]` so constraint satisfaction strictly dominates objective gains.

## 2. Sensitivity Runs Policy

| Problem Type | `sensitivity_runs` | Notes |
| :--- | :---: | :--- |
| Architecture / Debugging / Product / GTM | `200` | Set optional `sensitivity_time_limit_s` (default `10.0`). |
| Math / Logic Puzzles (SAT, Max-Cut, Coloring) | `0` | On Max-Cut, sensitivity perturbs node and edge terms independently, so results are not meaningful. |

## 3. Synthesizing `sensitivity` Output

When `sensitivity` is present in the tool response:

1. **Lead with the two per-variable lists:**
   - **Firm variables:** `sensitivity.firm_variables` (matched original choice in `>= 80%` of runs).
   - **Uncertain variables:** `sensitivity.uncertain_variables` (matched in `< 80%`; include each variable's `variable_match_rate`).
2. **Never** slap a single overall `"fragile"` label on the entire decision.
3. Report whole-answer `sensitivity.stability` and `most_common_alternative` only as secondary metrics.
4. If `sensitivity.timed_out == true`, state explicitly that figures come from a **partial sample** (`completed_runs` of `requested_runs`).
