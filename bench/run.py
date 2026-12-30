"""Benchmark runner for quantum-state-optimizer (solver + encoding accuracy).

Measures:
- Capacity (max solved N, solved count across 30 problems from N=6..150)
- Median solve time at N=14 (3 repeats per N=14 problem for low variance)
- Optimality gap (%) against verified exact optima (independently re-scored)
- Constraint violations (independently checked against problem definitions)
- Encoding accuracy across 30 natural-language word problems (using encodings
  generated in fresh isolated model contexts seeing only SKILL.md, schema, prompt)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

import server  # noqa: E402


def independent_check_constraints(
    bits: list[int],
    constraints: list[dict[str, Any]],
) -> list[str]:
    """Independently verify hard constraint satisfaction without trusting solver output."""
    violations: list[str] = []
    for idx, rule in enumerate(constraints):
        c_type = rule["type"]
        if c_type == "mutex":
            active = sum(bits[i] for i in rule["indices"])
            if active > 1:
                violations.append(f"mutex[{idx}]: {active} active > 1")
        elif c_type == "exact_k":
            active = sum(bits[i] for i in rule["indices"])
            if active != rule["k"]:
                violations.append(f"exact_k[{idx}]: {active} active != {rule['k']}")
        elif c_type == "requires":
            if bits[rule["if_index"]] == 1 and bits[rule["then_index"]] == 0:
                violations.append(
                    f"requires[{idx}]: {rule['if_index']}=1 but {rule['then_index']}=0"
                )
    return violations


def independent_objective(
    bits: list[int],
    linear_weights: list[float],
    quadratic_interactions: list[list[float]],
) -> float:
    """Compute exact classical objective f(x) = sum w_i x_i + sum J_ij x_i x_j."""
    score = sum(float(linear_weights[i]) * bits[i] for i in range(len(bits)))
    for a, b, w in quadratic_interactions:
        score += float(w) * bits[int(a)] * bits[int(b)]
    return float(score)


def run_solver_benchmark(
    problems_path: Path,
    n14_repeats: int = 3,
) -> dict[str, Any]:
    """Run all 30 solver problems and summarize capacity, speed, gap, violations."""
    problems = json.loads(problems_path.read_text())
    results: list[dict[str, Any]] = []
    n14_medians: list[float] = []

    for prob in problems:
        n = prob["num_variables"]
        repeats = n14_repeats if n == 14 else 1
        quad = [tuple(x) for x in prob["quadratic_interactions"]]

        times_ms: list[float] = []
        last_resp: dict[str, Any] = {}
        for _ in range(repeats):
            t0 = time.perf_counter()
            resp = server.optimize_decision_space(
                variables=prob["variables"],
                linear_weights=prob["linear_weights"],
                quadratic_interactions=quad,
                hard_constraints=prob["hard_constraints"],
                seed=42,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            last_resp = resp

        med_ms = float(statistics.median(times_ms))
        if last_resp.get("status") != "ok":
            results.append(
                {
                    "id": prob["id"],
                    "num_variables": n,
                    "domain": prob["domain"],
                    "status": "error",
                    "error_type": last_resp.get("error_type"),
                    "error_message": last_resp.get("message"),
                    "solve_time_ms": round(med_ms, 3),
                    "solver_used": last_resp.get("solver", "none"),
                    "optimality_gap_pct": None,
                    "constraint_violations": None,
                }
            )
            continue

        top = last_resp["top_states"][0]
        bits = [int(ch) for ch in top["bitstring"]]
        ind_violations = independent_check_constraints(bits, prob["hard_constraints"])
        ind_score = independent_objective(
            bits, prob["linear_weights"], prob["quadratic_interactions"]
        )
        opt_score = float(prob["verified_optimal_score"])
        denom = max(abs(opt_score), 1.0)
        gap_pct = max(0.0, 100.0 * (opt_score - ind_score) / denom) if not ind_violations else None

        solver_used = last_resp.get("solver")
        if not solver_used:
            solver_used = "qaoa" if "qaoa" in last_resp else "unknown"

        if n == 14:
            n14_medians.append(med_ms)

        results.append(
            {
                "id": prob["id"],
                "num_variables": n,
                "domain": prob["domain"],
                "status": "ok",
                "solve_time_ms": round(med_ms, 3),
                "all_times_ms": [round(t, 3) for t in times_ms],
                "solver_used": solver_used,
                "returned_score": round(ind_score, 6),
                "verified_optimal_score": opt_score,
                "is_exact_optimum": (not ind_violations) and abs(opt_score - ind_score) <= 1e-5,
                "optimality_gap_pct": round(gap_pct, 4) if gap_pct is not None else None,
                "constraint_violations": len(ind_violations),
                "violation_details": ind_violations,
                "top_probability": top.get("probability"),
            }
        )

    solved = [r for r in results if r["status"] == "ok"]
    feasible = [r for r in solved if r["constraint_violations"] == 0]
    gaps = [r["optimality_gap_pct"] for r in feasible if r["optimality_gap_pct"] is not None]
    n14_times_all = [r["solve_time_ms"] for r in solved if r["num_variables"] == 14]

    summary = {
        "scored_response_field": "top_states[0]",
        "total_problems": len(results),
        "solved_count": len(solved),
        "unsolved_count": len(results) - len(solved),
        "capacity_max_solved": max((r["num_variables"] for r in solved), default=0),
        "median_time_n14_ms": round(float(statistics.median(n14_times_all)), 3)
        if n14_times_all
        else None,
        "median_time_all_solved_ms": round(
            float(statistics.median([r["solve_time_ms"] for r in solved])), 3
        )
        if solved
        else None,
        "constraint_violation_problems": sum(
            1 for r in solved if r["constraint_violations"] > 0
        ),
        "exact_optima_count": sum(1 for r in feasible if r["is_exact_optimum"]),
        "median_optimality_gap_pct": round(float(statistics.median(gaps)), 4) if gaps else None,
        "mean_optimality_gap_pct": round(float(statistics.mean(gaps)), 4) if gaps else None,
        "max_optimality_gap_pct": round(float(max(gaps)), 4) if gaps else None,
        "solvers_used": sorted({r["solver_used"] for r in solved}),
    }
    return {"summary": summary, "problems": results}


def _tokenize_name(name: str) -> list[str]:
    """Split variable name on underscores, dashes, spaces, and camelCase."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"[^a-zA-Z0-9]+", " ", spaced)
    return [tok.lower() for tok in spaced.split() if tok]


def _alias_score(var_name: str, concept: dict[str, Any]) -> int:
    """Return match strength (>0 if var_name matches concept, 0 otherwise)."""
    raw_low = re.sub(r"[^a-z0-9]+", "", var_name.lower())
    tokens = set(_tokenize_name(var_name))
    best = 0
    for alias in concept["aliases"]:
        al_low = alias.lower()
        al_norm = re.sub(r"[^a-z0-9]+", "", al_low)
        al_tokens = set(_tokenize_name(alias))
        if raw_low == al_norm:
            best = max(best, 100)
        elif al_tokens and al_tokens.issubset(tokens):
            best = max(best, 60 + 10 * len(al_tokens))
        elif len(al_norm) >= 3 and al_norm in raw_low:
            best = max(best, 40)
        elif al_low.startswith("_") and var_name.lower().endswith(al_low):
            best = max(best, 50)
    return best


def match_variables_bijection(
    encoded_vars: list[str],
    concepts: list[dict[str, Any]],
) -> dict[str, int] | None:
    """Find highest-score 1-to-1 bijection {concept_id: encoded_var_index}."""
    n = len(concepts)
    if len(encoded_vars) != n:
        return None
    scores = [
        [_alias_score(encoded_vars[j], concepts[i]) for j in range(n)]
        for i in range(n)
    ]
    # N <= 8 in word problems, so exact max-weight bipartite matching is instant.
    best_total = -1
    best_perm: tuple[int, ...] | None = None
    for perm in itertools.permutations(range(n)):
        valid = True
        total = 0
        for i, j in enumerate(perm):
            if scores[i][j] <= 0:
                valid = False
                break
            total += scores[i][j]
        if valid and total > best_total:
            best_total = total
            best_perm = perm

    if best_perm is None:
        return None
    return {concepts[i]["id"]: best_perm[i] for i in range(n)}


def _validate_encoding_structure(enc: Any) -> list[str]:
    """Validate JSON structure and server bounds for a candidate tool call payload."""
    errs: list[str] = []
    if not isinstance(enc, dict):
        return ["encoding is not a JSON object"]
    for req in ("variables", "linear_weights"):
        if req not in enc:
            errs.append(f"missing required key '{req}'")
    if errs:
        return errs
    try:
        server._validate_inputs(
            variables=enc.get("variables"),
            linear_weights=enc.get("linear_weights"),
            quadratic_interactions=enc.get("quadratic_interactions", []),
            hard_constraints=enc.get("hard_constraints", []),
            shots=4096,
            seed=42,
        )
    except server.InputValidationError as exc:
        errs.append(f"validation_error ({exc.field}): {exc.message}")
    return errs


def _check_constraints_semantic(
    expected_constraints: list[dict[str, Any]],
    encoded_constraints: list[dict[str, Any]],
    concept_to_idx: dict[str, int],
    expected_selected: list[str],
    num_vars: int,
) -> list[str]:
    """Verify encoded constraints are semantically equivalent to expected rules."""
    errs: list[str] = []

    def satisfied(bits: list[int], rules: list[dict[str, Any]]) -> bool:
        return len(independent_check_constraints(bits, rules)) == 0

    # 1. Optimal target state must be feasible under encoded constraints.
    opt_bits = [0] * num_vars
    for cid in expected_selected:
        opt_bits[concept_to_idx[cid]] = 1
    if not satisfied(opt_bits, encoded_constraints):
        errs.append("encoded constraints reject the true optimal assignment")

    # 2. Build canonical expected rules in encoded index space.
    exp_rules: list[dict[str, Any]] = []
    for ec in expected_constraints:
        if ec["type"] == "mutex":
            exp_rules.append(
                {"type": "mutex", "indices": [concept_to_idx[c] for c in ec["concepts"]]}
            )
        elif ec["type"] == "exact_k":
            exp_rules.append(
                {
                    "type": "exact_k",
                    "indices": [concept_to_idx[c] for c in ec["concepts"]],
                    "k": ec["k"],
                }
            )
        elif ec["type"] == "requires":
            exp_rules.append(
                {
                    "type": "requires",
                    "if_index": concept_to_idx[ec["if"]],
                    "then_index": concept_to_idx[ec["then"]],
                }
            )

    # 3. Exact truth-table equivalence over all 2^N states (all word problems have N <= 6).
    if num_vars <= 12:
        for bits_t in itertools.product((0, 1), repeat=num_vars):
            bits = list(bits_t)
            exp_ok = satisfied(bits, exp_rules)
            enc_ok = satisfied(bits, encoded_constraints)
            if exp_ok != enc_ok:
                if exp_ok and not enc_ok:
                    errs.append(f"over-constrained: rejects valid state {bits}")
                else:
                    errs.append(f"under-constrained: allows invalid state {bits}")
                break
    return errs


def grade_encoding(prob: dict[str, Any], enc: Any) -> dict[str, Any]:
    """Grade one candidate encoding on variables, constraints, and final selection.

    Does not require exact numeric weights. Weight sign checks and [-5, +5]
    scale compliance are recorded as diagnostic metadata only.
    """
    errors: list[str] = []
    struct_errs = _validate_encoding_structure(enc)
    if struct_errs:
        return {
            "id": prob["id"],
            "split": prob.get("split", "unknown"),
            "domain": prob["domain"],
            "style": prob.get("style", "unknown"),
            "passed": False,
            "errors": struct_errs,
            "diagnostics": {},
        }

    vars_list = enc["variables"]
    lin = [float(x) for x in enc["linear_weights"]]
    raw_quad = enc.get("quadratic_interactions") or []
    quad_map: dict[tuple[int, int], float] = {}
    for a, b, w in raw_quad:
        i, j = (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
        quad_map[(i, j)] = quad_map.get((i, j), 0.0) + float(w)
    enc_cons = enc.get("hard_constraints") or []

    within_recommended = all(-5.0 <= w <= 5.0 for w in lin) and all(
        -5.0 <= w <= 5.0 for w in quad_map.values()
    )

    mapping = match_variables_bijection(vars_list, prob["concepts"])
    if mapping is None:
        return {
            "id": prob["id"],
            "split": prob.get("split", "unknown"),
            "domain": prob["domain"],
            "style": prob.get("style", "unknown"),
            "passed": False,
            "within_recommended_scale": within_recommended,
            "errors": [
                f"variable mapping failed: got {vars_list}, expected concepts "
                f"{[c['id'] for c in prob['concepts']]}"
            ],
            "diagnostics": {},
        }

    # 1. Exact constraint semantic equivalence over all 2^N states.
    errors.extend(
        _check_constraints_semantic(
            prob["expected_constraints"],
            enc_cons,
            mapping,
            prob["expected_selected"],
            len(vars_list),
        )
    )

    # Diagnostic-only weight sign checks (never fail prose or exact-value scaling).
    sign_warnings: list[str] = []
    for cid, sign in prob.get("expected_linear_signs", {}).items():
        w = lin[mapping[cid]]
        if sign == "+" and w <= 1e-9:
            sign_warnings.append(f"linear sign for '{cid}': expected +, got {w}")
        elif sign == "-" and w >= -1e-9:
            sign_warnings.append(f"linear sign for '{cid}': expected -, got {w}")
        elif sign == "0" and abs(w) > 1e-6:
            sign_warnings.append(f"linear sign for '{cid}': expected 0, got {w}")
    for id_a, id_b, sign in prob.get("expected_quad_signs", []):
        ia, ib = mapping[id_a], mapping[id_b]
        key = (ia, ib) if ia < ib else (ib, ia)
        jw = quad_map.get(key, 0.0)
        if sign == "+" and jw <= 1e-9:
            sign_warnings.append(f"quadratic sign for ({id_a}, {id_b}): expected +, got {jw}")
        elif sign == "-" and jw >= -1e-9:
            sign_warnings.append(f"quadratic sign for ({id_a}, {id_b}): expected -, got {jw}")

    # 2. End-to-end exact optimal final selection on the encoded formulation.
    inv_map = {idx: cid for cid, idx in mapping.items()}
    best_score = float("-inf")
    best_sets: list[set[str]] = []
    for bits_t in itertools.product((0, 1), repeat=len(vars_list)):
        bits = list(bits_t)
        if independent_check_constraints(bits, enc_cons):
            continue
        score = independent_objective(bits, lin, [[a, b, w] for (a, b), w in quad_map.items()])
        sel_ids = {inv_map[i] for i, b in enumerate(bits) if b == 1}
        if score > best_score + 1e-7:
            best_score = score
            best_sets = [sel_ids]
        elif abs(score - best_score) <= 1e-7:
            best_sets.append(sel_ids)

    expected_set = set(prob["expected_selected"])
    if not best_sets:
        errors.append("encoded problem has no feasible solution")
    elif expected_set not in best_sets or len(best_sets) > 1:
        errors.append(
            f"final selection mismatch: got {sorted(sorted(s) for s in best_sets)}, "
            f"expected unique {sorted(expected_set)}"
        )

    return {
        "id": prob["id"],
        "split": prob.get("split", "unknown"),
        "domain": prob["domain"],
        "style": prob.get("style", "unknown"),
        "passed": len(errors) == 0,
        "within_recommended_scale": within_recommended,
        "errors": errors,
        "diagnostics": {"sign_warnings": sign_warnings},
    }


def _summarize_split(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute accuracy summary for one split (dev, heldout, or combined)."""
    passed = sum(1 for r in results if r["passed"])
    in_scale = sum(1 for r in results if r.get("within_recommended_scale") is True)
    by_domain: dict[str, dict[str, int]] = {}
    by_style: dict[str, dict[str, int]] = {}
    for r in results:
        d = r["domain"]
        by_domain.setdefault(d, {"passed": 0, "total": 0})
        by_domain[d]["total"] += 1
        by_domain[d]["passed"] += int(r["passed"])
        s = r.get("style", "unknown")
        by_style.setdefault(s, {"passed": 0, "total": 0})
        by_style[s]["total"] += 1
        by_style[s]["passed"] += int(r["passed"])
    return {
        "total_problems": len(results),
        "passed_count": passed,
        "accuracy_pct": round(100.0 * passed / max(len(results), 1), 2),
        "within_recommended_scale_count": in_scale,
        "by_domain": by_domain,
        "by_style": by_style,
    }


def run_encoding_benchmark(
    word_problems_path: Path,
    encodings_path: Path,
    model_used: str = "unspecified",
) -> dict[str, Any]:
    """Grade a JSON file mapping {problem_id: candidate_encoding}, split dev vs held-out."""
    problems = json.loads(word_problems_path.read_text())
    encodings = json.loads(encodings_path.read_text())
    results: list[dict[str, Any]] = []

    for prob in problems:
        pid = prob["id"]
        if pid not in encodings:
            results.append(
                {
                    "id": pid,
                    "split": prob.get("split", "unknown"),
                    "domain": prob["domain"],
                    "style": prob.get("style", "unknown"),
                    "passed": False,
                    "errors": ["missing encoding"],
                    "diagnostics": {},
                }
            )
            continue
        results.append(grade_encoding(prob, encodings[pid]))

    dev_res = [r for r in results if r["split"] == "dev"]
    ho_res = [r for r in results if r["split"] == "heldout"]

    return {
        "summary": {
            "model_used": model_used,
            "grading_criteria": "schema + variables bijection + constraint truth-table + unique final selection",
            "overall": _summarize_split(results),
            "dev": _summarize_split(dev_res),
            "heldout": _summarize_split(ho_res),
        },
        "problems": results,
    }


def self_check_grader(word_problems_path: Path) -> None:
    """Verify 100% pass on reference encodings and failure on mutated traps."""
    problems = json.loads(word_problems_path.read_text())
    for prob in problems:
        res = grade_encoding(prob, prob["reference_encoding"])
        assert res["passed"], f"Reference failed grader on {prob['id']}: {res['errors']}"

    # Uniformly rescaled weights MUST still pass (not grading exact weights!).
    p0 = problems[0]  # mutex + requires
    rescaled = json.loads(json.dumps(p0["reference_encoding"]))
    rescaled["linear_weights"] = [w * 0.5 for w in rescaled["linear_weights"]]
    rescaled["quadratic_interactions"] = [
        [a, b, w * 0.5] for a, b, w in rescaled["quadratic_interactions"]
    ]
    assert grade_encoding(p0, rescaled)["passed"], "Grader falsely rejected uniformly rescaled weights!"

    # Mutation tests: confirm grader catches common LLM encoding mistakes.
    bad_no_mutex = json.loads(json.dumps(p0["reference_encoding"]))
    bad_no_mutex["hard_constraints"] = [c for c in bad_no_mutex["hard_constraints"] if c["type"] != "mutex"]
    assert not grade_encoding(p0, bad_no_mutex)["passed"], "Grader missed dropped mutex!"

    bad_flip_req = json.loads(json.dumps(p0["reference_encoding"]))
    for c in bad_flip_req["hard_constraints"]:
        if c["type"] == "requires":
            c["if_index"], c["then_index"] = c["then_index"], c["if_index"]
    assert not grade_encoding(p0, bad_flip_req)["passed"], "Grader missed flipped requires!"

    p2 = problems[2]  # w03_arch_skip_broker_allowed (mutex allowing 0 selected)
    bad_exact = json.loads(json.dumps(p2["reference_encoding"]))
    bad_exact["hard_constraints"] = [{"type": "exact_k", "indices": [0, 1], "k": 1}]
    assert not grade_encoding(p2, bad_exact)["passed"], "Grader missed mutex->exact_k swap!"

    p4 = problems[4]  # w05_arch_two_tier_scale_norm (unnormalized 30/40 values)
    bad_unnorm = json.loads(json.dumps(p4["reference_encoding"]))
    bad_unnorm["linear_weights"] = [30.0, 40.0, 20.0, 30.0]
    assert not grade_encoding(p4, bad_unnorm)["passed"], "Grader missed out-of-range weights!"

    print(
        f"Grader self-check passed: {len(problems)}/{len(problems)} references accepted, "
        "rescaled weights accepted, 4/4 mutations caught."
    )


def export_tool_schema() -> dict[str, Any]:
    """Return the exact MCP JSON schema for optimize_decision_space."""
    tools = server.mcp._tool_manager.list_tools()
    target = next(t for t in tools if t.name == "optimize_decision_space")
    return {
        "name": target.name,
        "description": target.description,
        "parameters": target.parameters,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="quantum-state-optimizer benchmark runner")
    parser.add_argument("--encodings-file", type=Path, default=None)
    parser.add_argument("--model-used", type=str, default="unspecified")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n14-repeats", type=int, default=3)
    parser.add_argument("--skip-solver", action="store_true")
    parser.add_argument("--self-check-grader", action="store_true")
    parser.add_argument("--export-schema", action="store_true")
    args = parser.parse_args()

    if args.export_schema:
        print(json.dumps(export_tool_schema(), indent=2))
        return

    if args.self_check_grader:
        self_check_grader(BENCH_DIR / "word_problems.json")
        return

    report: dict[str, Any] = {}
    if not args.skip_solver:
        report["solver"] = run_solver_benchmark(
            BENCH_DIR / "solver_problems.json", n14_repeats=args.n14_repeats
        )

    if args.encodings_file is not None:
        report["encoding"] = run_encoding_benchmark(
            BENCH_DIR / "word_problems.json",
            args.encodings_file,
            model_used=args.model_used,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report.get("solver", {}).get("summary", {}), indent=2))
    if "encoding" in report:
        print(json.dumps(report["encoding"]["summary"], indent=2))


if __name__ == "__main__":
    main()
