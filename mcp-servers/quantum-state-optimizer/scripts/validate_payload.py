#!/usr/bin/env python3
"""Deterministic preflight validator for optimize_decision_space payloads.

Mirrors server.py bounds and also catches semantic encoding mistakes (e.g.,
quoted numeric strings, contradictory mutex+requires on the same pair, and
weights outside the recommended [-5, +5] normalization band).

Exit codes:
  0: Payload valid and ready for optimize_decision_space
  1: Validation or semantic warning/error (with exact fix guidance)
  2: CLI / JSON parse error
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

MAX_QUBITS = 500
WEIGHT_MIN = -10.0
WEIGHT_MAX = 10.0
RECOMMENDED_ABS = 5.0


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_payload(payload: Any) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    if not isinstance(payload, dict):
        return {
            "status": "error",
            "errors": [{"field": "$", "message": "Payload must be a JSON object.", "fix": "Wrap arguments in {...}."}],
            "warnings": [],
        }

    variables = payload.get("variables")
    linear = payload.get("linear_weights")
    quad = payload.get("quadratic_interactions", [])
    cons = payload.get("hard_constraints", [])

    if not isinstance(variables, list) or not variables:
        errors.append({"field": "variables", "message": "Must be a non-empty list of unique strings.", "fix": "Supply 1..500 unique variable names."})
        return {"status": "error", "errors": errors, "warnings": warnings}

    n = len(variables)
    if n > MAX_QUBITS:
        errors.append({"field": "variables", "message": f"Length {n} exceeds {MAX_QUBITS}.", "fix": "Prune or decompose variables <= 500."})

    seen: set[str] = set()
    for i, name in enumerate(variables):
        if not isinstance(name, str) or not name.strip():
            errors.append({"field": f"variables[{i}]", "message": "Must be a non-empty string.", "fix": "Provide a concise unique name."})
        elif name.strip() in seen:
            errors.append({"field": f"variables[{i}]", "message": f"Duplicate name '{name.strip()}'.", "fix": "Rename so every variable is unique."})
        else:
            seen.add(name.strip())

    if not isinstance(linear, list) or len(linear) != n:
        errors.append({
            "field": "linear_weights",
            "message": f"Length {len(linear) if isinstance(linear, list) else type(linear).__name__} != len(variables) ({n}).",
            "fix": f"Emit exactly {n} bare JSON numbers matching variables order.",
        })
    else:
        for i, w in enumerate(linear):
            if not _is_strict_num(w):
                errors.append({"field": f"linear_weights[{i}]", "message": f"Expected bare finite number, got {w!r}.", "fix": "Remove quotes and ensure finite number."})
            elif not (WEIGHT_MIN <= float(w) <= WEIGHT_MAX):
                errors.append({"field": f"linear_weights[{i}]", "message": f"Weight {w} outside [{WEIGHT_MIN}, {WEIGHT_MAX}].", "fix": "Rescale all weights uniformly into [-5.0, +5.0]."})
            elif abs(float(w)) > RECOMMENDED_ABS:
                warnings.append({"field": f"linear_weights[{i}]", "message": f"Weight {w} outside recommended [-5, +5] band."})

    if quad is None:
        quad = []
    if not isinstance(quad, list):
        errors.append({"field": "quadratic_interactions", "message": "Must be a list of [i, j, w] triples.", "fix": "Use [] or [[i, j, w], ...]."})
    else:
        for pos, item in enumerate(quad):
            f = f"quadratic_interactions[{pos}]"
            if not isinstance(item, list) or len(item) != 3:
                errors.append({"field": f, "message": "Must have exactly 3 items [i, j, w].", "fix": "Fix triple shape."})
                continue
            a, b, w = item
            if not (_is_strict_int(a) and 0 <= a < n):
                errors.append({"field": f"{f}[0]", "message": f"Invalid index {a!r} for N={n}.", "fix": f"Use integer 0..{n - 1}."})
            if not (_is_strict_int(b) and 0 <= b < n):
                errors.append({"field": f"{f}[1]", "message": f"Invalid index {b!r} for N={n}.", "fix": f"Use integer 0..{n - 1}."})
            if _is_strict_int(a) and _is_strict_int(b) and a == b:
                errors.append({"field": f, "message": f"Self-interaction ({a}, {b}) disallowed.", "fix": "Move standalone effect into linear_weights."})
            if not _is_strict_num(w):
                errors.append({"field": f"{f}[2]", "message": f"Expected bare finite number, got {w!r}.", "fix": "Remove quotes and ensure finite number."})
            elif not (WEIGHT_MIN <= float(w) <= WEIGHT_MAX):
                errors.append({"field": f"{f}[2]", "message": f"Weight {w} outside [{WEIGHT_MIN}, {WEIGHT_MAX}].", "fix": "Rescale all weights uniformly into [-5.0, +5.0]."})
            elif abs(float(w)) > RECOMMENDED_ABS:
                warnings.append({"field": f"{f}[2]", "message": f"Weight {w} outside recommended [-5, +5] band."})

    mutex_pairs: set[frozenset[int]] = set()
    req_pairs: list[tuple[int, int]] = []
    if cons is None:
        cons = []
    if not isinstance(cons, list):
        errors.append({"field": "hard_constraints", "message": "Must be a list of constraint dicts.", "fix": "Use [] or list of mutex/exact_k/requires."})
    else:
        for pos, rule in enumerate(cons):
            f = f"hard_constraints[{pos}]"
            if not isinstance(rule, dict):
                errors.append({"field": f, "message": "Constraint must be an object.", "fix": "Use dict with 'type'."})
                continue
            ct = rule.get("type")
            if ct == "mutex":
                extra = sorted(set(rule) - {"type", "indices"})
                if extra:
                    errors.append({"field": f, "message": f"Unexpected keys {extra}.", "fix": "Keep only 'type' and 'indices'."})
                idxs = rule.get("indices")
                if not isinstance(idxs, list) or len(idxs) < 2 or not all(_is_strict_int(i) and 0 <= i < n for i in idxs) or len(set(idxs)) != len(idxs):
                    errors.append({"field": f"{f}.indices", "message": "Need >=2 unique valid integer indices.", "fix": f"Use unique ints in 0..{n - 1}."})
                else:
                    for i in range(len(idxs)):
                        for j in range(i + 1, len(idxs)):
                            mutex_pairs.add(frozenset((idxs[i], idxs[j])))
            elif ct == "exact_k":
                extra = sorted(set(rule) - {"type", "indices", "k"})
                if extra:
                    errors.append({"field": f, "message": f"Unexpected keys {extra}.", "fix": "Keep only 'type', 'indices', 'k'."})
                idxs = rule.get("indices")
                k = rule.get("k")
                if not isinstance(idxs, list) or not idxs or not all(_is_strict_int(i) and 0 <= i < n for i in idxs) or len(set(idxs)) != len(idxs):
                    errors.append({"field": f"{f}.indices", "message": "Need >=1 unique valid integer indices.", "fix": f"Use unique ints in 0..{n - 1}."})
                elif not (_is_strict_int(k) and 0 <= k <= len(idxs)):
                    errors.append({"field": f"{f}.k", "message": f"Invalid k={k!r} for len={len(idxs)}.", "fix": f"Use integer 0..{len(idxs)}."})
            elif ct == "requires":
                extra = sorted(set(rule) - {"type", "if_index", "then_index"})
                if extra:
                    errors.append({"field": f, "message": f"Unexpected keys {extra}.", "fix": "Keep only 'type', 'if_index', 'then_index'."})
                a, b = rule.get("if_index"), rule.get("then_index")
                if not (_is_strict_int(a) and 0 <= a < n and _is_strict_int(b) and 0 <= b < n):
                    errors.append({"field": f, "message": f"Invalid indices ({a!r}, {b!r}).", "fix": f"Use ints in 0..{n - 1}."})
                elif a == b:
                    errors.append({"field": f, "message": f"if_index == then_index ({a}).", "fix": "Remove self-implication or use distinct indices."})
                else:
                    req_pairs.append((a, b))
            else:
                errors.append({"field": f"{f}.type", "message": f"Unknown type {ct!r}.", "fix": "Use 'mutex', 'exact_k', or 'requires'."})

    for a, b in req_pairs:
        if frozenset((a, b)) in mutex_pairs:
            warnings.append({
                "field": "hard_constraints",
                "message": f"Pair ({a}, {b}) has both mutex and requires (forces '{variables[a]}' = 0). Confirm intentional.",
            })

    solver = payload.get("solver", "auto")
    if solver == "qaoa" and n > 14:
        errors.append({"field": "solver", "message": f"QAOA cap is 14 variables, got {n}.", "fix": "Use solver='auto' (exact HiGHS MILP)."})

    return {
        "status": "ok" if not errors else "error",
        "num_variables": n,
        "errors": errors,
        "warnings": warnings,
    }


def _normalize_copy(payload: dict[str, Any], target_abs: float = RECOMMENDED_ABS) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    all_w = [abs(float(w)) for w in out.get("linear_weights", []) if _is_strict_num(w)]
    all_w += [abs(float(item[2])) for item in out.get("quadratic_interactions", []) if isinstance(item, list) and len(item) == 3 and _is_strict_num(item[2])]
    peak = max(all_w, default=0.0)
    if peak > target_abs and peak > 0:
        scale = target_abs / peak
        out["linear_weights"] = [round(float(w) * scale, 6) for w in out["linear_weights"]]
        out["quadratic_interactions"] = [
            [a, b, round(float(w) * scale, 6)] for a, b, w in out.get("quadratic_interactions", [])
        ]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight validator for optimize_decision_space JSON payloads.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="JSON payload file.")
    parser.add_argument("--normalize", action="store_true", help="Rescale weights uniformly into [-5, +5] if out of band.")
    parser.add_argument("--dry-run", action="store_true", help="Print normalized output without writing back.")
    parser.add_argument("--json", action="store_true", help="Emit compact JSON report.")
    args = parser.parse_args(argv)

    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        err = {"status": "error", "errors": [{"field": "input", "message": str(exc), "fix": "Fix JSON file path/syntax."}]}
        print(json.dumps(err))
        return 2

    if args.normalize and isinstance(payload, dict):
        norm = _normalize_copy(payload)
        if not args.dry_run:
            args.input.write_text(json.dumps(norm, indent=2) + "\n", encoding="utf-8")
        payload = norm

    report = validate_payload(payload)
    if args.json:
        print(json.dumps(report))
    else:
        print(f"{report['status'].upper()} (N={report.get('num_variables', 0)}, errors={len(report['errors'])}, warnings={len(report['warnings'])})")
        for e in report["errors"]:
            print(f"  ERROR {e['field']}: {e['message']} -> Fix: {e['fix']}")
        for w in report["warnings"]:
            print(f"  WARN  {w['field']}: {w['message']}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
