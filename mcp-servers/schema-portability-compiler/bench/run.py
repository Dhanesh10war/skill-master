"""Reproducible benchmark runner for schema-portability-compiler.

Measures:
1. Deterministic compiler benchmark across ``bench/schema_cases.json``:
   - zero errors, latency (ms), total verified witnesses, 0% invalid witnesses
   - invariant: every witness fails Draft 2020-12 original & passes relaxed schema
2. Optional grading of LLM answers on ``prompts_dev.json`` or ``prompts_heldout.json``
   against the pinned ground-truth matrix (never tune on held-out!).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

import compiler  # noqa: E402


def run_compiler_benchmark(cases_path: Path) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    times_ms: list[float] = []
    total_witnesses = 0
    invalid_witnesses = 0

    for case in cases:
        schema = case["schema"]
        orig_v = Draft202012Validator(schema)
        t0 = time.perf_counter()
        res = compiler.compile_and_audit_schema(schema)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        case_w = 0
        case_bad_w = 0
        per_target: dict[str, Any] = {}
        for target, tr in res["results"].items():
            for w in tr["witnesses"]:
                case_w += 1
                relaxed = compiler._strip_keyword_at_pointer(schema, w["pointer"])
                if orig_v.is_valid(w["payload"]) or not Draft202012Validator(relaxed).is_valid(w["payload"]):
                    case_bad_w += 1
            per_target[target] = {
                "compatible_as_is": tr["source_compatible_as_is"],
                "findings": len(tr["findings"]),
                "witnesses": len(tr["witnesses"]),
                "post_val_rules": len(tr["post_validation_required"]),
            }
        total_witnesses += case_w
        invalid_witnesses += case_bad_w
        results.append(
            {
                "id": case["id"],
                "status": res["status"],
                "time_ms": round(dt_ms, 3),
                "verified_witnesses": case_w - case_bad_w,
                "invalid_witnesses": case_bad_w,
                "targets": per_target,
            }
        )

    return {
        "summary": {
            "profile_version": compiler.PROFILE_VERSION,
            "total_cases": len(cases),
            "passed_cases": sum(1 for r in results if r["status"] == "ok" and r["invalid_witnesses"] == 0),
            "total_witnesses": total_witnesses,
            "invalid_witnesses": invalid_witnesses,
            "median_time_ms": round(float(statistics.median(times_ms)), 3) if times_ms else 0.0,
            "max_time_ms": round(float(max(times_ms)), 3) if times_ms else 0.0,
        },
        "cases": results,
    }


def grade_prompt_answers(prompts_path: Path, answers: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(prompts_path.read_text(encoding="utf-8"))
    correct = 0
    total = 0
    exact_tasks = 0
    per_task: list[dict[str, Any]] = []

    for case in data["cases"]:
        cid = case["id"]
        got_task = answers.get(cid, {})
        misses: list[str] = []
        task_ok = True
        for k, exp_val in case["expected"].items():
            total += 1
            got_val = got_task.get(k) if isinstance(got_task, dict) else None
            if got_val == exp_val:
                correct += 1
            else:
                task_ok = False
                misses.append(f"{k}: got={got_val!r}, expected={exp_val!r}")
        if "schema" in case:
            total += 1
            witness = got_task.get("witness") if isinstance(got_task, dict) else None
            orig_v = Draft202012Validator(case["schema"])
            anyof_v = Draft202012Validator({"anyOf": case["schema"]["oneOf"]})
            if witness is not None and (not orig_v.is_valid(witness)) and anyof_v.is_valid(witness):
                correct += 1
            else:
                task_ok = False
                misses.append(f"witness invalid: {witness!r}")
        if task_ok:
            exact_tasks += 1
        per_task.append({"id": cid, "passed": task_ok, "misses": misses})

    return {
        "split": data["meta"]["split"],
        "item_correct": correct,
        "item_total": total,
        "item_accuracy_pct": round(100.0 * correct / max(total, 1), 2),
        "exact_tasks_passed": exact_tasks,
        "exact_tasks_total": len(data["cases"]),
        "tasks": per_task,
    }


def self_check_grader() -> None:
    dev = json.loads((BENCH_DIR / "prompts_dev.json").read_text(encoding="utf-8"))
    perfect: dict[str, Any] = {}
    for case in dev["cases"]:
        entry = dict(case["expected"])
        if "schema" in case:
            entry["witness"] = {"x": 1}
        perfect[case["id"]] = entry
    res_ok = grade_prompt_answers(BENCH_DIR / "prompts_dev.json", perfect)
    assert res_ok["item_correct"] == res_ok["item_total"], f"Expected 100% on perfect answers: {res_ok}"
    assert res_ok["exact_tasks_passed"] == res_ok["exact_tasks_total"]

    mutated = json.loads(json.dumps(perfect))
    mutated["d04_oneof_exclusivity_loss"]["witness"] = {"x": 1.5}  # matches only number, valid oneOf!
    res_bad = grade_prompt_answers(BENCH_DIR / "prompts_dev.json", mutated)
    assert res_bad["item_correct"] == res_ok["item_total"] - 1, "Grader failed to catch invalid witness!"
    print(f"Grader self-check passed: perfect={res_ok['item_correct']}/{res_ok['item_total']}, mutation caught.")


def main() -> int:
    parser = argparse.ArgumentParser(description="schema-portability-compiler benchmark runner")
    parser.add_argument("--self-check-grader", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.self_check_grader:
        self_check_grader()
        return 0

    report = {"compiler": run_compiler_benchmark(BENCH_DIR / "schema_cases.json")}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["compiler"]["summary"], indent=2))
    return 0 if report["compiler"]["summary"]["invalid_witnesses"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
