#!/usr/bin/env python3
"""Agent-ergonomic compact CLI wrapper for schema-portability-compiler.

Emits concise pass/fail summaries (--summary) to avoid flooding agent context
with full compiled schemas unless --full or --out is explicitly requested.

Exit codes:
  0: Source schema is compatible as-is on all selected targets
  1: One or more targets have incompatibilities, silent drops, or caveats
  2: Validation / IO error
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import compiler  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compact CLI audit wrapper for JSON Schema portability.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input JSON Schema path.")
    parser.add_argument("--targets", "-t", type=str, default="all", help="Comma-separated target names or 'all'.")
    parser.add_argument("--summary", action="store_true", help="Emit compact JSON (omit compiled schemas).")
    parser.add_argument("--no-witnesses", action="store_true", help="Skip counterexample witness synthesis.")
    parser.add_argument("--out", "-o", type=Path, default=None, help="Optional path to write full JSON output.")
    parser.add_argument("--dry-run", action="store_true", help="Preview --out write without touching disk.")
    args = parser.parse_args(argv)

    try:
        raw = args.input.read_text(encoding="utf-8")
        targets = None if args.targets.strip() == "all" else [t.strip() for t in args.targets.split(",") if t.strip()]
        result = compiler.compile_and_audit_schema(raw, targets=targets, generate_witnesses=not args.no_witnesses)
    except compiler.InputValidationError as exc:
        print(json.dumps(exc.to_dict()))
        return 2
    except OSError as exc:
        print(json.dumps({"status": "error", "error_type": "io_error", "field": "input", "message": str(exc), "details": {}}))
        return 2

    if args.out is not None and not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    all_clean = all(tr["source_compatible_as_is"] for tr in result["results"].values())

    if args.summary:
        compact = {
            "status": "ok",
            "profile_version": result["profile_version"],
            "input_dialect": result["input_metrics"]["input_dialect"],
            "all_compatible_as_is": all_clean,
            "targets": {
                name: {
                    "compatible_as_is": tr["source_compatible_as_is"],
                    "findings": tr["findings"],
                    "witnesses": tr["witnesses"],
                    "post_validation_count": len(tr["post_validation_required"]),
                }
                for name, tr in result["results"].items()
            },
        }
        if args.out is not None:
            compact["output_path"] = str(args.out)
            compact["dry_run"] = args.dry_run
        print(json.dumps(compact))
    else:
        print(json.dumps(result, indent=2))

    return 0 if all_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
