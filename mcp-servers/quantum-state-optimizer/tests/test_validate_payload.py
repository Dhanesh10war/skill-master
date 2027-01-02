"""Unit tests for scripts/validate_payload.py (zero external dependencies)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "validate_payload.py"
EXAMPLES = ROOT / "examples" / "payloads.json"

sys.path.insert(0, str(ROOT / "scripts"))
import validate_payload as vp  # noqa: E402


class TestValidatePayload(unittest.TestCase):
    def test_all_golden_examples_pass(self) -> None:
        examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
        for name, payload in examples.items():
            res = vp.validate_payload(payload)
            self.assertEqual(res["status"], "ok", f"Example {name} failed: {res}")
            self.assertEqual(res["errors"], [])

    def test_catches_quoted_weight_and_mutex_requires_conflict(self) -> None:
        bad = {
            "variables": ["a", "b"],
            "linear_weights": ["1.5", 2.0],
            "quadratic_interactions": [],
            "hard_constraints": [
                {"type": "mutex", "indices": [0, 1]},
                {"type": "requires", "if_index": 0, "then_index": 1},
            ],
        }
        res = vp.validate_payload(bad)
        self.assertEqual(res["status"], "error")
        self.assertTrue(any(e["field"] == "linear_weights[0]" for e in res["errors"]))
        self.assertTrue(any("both mutex and requires" in w["message"] for w in res["warnings"]))

    def test_catches_self_interaction_duplicate_names_and_bad_constraints(self) -> None:
        bad = {
            "variables": ["dup", "dup", "c"],
            "linear_weights": [1.0, 2.0],
            "quadratic_interactions": [[0, 0, 1.0], [0, 99, 1.0]],
            "hard_constraints": [
                {"type": "exact_k", "indices": [0, 1], "k": 5},
                {"type": "requires", "if_index": 0, "then_index": 0},
                {"type": "mutex", "indices": [0, 1], "extra": True},
                {"type": "bogus"},
            ],
            "solver": "qaoa",
        }
        res = vp.validate_payload(bad)
        self.assertEqual(res["status"], "error")
        fields = {e["field"] for e in res["errors"]}
        self.assertIn("variables[1]", fields)
        self.assertIn("linear_weights", fields)
        self.assertIn("quadratic_interactions[0]", fields)
        self.assertIn("quadratic_interactions[1][1]", fields)
        self.assertIn("hard_constraints[0].k", fields)
        self.assertIn("hard_constraints[1]", fields)
        self.assertIn("hard_constraints[2]", fields)
        self.assertIn("hard_constraints[3].type", fields)

    def test_qaoa_cap_enforced(self) -> None:
        payload = {
            "variables": [f"v{i}" for i in range(15)],
            "linear_weights": [1.0] * 15,
            "solver": "qaoa",
        }
        res = vp.validate_payload(payload)
        self.assertEqual(res["status"], "error")
        self.assertTrue(any(e["field"] == "solver" for e in res["errors"]))

    def test_cli_normalize_dry_run_does_not_modify_file(self) -> None:
        over = {
            "variables": ["n0", "n1", "n2"],
            "linear_weights": [12.0, 6.0, 6.0],
            "quadratic_interactions": [[0, 1, -12.0]],
            "hard_constraints": [],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "over.json"
            original = json.dumps(over)
            p.write_text(original, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(p), "--normalize", "--dry-run", "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["status"], "ok")
            self.assertEqual(p.read_text(encoding="utf-8"), original)

    def test_cli_bad_json_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text("{broken", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(p), "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
