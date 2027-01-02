"""Unit and invariant tests for schema-portability-compiler.

Uses stdlib unittest so the suite runs cleanly under both ``python3 -m unittest``
and ``pytest`` in CI.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import compiler  # noqa: E402


class TestProviderClassifications(unittest.TestCase):
    def test_gemini_interactions_matrix(self) -> None:
        self.assertEqual(
            compiler.classify_schema_keyword("minLength", "gemini-response-schema")["classification"],
            "silently_ignored",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("maxLength", "gemini-response-schema")["classification"],
            "silently_ignored",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minimum", "gemini-response-schema")["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minItems", "gemini-response-schema")["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("maxItems", "gemini-response-schema")["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minProperties", "gemini-response-schema")["classification"],
            "silently_ignored",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("uniqueItems", "gemini-response-schema")["classification"],
            "silently_ignored",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("oneOf", "gemini-response-schema")["classification"],
            "treated_as_anyof",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("recursive_defs", "gemini-response-schema")["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("format", "gemini-response-schema", "email")["classification"],
            "silently_ignored",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("format", "gemini-response-schema", "date-time")["classification"],
            "supported",
        )

    def test_anthropic_matrix(self) -> None:
        self.assertEqual(
            compiler.classify_schema_keyword("minLength", "anthropic-tools")["classification"],
            "silently_ignored",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minimum", "anthropic-tools")["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minItems", "anthropic-tools", 0)["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minItems", "anthropic-tools", 1)["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minItems", "anthropic-tools", 2)["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("pattern", "anthropic-tools")["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("format", "anthropic-tools", "uuid")["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("format", "anthropic-tools", "credit-card")["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("recursive_defs", "anthropic-tools")["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("additionalProperties", "anthropic-tools", True)["classification"],
            "rejected_400",
        )

    def test_openai_strict_matrix(self) -> None:
        self.assertEqual(
            compiler.classify_schema_keyword("default", "openai-strict")["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("pattern", "openai-strict")["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("minimum", "openai-strict")["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("nesting_depth", "openai-strict", 6)["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("nesting_depth", "openai-strict", 10)["classification"],
            "supported",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("nesting_depth", "openai-strict", 11)["classification"],
            "rejected_400",
        )
        self.assertEqual(
            compiler.classify_schema_keyword("allOf", "openai-strict")["classification"],
            "rejected_400",
        )


class TestCompilerBehavior(unittest.TestCase):
    def test_openai_rewrites_optional_to_nullable_and_closes_nested_defs(self) -> None:
        schema = {
            "$defs": {
                "Address": {
                    "type": "object",
                    "properties": {"zip": {"type": "string", "minLength": 5}},
                    "required": ["zip"],
                }
            },
            "type": "object",
            "properties": {
                "name": {"type": "string", "default": "anon"},
                "note": {"type": "string"},
                "addr": {"$ref": "#/$defs/Address"},
            },
            "required": ["name", "addr"],
        }
        res = compiler.compile_and_audit_schema(schema, targets=["openai-strict"])
        self.assertEqual(res["status"], "ok")
        oa = res["results"]["openai-strict"]
        self.assertFalse(oa["source_compatible_as_is"])
        compiled = oa["compiled_schema"]
        self.assertIs(compiled["additionalProperties"], False)
        self.assertIs(compiled["$defs"]["Address"]["additionalProperties"], False)
        self.assertEqual(sorted(compiled["required"]), ["addr", "name", "note"])
        self.assertEqual(compiled["properties"]["note"]["type"], ["string", "null"])
        self.assertNotIn("default", compiled["properties"]["name"])
        self.assertNotIn("minLength", compiled["$defs"]["Address"]["properties"]["zip"])
        # Re-audit compiled schema: zero rejected_400 findings remain!
        re_audit = compiler.compile_and_audit_schema(compiled, targets=["openai-strict"])
        self.assertTrue(re_audit["results"]["openai-strict"]["source_compatible_as_is"])

    def test_oneof_exclusivity_witness_is_verified(self) -> None:
        schema = {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"x": {"type": "number"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            ]
        }
        res = compiler.compile_and_audit_schema(schema, targets=["gemini-response-schema", "anthropic-tools", "openai-strict"])
        gem = res["results"]["gemini-response-schema"]
        self.assertTrue(any(f["status"] == "treated_as_anyof" for f in gem["findings"]))
        witnesses = gem["witnesses"]
        self.assertTrue(witnesses, "Expected at least one verified oneOf overlap witness.")
        w = witnesses[0]
        self.assertTrue(w["fails_original"])
        self.assertTrue(w["passes_relaxed_schema"])
        self.assertFalse(Draft202012Validator(schema).is_valid(w["payload"]))
        self.assertTrue(Draft202012Validator({"anyOf": schema["oneOf"]}).is_valid(w["payload"]))

    def test_anthropic_recursive_defs_allof_ref_and_non_scalar_enum(self) -> None:
        schema = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "child": {"$ref": "#/$defs/Node"},
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
                "Base": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "additionalProperties": False,
                },
            },
            "type": "object",
            "properties": {
                "tree": {"$ref": "#/$defs/Node"},
                "combined": {
                    "allOf": [
                        {"$ref": "#/$defs/Base"},
                        {"type": "object", "properties": {"label": {"type": "string"}}, "additionalProperties": False},
                    ]
                },
                "bad_enum": {"enum": [{"a": 1}, {"a": 2}]},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "code": {"type": "string", "minLength": 3, "pattern": "^(?=.*A)[A-Z]+$"},
            },
            "required": ["tree"],
            "additionalProperties": False,
        }
        res = compiler.compile_and_audit_schema(schema, targets=["anthropic-tools", "gemini-response-schema"])
        ant = res["results"]["anthropic-tools"]
        kws = {(f["keyword"], f["status"]) for f in ant["findings"]}
        self.assertIn(("$ref_recursion", "rejected_400"), kws)
        self.assertIn(("allOf", "rejected_400"), kws)
        self.assertIn(("enum", "rejected_400"), kws)
        self.assertIn(("minItems", "rejected_400"), kws)
        self.assertIn(("minLength", "silently_ignored"), kws)
        self.assertIn(("pattern", "rejected_400"), kws)
        # Gemini supports recursive schemas!
        gem = res["results"]["gemini-response-schema"]
        self.assertFalse(any(f["keyword"] == "$ref_recursion" for f in gem["findings"]))

    def test_anthropic_single_branch_allof_ref_allowed(self) -> None:
        # Pydantic v2 wraps $ref in a single-element allOf to attach description.
        schema = {
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {"item": {"allOf": [{"$ref": "#/$defs/Item"}], "description": "One item"}},
            "required": ["item"],
            "additionalProperties": False,
        }
        res = compiler.compile_and_audit_schema(schema, targets=["anthropic-tools"])
        self.assertTrue(res["results"]["anthropic-tools"]["source_compatible_as_is"])

    def test_anthropic_and_gemini_sibling_type_anyof(self) -> None:
        schema = {
            "type": "object",
            "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "additionalProperties": False,
        }
        res = compiler.compile_and_audit_schema(schema, targets=["anthropic-tools", "gemini-response-schema"])
        self.assertTrue(any(f["keyword"] == "anyOf_sibling_type_or_properties" and f["status"] == "rejected_400" for f in res["results"]["anthropic-tools"]["findings"]))
        self.assertTrue(any(f["keyword"] == "anyOf_sibling_type" and f["status"] == "silently_ignored" for f in res["results"]["gemini-response-schema"]["findings"]))

    def test_gemini_allof_witness_generated(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "payload": {
                    "allOf": [
                        {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
                        {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]},
                    ]
                }
            },
            "required": ["payload"],
        }
        res = compiler.compile_and_audit_schema(schema, targets=["gemini-response-schema"])
        gem = res["results"]["gemini-response-schema"]
        allof_w = [w for w in gem["witnesses"] if w["keyword"] == "allOf"]
        self.assertTrue(allof_w, "Expected verified allOf silent-drop witness on Gemini.")
        self.assertFalse(Draft202012Validator(schema).is_valid(allof_w[0]["payload"]))

    def test_mcp_tool_input_checks_and_draft07_caveats(self) -> None:
        res_bad = compiler.compile_and_audit_schema({"type": "array", "items": {"type": "string"}}, targets=["mcp-tool-input"])
        self.assertFalse(res_bad["results"]["mcp-tool-input"]["source_compatible_as_is"])

        res_d7 = compiler.compile_and_audit_schema(
            {
                "type": "object",
                "definitions": {"Pair": {"type": "array", "items": [{"type": "string"}, {"type": "integer"}]}},
                "properties": {},
            },
            targets=["mcp-tool-input"],
        )
        kws = {f["keyword"] for f in res_d7["results"]["mcp-tool-input"]["findings"]}
        self.assertIn("definitions", kws)
        self.assertIn("items", kws)
        self.assertIn("additionalProperties", kws)

    def test_defs_not_double_counted_in_openai_props(self) -> None:
        schema = {
            "$defs": {
                "Tag": {
                    "type": "object",
                    "properties": {"k": {"type": "string"}, "v": {"type": "string"}},
                    "required": ["k", "v"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {
                "t1": {"$ref": "#/$defs/Tag"},
                "t2": {"$ref": "#/$defs/Tag"},
                "t3": {"$ref": "#/$defs/Tag"},
            },
            "required": ["t1", "t2", "t3"],
            "additionalProperties": False,
        }
        res = compiler.compile_and_audit_schema(schema, targets=["openai-strict"])
        # 3 root props + 2 Tag props counted once = 5 (NOT 3 + 3*2 + 2 = 11)
        self.assertEqual(res["results"]["openai-strict"]["metrics"]["total_properties"], 5)

    def test_witness_invariant_holds_on_all_schema_cases(self) -> None:
        cases_path = ROOT / "bench" / "schema_cases.json"
        if not cases_path.is_file():
            self.skipTest("bench/schema_cases.json not present")
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        for case in cases:
            schema = case["schema"]
            orig_v = Draft202012Validator(schema)
            res = compiler.compile_and_audit_schema(schema)
            self.assertEqual(res["status"], "ok")
            for target, tr in res["results"].items():
                for w in tr["witnesses"]:
                    self.assertFalse(
                        orig_v.is_valid(w["payload"]),
                        f"{case['id']}/{target}/{w['keyword']} witness unexpectedly passed original schema: {w['payload']}",
                    )
                    relaxed = compiler._strip_keyword_at_pointer(schema, w["pointer"])
                    self.assertTrue(
                        Draft202012Validator(relaxed).is_valid(w["payload"]),
                        f"{case['id']}/{target}/{w['keyword']} witness failed relaxed schema: {w['payload']}",
                    )


class TestSecurityAndValidationContract(unittest.TestCase):
    def _assert_error_contract(self, err: compiler.InputValidationError, expected_type: str) -> None:
        d = err.to_dict()
        self.assertEqual(d["status"], "error")
        self.assertEqual(d["error_type"], expected_type)
        self.assertIn("field", d)
        self.assertIn("message", d)
        self.assertIn("details", d)

    def test_external_ref_forbidden(self) -> None:
        with self.assertRaises(compiler.InputValidationError) as ctx:
            compiler.compile_and_audit_schema({"type": "object", "properties": {"a": {"$ref": "https://example.com/s.json"}}})
        self._assert_error_contract(ctx.exception, "external_ref_forbidden")

    def test_unresolved_ref(self) -> None:
        with self.assertRaises(compiler.InputValidationError) as ctx:
            compiler.compile_and_audit_schema({"type": "object", "properties": {"a": {"$ref": "#/$defs/Missing"}}})
        self._assert_error_contract(ctx.exception, "unresolved_ref")

    def test_unknown_target(self) -> None:
        with self.assertRaises(compiler.InputValidationError) as ctx:
            compiler.compile_and_audit_schema({"type": "object"}, targets=["mystery-llm"])
        self._assert_error_contract(ctx.exception, "unknown_target")

    def test_invalid_json_and_nan(self) -> None:
        with self.assertRaises(compiler.InputValidationError) as ctx:
            compiler.compile_and_audit_schema("{not json")
        self._assert_error_contract(ctx.exception, "invalid_json")

        with self.assertRaises(compiler.InputValidationError) as ctx2:
            compiler.compile_and_audit_schema('{"type": "number", "minimum": NaN}')
        self._assert_error_contract(ctx2.exception, "invalid_json_constant")

    def test_size_and_depth_caps(self) -> None:
        huge = '{"type": "object", "description": "' + ("x" * (compiler.MAX_SCHEMA_BYTES + 10)) + '"}'
        with self.assertRaises(compiler.InputValidationError) as ctx:
            compiler.compile_and_audit_schema(huge)
        self._assert_error_contract(ctx.exception, "schema_too_large")

        deep: dict = {"type": "string"}
        for _ in range(compiler.MAX_DEPTH + 2):
            deep = {"type": "object", "properties": {"a": deep}}
        with self.assertRaises(compiler.InputValidationError) as ctx2:
            compiler.compile_and_audit_schema(deep)
        self._assert_error_contract(ctx2.exception, "max_depth_exceeded")

    def test_list_provider_profiles(self) -> None:
        info = compiler.list_provider_profiles()
        self.assertEqual(info["status"], "ok")
        self.assertEqual(set(info["profiles"].keys()), set(compiler.ALL_TARGETS))


class TestRegexSynthesisAndWrapperCLI(unittest.TestCase):
    def test_invoice_example_emits_verified_witnesses_despite_pattern(self) -> None:
        ex_path = ROOT / "examples" / "invoice-schema.json"
        schema = json.loads(ex_path.read_text(encoding="utf-8"))
        res = compiler.compile_and_audit_schema(schema)
        oa_w = res["results"]["openai-strict"]["witnesses"]
        gem_w = res["results"]["gemini-response-schema"]["witnesses"]
        self.assertTrue(any(w["keyword"] == "minimum" for w in oa_w), oa_w)
        self.assertTrue(any(w["keyword"] == "uniqueItems" for w in gem_w), gem_w)
        self.assertTrue(any(w["keyword"] == "minItems" for w in oa_w), oa_w)
        orig_v = Draft202012Validator(schema)
        for tr in res["results"].values():
            for w in tr["witnesses"]:
                self.assertFalse(orig_v.is_valid(w["payload"]))

    def test_audit_schema_wrapper_exit_codes_and_dry_run(self) -> None:
        import subprocess
        import tempfile

        script = ROOT / "scripts" / "audit_schema.py"
        ex_path = ROOT / "examples" / "invoice-schema.json"
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "out.json"
            p_incompat = subprocess.run(
                [sys.executable, str(script), "--input", str(ex_path), "--summary", "--out", str(out_path), "--dry-run"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_incompat.returncode, 1)
            self.assertFalse(out_path.exists(), "--dry-run must not write file")
            self.assertEqual(json.loads(p_incompat.stdout)["status"], "ok")

            clean_path = Path(td) / "clean.json"
            clean_path.write_text(json.dumps({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}), encoding="utf-8")
            p_ok = subprocess.run(
                [sys.executable, str(script), "--input", str(clean_path), "--summary"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stdout + p_ok.stderr)

            bad_path = Path(td) / "bad.json"
            bad_path.write_text("{broken", encoding="utf-8")
            p_bad = subprocess.run(
                [sys.executable, str(script), "--input", str(bad_path), "--summary"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
