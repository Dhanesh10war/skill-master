"""Deterministic cross-provider JSON Schema portability compiler and witness generator.

Compiles a single JSON Schema (Draft 2020-12 or Draft-07) into target profiles:
- ``openai-strict`` (OpenAI Structured Outputs, ``strict: true``)
- ``anthropic-tools`` (Anthropic Claude ``output_config.format`` / strict tools)
- ``gemini-response-schema`` (Google Gemini Interactions API ``response_format.schema``)
- ``mcp-tool-input`` (Model Context Protocol tool ``inputSchema``, default Draft 2020-12)

Reports every keyword/construct that is ``rejected_400``, ``silently_ignored``,
``treated_as_anyof``, or ``rewritten``, emits concrete counterexample JSON witnesses
(verified with ``jsonschema.Draft202012Validator``) proving silent-drop divergence,
and produces a client-side post-validation checklist.

Local and read-only by default: zero network access, external ``$ref`` forbidden,
strict input/node/depth/expansion/time bounds enforced.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator, Draft202012Validator
from jsonschema.exceptions import SchemaError

PROFILE_VERSION = "2027-01-02"

ALL_TARGETS = (
    "openai-strict",
    "anthropic-tools",
    "gemini-response-schema",
    "mcp-tool-input",
)

# Safety and resource bounds (SECURITY.md / Production-Ready Gate #5 & #6).
MAX_SCHEMA_BYTES = 262_144  # 256 KiB
MAX_DEPTH = 16
MAX_NODES = 2_000
MAX_REF_EXPANSIONS = 128
MAX_FINDINGS = 200
MAX_WITNESSES = 50
MAX_WALL_TIME_S = 2.0

# Provider structural limits (verified against official docs, 2027-01-02).
OPENAI_MAX_NESTING_DEPTH = 10
OPENAI_MAX_PROPERTIES = 5_000

ANTHROPIC_SUPPORTED_FORMATS = frozenset(
    {
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "uri",
        "ipv4",
        "ipv6",
        "uuid",
    }
)

GEMINI_SUPPORTED_FORMATS = frozenset({"date-time", "date", "time"})

OPENAI_REJECTED_VALUE_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minItems",
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "minProperties",
        "maxProperties",
        "patternProperties",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "default",
        "not",
        "if",
        "then",
        "else",
        "dependentRequired",
        "dependentSchemas",
        "dependencies",
    }
)

ANTHROPIC_REJECTED_VALUE_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "minProperties",
        "maxProperties",
        "patternProperties",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "not",
        "if",
        "then",
        "else",
        "dependentRequired",
        "dependentSchemas",
        "dependencies",
    }
)

ANTHROPIC_SILENTLY_IGNORED_KEYWORDS = frozenset({"minLength", "maxLength"})

GEMINI_SILENTLY_IGNORED_KEYWORDS = frozenset(
    {
        "minLength",
        "maxLength",
        "minProperties",
        "maxProperties",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "allOf",
    }
)

GEMINI_UNSUPPORTED_OR_STRIPPED = frozenset(
    {
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "patternProperties",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "not",
        "if",
        "then",
        "else",
        "dependentRequired",
        "dependentSchemas",
        "dependencies",
    }
)

SUPPORTED_COMBINATOR_OR_META = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "definitions",
        "$ref",
        "title",
        "description",
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "prefixItems",
        "enum",
        "const",
        "anyOf",
        "oneOf",
        "allOf",
        "nullable",
        "examples",
    }
)

PROVIDER_PROFILES: dict[str, dict[str, Any]] = {
    "openai-strict": {
        "version": PROFILE_VERSION,
        "surface": "OpenAI Structured Outputs (response_format / tools with strict: true)",
        "additional_properties_false_required": True,
        "all_properties_required": True,
        "root_must_be_object": True,
        "supports_recursive_defs": True,
        "max_nesting_depth": OPENAI_MAX_NESTING_DEPTH,
        "max_object_properties": OPENAI_MAX_PROPERTIES,
        "sources": [
            "OpenAI Structured Outputs documentation (developers.openai.com, verified 2027-01-02)"
        ],
        "caveats": [
            "Provider APIs evolve; keyword rejection lists reflect documented strict: true behavior as of 2027-01-02.",
            "OpenAI expanded nesting depth from 5 to 10 levels and object properties from 100 to 5,000.",
            "Client SDK wrappers (e.g., Pydantic/Zod helpers) may pre-transform some keywords before sending.",
        ],
    },
    "anthropic-tools": {
        "version": PROFILE_VERSION,
        "surface": "Anthropic Claude Structured Outputs (output_config.format) and strict: true tools",
        "additional_properties_false_required": True,
        "all_properties_required": False,
        "root_must_be_object": False,
        "supports_recursive_defs": False,
        "supported_formats": sorted(ANTHROPIC_SUPPORTED_FORMATS),
        "supported_min_items": [0, 1],
        "sources": [
            "Anthropic Claude Structured Outputs documentation (platform.claude.com, verified 2027-01-02)"
        ],
        "caveats": [
            "Raw API behavior; Anthropic SDK transform helpers may strip unsupported constraints automatically.",
            "pattern is supported with restricted regex grammar features (lookaheads/backreferences unsupported).",
            "Do not embed sensitive/PHI literals in pattern, enum, const, or property names (cached grammars).",
        ],
    },
    "gemini-response-schema": {
        "version": PROFILE_VERSION,
        "surface": "Google Gemini Interactions API (response_format.schema, application/json)",
        "additional_properties_false_required": False,
        "all_properties_required": False,
        "root_must_be_object": False,
        "supports_recursive_defs": True,
        "supported_formats": sorted(GEMINI_SUPPORTED_FORMATS),
        "sources": [
            "Google Gemini API Interactions structured-output.md guide (verified 2027-01-02)",
            "Google Gemini schema keyword documentation (oneOf/allOf/pattern/sibling anyOf)",
        ],
        "caveats": [
            "Reflects Interactions API response_format.schema (May 2026+); legacy generateContent responseSchema differs.",
            "oneOf is accepted and treated like anyOf (mutual exclusivity is NOT enforced).",
            "allOf and sibling type+anyOf/oneOf are ignored during schema compilation.",
        ],
    },
    "mcp-tool-input": {
        "version": PROFILE_VERSION,
        "surface": "Model Context Protocol (MCP) tool inputSchema (default dialect: Draft 2020-12)",
        "additional_properties_false_required": False,
        "all_properties_required": False,
        "root_must_be_object": True,
        "default_dialect": "https://json-schema.org/draft/2020-12/schema",
        "sources": [
            "Model Context Protocol specification: Tools inputSchema (modelcontextprotocol.io, verified 2027-01-02)"
        ],
        "caveats": [
            "MCP validates schema structure only; downstream LLM hosts forward inputSchema to OpenAI/Anthropic/Gemini.",
        ],
    },
}

_SCALAR_TYPES = (str, int, float, bool, type(None))


class InputValidationError(ValueError):
    """Structured error carrying the Skill Master self-correction contract."""

    def __init__(
        self,
        error_type: str,
        field: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.field = field
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "error",
            "error_type": self.error_type,
            "field": self.field,
            "message": self.message,
            "details": self.details,
        }


def _reject_json_constant(token: str) -> Any:
    raise InputValidationError(
        error_type="invalid_json_constant",
        field="schema",
        message=f"Non-standard JSON numeric constant '{token}' is not allowed.",
        details={"token": token},
    )


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise InputValidationError(
            error_type="timeout_exceeded",
            field="schema",
            message=f"Schema analysis exceeded wall-clock limit of {MAX_WALL_TIME_S}s.",
            details={"limit_seconds": MAX_WALL_TIME_S},
        )


def _json_pointer_escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _join_pointer(base: str, segment: str) -> str:
    escaped = _json_pointer_escape(str(segment))
    return f"{base}/{escaped}" if base else f"/{escaped}"


def _resolve_local_ref(root: dict[str, Any], ref: str) -> Any:
    """Resolve an internal JSON Pointer ``$ref`` strictly within ``root``."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise InputValidationError(
            error_type="external_ref_forbidden",
            field="$ref",
            message=f"External or non-local $ref '{ref}' is forbidden for safety and portability.",
            details={"ref": ref},
        )
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise InputValidationError(
            error_type="invalid_ref",
            field="$ref",
            message=f"Unsupported JSON Pointer $ref '{ref}'. Only '#/' pointers are supported.",
            details={"ref": ref},
        )
    current: Any = root
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise InputValidationError(
                error_type="unresolved_ref",
                field="$ref",
                message=f"Local $ref '{ref}' could not be resolved inside the schema.",
                details={"ref": ref, "missing_segment": part},
            )
    return current


def _is_scalar(value: Any) -> bool:
    return isinstance(value, _SCALAR_TYPES)


def _schema_is_nullable(node: dict[str, Any]) -> bool:
    t = node.get("type")
    if t == "null":
        return True
    if isinstance(t, list) and "null" in t:
        return True
    if "enum" in node and isinstance(node["enum"], list) and None in node["enum"]:
        return True
    if "const" in node and node["const"] is None:
        return True
    for comb in ("anyOf", "oneOf"):
        branches = node.get(comb)
        if isinstance(branches, list):
            for br in branches:
                if isinstance(br, dict) and _schema_is_nullable(br):
                    return True
    return False


def _validate_and_measure_schema(
    schema: Any,
    targets: list[str] | None,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Validate input schema, bounds, JSON validity, and target names."""
    if isinstance(schema, str):
        raw_bytes = len(schema.encode("utf-8"))
        if raw_bytes > MAX_SCHEMA_BYTES:
            raise InputValidationError(
                error_type="schema_too_large",
                field="schema",
                message=f"Schema string exceeds {MAX_SCHEMA_BYTES} bytes.",
                details={"size_bytes": raw_bytes, "max_bytes": MAX_SCHEMA_BYTES},
            )
        try:
            parsed = json.loads(schema, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise InputValidationError(
                error_type="invalid_json",
                field="schema",
                message=f"Failed to parse schema JSON: {exc.msg}",
                details={"line": exc.lineno, "column": exc.colno},
            ) from exc
    else:
        parsed = schema

    if not isinstance(parsed, dict):
        raise InputValidationError(
            error_type="invalid_schema_type",
            field="schema",
            message="Schema must be a JSON object (dict) or JSON object string.",
            details={"received_type": type(parsed).__name__},
        )

    try:
        serialized = json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            error_type="invalid_json_value",
            field="schema",
            message=f"Schema contains non-JSON-serializable value or NaN/Infinity: {exc}",
            details={},
        ) from exc

    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes > MAX_SCHEMA_BYTES:
        raise InputValidationError(
            error_type="schema_too_large",
            field="schema",
            message=f"Schema exceeds {MAX_SCHEMA_BYTES} bytes.",
            details={"size_bytes": size_bytes, "max_bytes": MAX_SCHEMA_BYTES},
        )

    if targets is None:
        resolved_targets = list(ALL_TARGETS)
    else:
        if not isinstance(targets, list) or not targets:
            raise InputValidationError(
                error_type="invalid_targets",
                field="targets",
                message="targets must be a non-empty list of target profile names.",
                details={"valid_targets": list(ALL_TARGETS)},
            )
        unknown = [t for t in targets if t not in ALL_TARGETS]
        if unknown:
            raise InputValidationError(
                error_type="unknown_target",
                field="targets",
                message=f"Unknown target profile(s): {unknown}",
                details={"unknown": unknown, "valid_targets": list(ALL_TARGETS)},
            )
        # Preserve caller order without duplicates.
        resolved_targets = list(dict.fromkeys(targets))

    # Measure node count & nesting depth safely before compiling.
    nodes = 0
    max_depth_seen = 0
    stack: list[tuple[Any, int]] = [(parsed, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise InputValidationError(
                error_type="max_depth_exceeded",
                field="schema",
                message=f"Schema nesting depth exceeds safety bound ({MAX_DEPTH}).",
                details={"max_depth": MAX_DEPTH},
            )
        if depth > max_depth_seen:
            max_depth_seen = depth
        if isinstance(cur, dict):
            nodes += 1
            if nodes > MAX_NODES:
                raise InputValidationError(
                    error_type="max_nodes_exceeded",
                    field="schema",
                    message=f"Schema exceeds safety node limit ({MAX_NODES}).",
                    details={"max_nodes": MAX_NODES},
                )
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            nodes += 1
            if nodes > MAX_NODES:
                raise InputValidationError(
                    error_type="max_nodes_exceeded",
                    field="schema",
                    message=f"Schema exceeds safety node limit ({MAX_NODES}).",
                    details={"max_nodes": MAX_NODES},
                )
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))

    # Validate syntax as Draft 2020-12 first, falling back strictly to Draft-07
    # when a valid Draft-07 schema (e.g. tuple `items: [...]`) is supplied.
    input_dialect = "draft-2020-12"
    declared_schema = parsed.get("$schema", "")
    is_declared_d7 = isinstance(declared_schema, str) and "draft-07" in declared_schema
    if is_declared_d7:
        try:
            Draft7Validator.check_schema(parsed)
            input_dialect = "draft-07"
        except SchemaError as exc:
            raise InputValidationError(
                error_type="invalid_json_schema",
                field="schema",
                message=f"Invalid JSON Schema (Draft-07): {exc.message}",
                details={"pointer": "/" + "/".join(str(p) for p in exc.absolute_schema_path)},
            ) from exc
    else:
        try:
            Draft202012Validator.check_schema(parsed)
        except SchemaError as exc2020:
            try:
                Draft7Validator.check_schema(parsed)
                input_dialect = "draft-07"
            except SchemaError:
                raise InputValidationError(
                    error_type="invalid_json_schema",
                    field="schema",
                    message=f"Invalid JSON Schema (Draft 2020-12): {exc2020.message}",
                    details={"pointer": "/" + "/".join(str(p) for p in exc2020.absolute_schema_path)},
                ) from exc2020

    metrics = {
        "size_bytes": size_bytes,
        "nodes": nodes,
        "raw_depth": max_depth_seen,
        "input_dialect": input_dialect,
    }
    return copy.deepcopy(parsed), resolved_targets, metrics


def _detect_recursive_refs(root: dict[str, Any]) -> list[str]:
    """Return all ``$ref`` strings participating in a reference cycle."""
    cyclic_refs: set[str] = set()

    def collect_refs_in_node(node: Any, out: set[str], visited_ids: set[int]) -> None:
        if id(node) in visited_ids:
            return
        visited_ids.add(id(node))
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#"):
                out.add(ref)
            for k, v in node.items():
                if k in {"$defs", "definitions"}:
                    continue
                collect_refs_in_node(v, out, visited_ids)
        elif isinstance(node, list):
            for item in node:
                collect_refs_in_node(item, out, visited_ids)

    def dfs(ref: str, active: list[str], done: set[str]) -> None:
        if ref in active:
            idx = active.index(ref)
            cyclic_refs.update(active[idx:])
            cyclic_refs.add(ref)
            return
        if ref in done:
            return
        target = _resolve_local_ref(root, ref)
        refs: set[str] = set()
        collect_refs_in_node(target, refs, set())
        active.append(ref)
        for nxt in refs:
            dfs(nxt, active, done)
        active.pop()
        done.add(ref)

    root_refs: set[str] = set()
    collect_refs_in_node(root, root_refs, set())
    done_set: set[str] = set()
    for r in sorted(root_refs):
        dfs(r, [], done_set)
    # Also scan every def entry in case an unreferenced def is self-recursive.
    for defs_key in ("$defs", "definitions"):
        defs_map = root.get(defs_key)
        if isinstance(defs_map, dict):
            for name in sorted(defs_map):
                ptr = f"#/{defs_key}/{_json_pointer_escape(name)}"
                dfs(ptr, [], done_set)
    return sorted(cyclic_refs)


def _object_nesting_and_props(root: dict[str, Any]) -> tuple[int, int]:
    """Compute semantic object nesting depth and total property count in root.

    Follows OpenAI's counting convention: each definition in ``$defs`` /
    ``definitions`` is counted once even when reused via multiple ``$ref``s.
    """
    ref_expansions = 0

    def walk(node: Any, depth: int, active_refs: frozenset[str], count_props: bool) -> tuple[int, int]:
        nonlocal ref_expansions
        if not isinstance(node, dict):
            return depth, 0
        if "$ref" in node and isinstance(node["$ref"], str):
            ref = node["$ref"]
            if ref in active_refs:
                return depth, 0
            ref_expansions += 1
            if ref_expansions > MAX_REF_EXPANSIONS:
                return depth, 0
            target = _resolve_local_ref(root, ref)
            return walk(target, depth, active_refs | {ref}, count_props=False)

        max_d = depth
        prop_count = 0
        node_type = node.get("type")
        is_obj = node_type == "object" or (isinstance(node_type, list) and "object" in node_type) or "properties" in node
        next_depth = depth + 1 if is_obj else depth

        props = node.get("properties")
        if isinstance(props, dict):
            if count_props:
                prop_count += len(props)
            for sub in props.values():
                sd, sp = walk(sub, next_depth, active_refs, count_props)
                max_d = max(max_d, sd)
                prop_count += sp

        if isinstance(node.get("items"), dict):
            sd, sp = walk(node["items"], depth, active_refs, count_props)
            max_d = max(max_d, sd)
            prop_count += sp

        for key in ("prefixItems", "anyOf", "oneOf", "allOf"):
            arr = node.get(key)
            if isinstance(arr, list):
                for item in arr:
                    sd, sp = walk(item, depth, active_refs, count_props)
                    max_d = max(max_d, sd)
                    prop_count += sp

        if isinstance(node.get("additionalProperties"), dict):
            sd, sp = walk(node["additionalProperties"], next_depth, active_refs, count_props)
            max_d = max(max_d, sd)
            prop_count += sp

        return max_d, prop_count

    max_d, prop_count = walk(root, 0, frozenset(), count_props=True)
    # Count properties inside $defs/definitions once each (including nested inline objects).
    for defs_key in ("$defs", "definitions"):
        defs_map = root.get(defs_key)
        if isinstance(defs_map, dict):
            for def_node in defs_map.values():
                _, def_props = walk(def_node, 0, frozenset(), count_props=True)
                prop_count += def_props
    return max_d, prop_count


def _add_finding(
    findings: list[dict[str, Any]],
    *,
    pointer: str,
    keyword: str,
    status: str,
    action: str,
    message: str,
    value: Any = None,
) -> None:
    if len(findings) >= MAX_FINDINGS:
        return
    entry: dict[str, Any] = {
        "pointer": pointer or "/",
        "keyword": keyword,
        "status": status,
        "action": action,
        "message": message,
    }
    if value is not None:
        entry["value"] = value
    findings.append(entry)


def _add_post_val(
    post_val: list[dict[str, Any]],
    *,
    pointer: str,
    keyword: str,
    value: Any,
    reason: str,
) -> None:
    post_val.append(
        {
            "pointer": pointer or "/",
            "keyword": keyword,
            "value": value,
            "reason": reason,
        }
    )


def _flatten_allof(
    root: dict[str, Any],
    branches: list[Any],
    active_refs: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any] | None, str | None]:
    """Flatten safe object-only allOf branches; return (merged, error_reason)."""
    merged_props: dict[str, Any] = {}
    merged_req: list[str] = []
    seen_types: set[str] = set()
    addl_props_false = False

    for br in branches:
        if not isinstance(br, dict):
            return None, "non-object branch in allOf"
        resolved = br
        if "$ref" in br and isinstance(br["$ref"], str):
            ref = br["$ref"]
            if ref in active_refs:
                return None, f"cyclic $ref '{ref}' inside allOf"
            target = _resolve_local_ref(root, ref)
            if not isinstance(target, dict):
                return None, f"$ref '{ref}' in allOf does not resolve to an object schema"
            resolved = target
        br_type = resolved.get("type")
        if isinstance(br_type, str):
            seen_types.add(br_type)
        if len(seen_types) > 1:
            return None, f"conflicting types in allOf: {sorted(seen_types)}"
        if any(k in resolved for k in ("anyOf", "oneOf", "allOf", "not")):
            return None, "nested combinator inside allOf branch cannot be trivially flattened"
        props = resolved.get("properties")
        if isinstance(props, dict):
            for pk, pv in props.items():
                if pk in merged_props and merged_props[pk] != pv:
                    return None, f"conflicting property definition for '{pk}' in allOf"
                merged_props[pk] = copy.deepcopy(pv)
        req = resolved.get("required")
        if isinstance(req, list):
            for r in req:
                if r not in merged_req:
                    merged_req.append(r)
        if resolved.get("additionalProperties") is False:
            addl_props_false = True

    if seen_types and seen_types != {"object"}:
        return None, f"non-object allOf ({sorted(seen_types)}) requires manual flattening"

    out: dict[str, Any] = {"type": "object", "properties": merged_props}
    if merged_req:
        out["required"] = merged_req
    if addl_props_false:
        out["additionalProperties"] = False
    return out, None


def _compile_openai_strict(
    root: dict[str, Any],
    deadline: float,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    post_val: list[dict[str, Any]] = []
    cyclic_refs = _detect_recursive_refs(root)
    nesting_depth, total_props = _object_nesting_and_props(root)

    if root.get("type") != "object":
        _add_finding(
            findings,
            pointer="/",
            keyword="type",
            status="rejected_400",
            action="manual_refactor_required",
            message="OpenAI strict: true root schema must have type='object' (root anyOf/oneOf/non-object is rejected).",
            value=root.get("type") or ("anyOf" if "anyOf" in root else "oneOf" if "oneOf" in root else "missing"),
        )

    if nesting_depth > OPENAI_MAX_NESTING_DEPTH:
        _add_finding(
            findings,
            pointer="/",
            keyword="nesting_depth",
            status="rejected_400",
            action="manual_refactor_required",
            message=f"Object nesting depth {nesting_depth} exceeds OpenAI limit of {OPENAI_MAX_NESTING_DEPTH}.",
            value=nesting_depth,
        )

    if total_props > OPENAI_MAX_PROPERTIES:
        _add_finding(
            findings,
            pointer="/",
            keyword="object_properties_limit",
            status="rejected_400",
            action="manual_refactor_required",
            message=f"Total object properties {total_props} exceeds OpenAI limit of {OPENAI_MAX_PROPERTIES}.",
            value=total_props,
        )

    if cyclic_refs:
        _add_finding(
            findings,
            pointer="/$defs",
            keyword="$ref_recursion",
            status="caveat",
            action="kept",
            message=f"Recursive $ref detected ({cyclic_refs}); OpenAI allows recursion within nesting/complexity caps.",
            value=cyclic_refs,
        )

    def transform(node: Any, ptr: str) -> Any:
        _check_deadline(deadline)
        if not isinstance(node, dict):
            return copy.deepcopy(node)

        out: dict[str, Any] = {}
        raw = copy.deepcopy(node)

        # Handle $ref (check external).
        if "$ref" in raw:
            _resolve_local_ref(root, raw["$ref"])
            # OpenAI allows $ref alongside limited keywords; keep pure $ref when possible.
            extras = [k for k in raw if k != "$ref"]
            out["$ref"] = raw["$ref"]
            for ek in extras:
                if ek in {"description", "title"}:
                    out[ek] = raw[ek]
                elif ek == "default":
                    _add_finding(
                        findings,
                        pointer=_join_pointer(ptr, ek),
                        keyword=ek,
                        status="rejected_400",
                        action="stripped",
                        message="OpenAI strict: true rejects 'default' keyword.",
                        value=raw[ek],
                    )
                    _add_post_val(post_val, pointer=_join_pointer(ptr, ek), keyword=ek, value=raw[ek], reason="rejected_400_on_openai_strict")
                else:
                    _add_finding(
                        findings,
                        pointer=_join_pointer(ptr, ek),
                        keyword=ek,
                        status="rejected_400",
                        action="stripped",
                        message=f"Keyword '{ek}' sibling to '$ref' is stripped for OpenAI strict: true compatibility.",
                        value=raw[ek],
                    )
            return out

        # Handle allOf flattening before checking object fields.
        if "allOf" in raw:
            branches = raw.pop("allOf")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "allOf"),
                keyword="allOf",
                status="rejected_400",
                action="flattened",
                message="OpenAI strict: true rejects 'allOf'. Attempted static flattening.",
            )
            if isinstance(branches, list):
                merged, err = _flatten_allof(root, branches)
                if merged is not None:
                    raw_props = dict(merged.get("properties", {}))
                    raw_props.update(raw.get("properties", {}))
                    raw["type"] = "object"
                    raw["properties"] = raw_props
                    combined_req = list(dict.fromkeys(list(merged.get("required", [])) + list(raw.get("required", []))))
                    if combined_req:
                        raw["required"] = combined_req
                else:
                    _add_finding(
                        findings,
                        pointer=_join_pointer(ptr, "allOf"),
                        keyword="allOf",
                        status="rejected_400",
                        action="manual_refactor_required",
                        message=f"Could not automatically flatten allOf: {err}",
                    )
                    _add_post_val(post_val, pointer=_join_pointer(ptr, "allOf"), keyword="allOf", value=branches, reason="unflattened_allOf")

        # Handle oneOf -> anyOf.
        if "oneOf" in raw:
            branches = raw.pop("oneOf")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "oneOf"),
                keyword="oneOf",
                status="rejected_400",
                action="rewritten_to_anyOf",
                message="OpenAI strict: true rejects 'oneOf'. Rewritten to 'anyOf'; mutual exclusivity MUST be checked client-side.",
            )
            _add_post_val(
                post_val,
                pointer=_join_pointer(ptr, "oneOf"),
                keyword="oneOf",
                value="exclusive_single_branch_match",
                reason="rewritten_to_anyOf_loses_exclusivity",
            )
            raw["anyOf"] = branches

        # Handle const -> single-item enum.
        if "const" in raw:
            val = raw.pop("const")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "const"),
                keyword="const",
                status="rewritten",
                action="rewritten_to_enum",
                message="Rewrote 'const' to single-value 'enum' for OpenAI strict compatibility.",
                value=val,
            )
            raw["enum"] = [val]

        for k, v in raw.items():
            child_ptr = _join_pointer(ptr, k)
            if k in {"$defs", "definitions"} and isinstance(v, dict):
                out["$defs" if k == "$defs" else "definitions"] = {
                    dk: transform(dv, _join_pointer(child_ptr, dk)) for dk, dv in v.items()
                }
            elif k == "properties" and isinstance(v, dict):
                out["properties"] = {
                    pk: transform(pv, _join_pointer(child_ptr, pk)) for pk, pv in v.items()
                }
            elif k == "items":
                out["items"] = transform(v, child_ptr)
            elif k == "prefixItems":
                _add_finding(
                    findings,
                    pointer=child_ptr,
                    keyword="prefixItems",
                    status="rejected_400",
                    action="stripped",
                    message="OpenAI strict: true does not support tuple 'prefixItems'.",
                    value=v,
                )
                _add_post_val(post_val, pointer=child_ptr, keyword="prefixItems", value=v, reason="rejected_400_on_openai_strict")
            elif k == "anyOf" and isinstance(v, list):
                out["anyOf"] = [transform(item, _join_pointer(child_ptr, str(i))) for i, item in enumerate(v)]
            elif k == "additionalProperties":
                if v is not False:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="additionalProperties",
                        status="rejected_400",
                        action="rewritten_to_false",
                        message="OpenAI strict: true requires 'additionalProperties: false' on every object.",
                        value=v,
                    )
                    _add_post_val(
                        post_val,
                        pointer=child_ptr,
                        keyword="additionalProperties",
                        value=v,
                        reason="map_or_open_object_restricted_to_closed_object",
                    )
                out["additionalProperties"] = False
            elif k in OPENAI_REJECTED_VALUE_KEYWORDS:
                _add_finding(
                    findings,
                    pointer=child_ptr,
                    keyword=k,
                    status="rejected_400",
                    action="stripped",
                    message=f"OpenAI strict: true rejects unsupported keyword '{k}'. Enforced only in client-side post-validation.",
                    value=v,
                )
                _add_post_val(
                    post_val,
                    pointer=child_ptr,
                    keyword=k,
                    value=v,
                    reason="rejected_400_on_openai_strict",
                )
            else:
                out[k] = v

        # Enforce object invariants: additionalProperties: false & all keys required.
        node_type = out.get("type")
        is_object = node_type == "object" or (isinstance(node_type, list) and "object" in node_type) or "properties" in out
        if is_object:
            if "additionalProperties" not in out:
                _add_finding(
                    findings,
                    pointer=ptr or "/",
                    keyword="additionalProperties",
                    status="rejected_400",
                    action="added_false",
                    message="Object omitted 'additionalProperties: false', which OpenAI strict: true requires.",
                )
                out["additionalProperties"] = False

            props = out.get("properties")
            if isinstance(props, dict) and props:
                existing_req = list(out.get("required", []))
                all_keys = list(props.keys())
                missing_req = [pk for pk in all_keys if pk not in existing_req]
                if missing_req:
                    for pk in missing_req:
                        prop_schema = props[pk]
                        _add_finding(
                            findings,
                            pointer=_join_pointer(_join_pointer(ptr, "properties"), pk),
                            keyword="required",
                            status="rejected_400",
                            action="added_required_and_nullable",
                            message=f"Optional property '{pk}' must appear in 'required' and allow null under OpenAI strict: true.",
                        )
                        if isinstance(prop_schema, dict) and not _schema_is_nullable(prop_schema):
                            pt = prop_schema.get("type")
                            if isinstance(pt, str) and "$ref" not in prop_schema and "anyOf" not in prop_schema and "enum" not in prop_schema:
                                prop_schema["type"] = [pt, "null"]
                            elif isinstance(pt, list) and "null" not in pt and "$ref" not in prop_schema and "anyOf" not in prop_schema and "enum" not in prop_schema:
                                prop_schema["type"] = [*pt, "null"]
                            else:
                                props[pk] = {"anyOf": [prop_schema, {"type": "null"}]}
                        _add_post_val(
                            post_val,
                            pointer=_join_pointer(_join_pointer(ptr, "properties"), pk),
                            keyword="optional_to_nullable",
                            value="convert_null_back_to_omitted_if_needed",
                            reason="openai_strict_requires_all_keys",
                        )
                    out["required"] = all_keys
                elif "required" not in out:
                    out["required"] = []
        return out

    compiled = transform(root, "")
    return {
        "target": "openai-strict",
        "profile_version": PROFILE_VERSION,
        "source_compatible_as_is": not any(f["status"] == "rejected_400" for f in findings),
        "compiled_schema": compiled,
        "findings": findings,
        "post_validation_required": post_val,
        "metrics": {"object_nesting_depth": nesting_depth, "total_properties": total_props},
    }


def _compile_anthropic_tools(
    root: dict[str, Any],
    deadline: float,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    post_val: list[dict[str, Any]] = []
    cyclic_refs = _detect_recursive_refs(root)

    if cyclic_refs:
        _add_finding(
            findings,
            pointer="/$defs",
            keyword="$ref_recursion",
            status="rejected_400",
            action="manual_refactor_required",
            message=f"Anthropic rejects recursive $defs/$ref schemas with HTTP 400: {cyclic_refs}.",
            value=cyclic_refs,
        )

    def transform(node: Any, ptr: str) -> Any:
        _check_deadline(deadline)
        if not isinstance(node, dict):
            return copy.deepcopy(node)

        raw = copy.deepcopy(node)
        out: dict[str, Any] = {}

        if "$ref" in raw:
            _resolve_local_ref(root, raw["$ref"])
            out["$ref"] = raw["$ref"]
            for ek, ev in raw.items():
                if ek != "$ref":
                    out[ek] = ev
            return out

        # Check sibling anyOf/oneOf alongside type or properties.
        if ("anyOf" in raw or "oneOf" in raw) and any(k in raw for k in ("type", "properties")):
            _add_finding(
                findings,
                pointer=ptr or "/",
                keyword="anyOf_sibling_type_or_properties",
                status="rejected_400",
                action="manual_refactor_required",
                message="Anthropic rejects 'anyOf' (or converted 'oneOf') placed on the same schema node alongside 'type' or 'properties'.",
            )

        # Check allOf constraints: >=2 subschemas where any directly has $ref, anyOf, or allOf; or conflicting types.
        if "allOf" in raw and isinstance(raw["allOf"], list):
            branches = raw["allOf"]
            has_nested = len(branches) >= 2 and any(
                isinstance(b, dict) and any(nk in b for nk in ("$ref", "anyOf", "allOf"))
                for b in branches
            )
            types_seen = {
                b.get("type") for b in branches if isinstance(b, dict) and isinstance(b.get("type"), str)
            }
            if has_nested or len(types_seen) > 1:
                reason = (
                    "conflicting types across allOf branches"
                    if len(types_seen) > 1
                    else "allOf with >=2 subschemas where one directly contains $ref, anyOf, or allOf"
                )
                _add_finding(
                    findings,
                    pointer=_join_pointer(ptr, "allOf"),
                    keyword="allOf",
                    status="rejected_400",
                    action="flattened_or_manual",
                    message=f"Anthropic rejects this allOf ({reason}).",
                )
                merged, err = _flatten_allof(root, branches)
                if merged is not None:
                    raw.pop("allOf")
                    merged_props = dict(merged.get("properties", {}))
                    merged_props.update(raw.get("properties", {}))
                    raw["type"] = "object"
                    raw["properties"] = merged_props
                    combined_req = list(dict.fromkeys(list(merged.get("required", [])) + list(raw.get("required", []))))
                    if combined_req:
                        raw["required"] = combined_req
                else:
                    _add_post_val(post_val, pointer=_join_pointer(ptr, "allOf"), keyword="allOf", value=branches, reason=err or reason)

        if "oneOf" in raw:
            branches = raw.pop("oneOf")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "oneOf"),
                keyword="oneOf",
                status="rejected_400",
                action="rewritten_to_anyOf",
                message="Anthropic rejects 'oneOf' with HTTP 400 (use 'anyOf'). Exclusivity must be enforced client-side.",
            )
            _add_post_val(
                post_val,
                pointer=_join_pointer(ptr, "oneOf"),
                keyword="oneOf",
                value="exclusive_single_branch_match",
                reason="rewritten_to_anyOf_loses_exclusivity",
            )
            raw["anyOf"] = branches

        for k, v in raw.items():
            child_ptr = _join_pointer(ptr, k)
            if k in {"$defs", "definitions"} and isinstance(v, dict):
                out[k] = {dk: transform(dv, _join_pointer(child_ptr, dk)) for dk, dv in v.items()}
            elif k == "properties" and isinstance(v, dict):
                out["properties"] = {pk: transform(pv, _join_pointer(child_ptr, pk)) for pk, pv in v.items()}
            elif k == "items":
                out["items"] = transform(v, child_ptr)
            elif k == "anyOf" and isinstance(v, list):
                out["anyOf"] = [transform(item, _join_pointer(child_ptr, str(i))) for i, item in enumerate(v)]
            elif k == "allOf" and isinstance(v, list):
                out["allOf"] = [transform(item, _join_pointer(child_ptr, str(i))) for i, item in enumerate(v)]
            elif k == "additionalProperties":
                if v is not False:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="additionalProperties",
                        status="rejected_400",
                        action="rewritten_to_false",
                        message="Anthropic requires 'additionalProperties: false' on every object.",
                        value=v,
                    )
                    _add_post_val(post_val, pointer=child_ptr, keyword="additionalProperties", value=v, reason="anthropic_requires_false")
                out["additionalProperties"] = False
            elif k == "minItems":
                if isinstance(v, int) and not isinstance(v, bool) and v in (0, 1):
                    out[k] = v
                else:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="minItems",
                        status="rejected_400",
                        action="stripped",
                        message="Anthropic supports 'minItems' only for values 0 or 1; other integers return HTTP 400.",
                        value=v,
                    )
                    _add_post_val(post_val, pointer=child_ptr, keyword="minItems", value=v, reason="anthropic_only_allows_minItems_0_or_1")
            elif k == "format":
                if isinstance(v, str) and v in ANTHROPIC_SUPPORTED_FORMATS:
                    out[k] = v
                else:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="format",
                        status="rejected_400",
                        action="stripped",
                        message=f"Anthropic format '{v}' is not in the supported format allowlist.",
                        value=v,
                    )
                    _add_post_val(post_val, pointer=child_ptr, keyword="format", value=v, reason="unsupported_format_on_anthropic")
            elif k == "enum":
                if isinstance(v, list) and all(_is_scalar(item) for item in v):
                    out[k] = v
                else:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="enum",
                        status="rejected_400",
                        action="stripped",
                        message="Anthropic rejects non-scalar values (objects/arrays) inside 'enum'.",
                        value=v,
                    )
                    _add_post_val(post_val, pointer=child_ptr, keyword="enum", value=v, reason="non_scalar_enum_on_anthropic")
            elif k == "const":
                if _is_scalar(v):
                    out[k] = v
                else:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="const",
                        status="rejected_400",
                        action="stripped",
                        message="Anthropic rejects non-scalar values inside 'const'.",
                        value=v,
                    )
                    _add_post_val(post_val, pointer=child_ptr, keyword="const", value=v, reason="non_scalar_const_on_anthropic")
            elif k in ANTHROPIC_SILENTLY_IGNORED_KEYWORDS:
                _add_finding(
                    findings,
                    pointer=child_ptr,
                    keyword=k,
                    status="silently_ignored",
                    action="kept_with_warning",
                    message=f"Anthropic accepts '{k}' without HTTP 400 but does NOT enforce it during constrained decoding.",
                    value=v,
                )
                out[k] = v
                _add_post_val(post_val, pointer=child_ptr, keyword=k, value=v, reason="silently_ignored_by_anthropic")
            elif k in ANTHROPIC_REJECTED_VALUE_KEYWORDS:
                _add_finding(
                    findings,
                    pointer=child_ptr,
                    keyword=k,
                    status="rejected_400",
                    action="stripped",
                    message=f"Anthropic rejects '{k}' with HTTP 400. Must be enforced in client-side validation.",
                    value=v,
                )
                _add_post_val(post_val, pointer=child_ptr, keyword=k, value=v, reason="rejected_400_on_anthropic")
            elif k == "pattern":
                out[k] = v
                # Flag lookaheads/backreferences as restricted-regex caveat.
                if isinstance(v, str) and re.search(r"\(\?[=!<]|\\[1-9]", v):
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="pattern",
                        status="rejected_400",
                        action="stripped",
                        message="Regex contains lookaround/backreference features unsupported by Anthropic's restricted grammar compiler.",
                        value=v,
                    )
                    out.pop("pattern", None)
                    _add_post_val(post_val, pointer=child_ptr, keyword="pattern", value=v, reason="unsupported_regex_feature_on_anthropic")
            else:
                out[k] = v

        node_type = out.get("type")
        is_object = node_type == "object" or (isinstance(node_type, list) and "object" in node_type) or "properties" in out
        if is_object and "additionalProperties" not in out:
            _add_finding(
                findings,
                pointer=ptr or "/",
                keyword="additionalProperties",
                status="rejected_400",
                action="added_false",
                message="Object omitted 'additionalProperties: false', which Anthropic requires.",
            )
            out["additionalProperties"] = False
        return out

    compiled = transform(root, "")
    return {
        "target": "anthropic-tools",
        "profile_version": PROFILE_VERSION,
        "source_compatible_as_is": not any(
            f["status"] in ("rejected_400", "silently_ignored") for f in findings
        ),
        "compiled_schema": compiled,
        "findings": findings,
        "post_validation_required": post_val,
    }


def _compile_gemini_response_schema(
    root: dict[str, Any],
    deadline: float,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    post_val: list[dict[str, Any]] = []

    def transform(node: Any, ptr: str) -> Any:
        _check_deadline(deadline)
        if not isinstance(node, dict):
            return copy.deepcopy(node)

        raw = copy.deepcopy(node)
        out: dict[str, Any] = {}

        if "$ref" in raw:
            _resolve_local_ref(root, raw["$ref"])
            out["$ref"] = raw["$ref"]
            for ek, ev in raw.items():
                if ek != "$ref":
                    out[ek] = ev
            return out

        if ("anyOf" in raw or "oneOf" in raw) and "type" in raw:
            comb = "anyOf" if "anyOf" in raw else "oneOf"
            _add_finding(
                findings,
                pointer=ptr or "/",
                keyword=f"{comb}_sibling_type",
                status="silently_ignored",
                action="kept_with_warning",
                message=f"Gemini ignores '{comb}' when placed alongside sibling 'type' on the same node.",
            )
            _add_post_val(
                post_val,
                pointer=ptr or "/",
                keyword=f"{comb}_sibling_type",
                value=raw[comb],
                reason="silently_ignored_by_gemini",
            )

        if "allOf" in raw:
            branches = raw.pop("allOf")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "allOf"),
                keyword="allOf",
                status="silently_ignored",
                action="flattened_or_flagged",
                message="Gemini ignores 'allOf' during schema compilation. Attempted static flattening.",
            )
            if isinstance(branches, list):
                merged, err = _flatten_allof(root, branches)
                if merged is not None:
                    merged_props = dict(merged.get("properties", {}))
                    merged_props.update(raw.get("properties", {}))
                    raw["type"] = "object"
                    raw["properties"] = merged_props
                    combined_req = list(dict.fromkeys(list(merged.get("required", [])) + list(raw.get("required", []))))
                    if combined_req:
                        raw["required"] = combined_req
                else:
                    _add_post_val(post_val, pointer=_join_pointer(ptr, "allOf"), keyword="allOf", value=branches, reason=f"silently_ignored_by_gemini: {err}")

        if "oneOf" in raw:
            branches = raw.pop("oneOf")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "oneOf"),
                keyword="oneOf",
                status="treated_as_anyof",
                action="rewritten_to_anyOf",
                message="Gemini treats 'oneOf' identically to 'anyOf' (mutual exclusivity is NOT enforced).",
            )
            _add_post_val(
                post_val,
                pointer=_join_pointer(ptr, "oneOf"),
                keyword="oneOf",
                value="exclusive_single_branch_match",
                reason="treated_as_anyof_by_gemini",
            )
            raw["anyOf"] = branches

        if "const" in raw:
            val = raw.pop("const")
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "const"),
                keyword="const",
                status="rewritten",
                action="rewritten_to_enum",
                message="Folded 'const' into single-item 'enum' for Gemini portability.",
                value=val,
            )
            raw["enum"] = [val]

        for k, v in raw.items():
            child_ptr = _join_pointer(ptr, k)
            if k in {"$defs", "definitions"} and isinstance(v, dict):
                out[k] = {dk: transform(dv, _join_pointer(child_ptr, dk)) for dk, dv in v.items()}
            elif k == "properties" and isinstance(v, dict):
                out["properties"] = {pk: transform(pv, _join_pointer(child_ptr, pk)) for pk, pv in v.items()}
            elif k == "items":
                out["items"] = transform(v, child_ptr)
            elif k == "prefixItems" and isinstance(v, list):
                out["prefixItems"] = [transform(item, _join_pointer(child_ptr, str(i))) for i, item in enumerate(v)]
            elif k == "anyOf" and isinstance(v, list):
                out["anyOf"] = [transform(item, _join_pointer(child_ptr, str(i))) for i, item in enumerate(v)]
            elif k == "format":
                if isinstance(v, str) and v in GEMINI_SUPPORTED_FORMATS:
                    out[k] = v
                else:
                    _add_finding(
                        findings,
                        pointer=child_ptr,
                        keyword="format",
                        status="silently_ignored",
                        action="kept_with_warning",
                        message=f"Gemini Interactions API docs only list {sorted(GEMINI_SUPPORTED_FORMATS)} string formats; '{v}' should be validated client-side.",
                        value=v,
                    )
                    out[k] = v
                    _add_post_val(post_val, pointer=child_ptr, keyword="format", value=v, reason="not_guaranteed_on_gemini")
            elif k in GEMINI_SILENTLY_IGNORED_KEYWORDS:
                _add_finding(
                    findings,
                    pointer=child_ptr,
                    keyword=k,
                    status="silently_ignored",
                    action="kept_with_warning",
                    message=f"Gemini does NOT enforce '{k}' during constrained decoding and ignores it silently.",
                    value=v,
                )
                out[k] = v
                _add_post_val(post_val, pointer=child_ptr, keyword=k, value=v, reason="silently_ignored_by_gemini")
            elif k in GEMINI_UNSUPPORTED_OR_STRIPPED:
                _add_finding(
                    findings,
                    pointer=child_ptr,
                    keyword=k,
                    status="silently_ignored",
                    action="stripped",
                    message=f"Keyword '{k}' is outside Gemini's documented subset and should be validated client-side.",
                    value=v,
                )
                _add_post_val(post_val, pointer=child_ptr, keyword=k, value=v, reason="outside_gemini_documented_subset")
            else:
                out[k] = v

        return out

    compiled = transform(root, "")
    return {
        "target": "gemini-response-schema",
        "profile_version": PROFILE_VERSION,
        "source_compatible_as_is": not any(
            f["status"] in ("rejected_400", "silently_ignored", "treated_as_anyof") for f in findings
        ),
        "compiled_schema": compiled,
        "findings": findings,
        "post_validation_required": post_val,
    }


def _compile_mcp_tool_input(
    root: dict[str, Any],
    deadline: float,
) -> dict[str, Any]:
    _check_deadline(deadline)
    findings: list[dict[str, Any]] = []
    post_val: list[dict[str, Any]] = []

    if root.get("type") != "object":
        _add_finding(
            findings,
            pointer="/",
            keyword="type",
            status="rejected_400",
            action="manual_refactor_required",
            message="MCP tool inputSchema MUST be a JSON Schema object with type='object'.",
            value=root.get("type"),
        )

    if root.get("type") == "object" and not root.get("properties") and root.get("additionalProperties") is not False:
        _add_finding(
            findings,
            pointer="/",
            keyword="additionalProperties",
            status="caveat",
            action="recommended_false",
            message="For zero-argument MCP tools, the spec recommends 'additionalProperties: false'.",
        )

    def scan(node: Any, ptr: str) -> None:
        _check_deadline(deadline)
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            _resolve_local_ref(root, node["$ref"])
        if "definitions" in node and "$defs" not in root:
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "definitions"),
                keyword="definitions",
                status="caveat",
                action="prefer_$defs",
                message="MCP defaults to JSON Schema Draft 2020-12 when '$schema' is omitted; prefer '$defs' over Draft-07 'definitions'.",
            )
        if "items" in node and isinstance(node["items"], list):
            _add_finding(
                findings,
                pointer=_join_pointer(ptr, "items"),
                keyword="items",
                status="caveat",
                action="prefer_prefixItems",
                message="Tuple 'items' array is Draft-07 syntax; Draft 2020-12 uses 'prefixItems'.",
            )
        for k, v in node.items():
            child_ptr = _join_pointer(ptr, k)
            if isinstance(v, dict):
                scan(v, child_ptr)
            elif isinstance(v, list):
                for i, item in enumerate(v):
                    if isinstance(item, dict):
                        scan(item, _join_pointer(child_ptr, str(i)))

    scan(root, "")
    return {
        "target": "mcp-tool-input",
        "profile_version": PROFILE_VERSION,
        "source_compatible_as_is": not any(f["status"] == "rejected_400" for f in findings),
        "compiled_schema": copy.deepcopy(root),
        "findings": findings,
        "post_validation_required": post_val,
    }


def _synthesize_from_pattern(pattern: str, min_len: int = 1, max_len: int | None = None) -> str | None:
    """Deterministically generate one short string matching a simple regex subset.

    Supports literals, escapes (``\\d``, ``\\w``, ``\\s``, punctuation), character
    classes (``[A-Z]``, ``[0-9]``, ``[a-z]``), quantifiers (``{n}``, ``{m,n}``,
    ``+``, ``*``, ``?``), and ``^``/``$`` anchors. Always verifies with
    ``re.search`` and returns ``None`` for unsupported constructs (groups,
    alternations, lookarounds, backreferences).
    """
    if not isinstance(pattern, str) or len(pattern) > 200:
        return None
    body = pattern
    if body.startswith("^"):
        body = body[1:]
    if body.endswith("$") and not body.endswith(r"\$"):
        body = body[:-1]

    out: list[str] = []
    i = 0
    total_cap = max(max_len, 64) if isinstance(max_len, int) else 64
    while i < len(body) and len(out) <= total_cap:
        ch = body[i]
        if ch in "()|":
            return None
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            atom = {"d": "0", "w": "A", "s": " "}.get(nxt, nxt)
            i += 2
        elif ch == "[":
            end = body.find("]", i + 1)
            if end == -1 or (i + 1 < len(body) and body[i + 1] == "^"):
                return None
            cls_inner = body[i + 1 : end]
            if not cls_inner:
                return None
            atom = cls_inner[0]
            if atom == "\\" and len(cls_inner) >= 2:
                atom = {"d": "0", "w": "A", "s": " "}.get(cls_inner[1], cls_inner[1])
            i = end + 1
        elif ch == ".":
            atom = "a"
            i += 1
        elif ch in "^$+*?{}":
            return None
        else:
            atom = ch
            i += 1

        repeat = 1
        if i < len(body):
            q = body[i]
            if q == "{":
                qend = body.find("}", i + 1)
                if qend == -1:
                    return None
                spec = body[i + 1 : qend]
                m = re.fullmatch(r"(\d+)(?:,(\d*))?", spec)
                if not m:
                    return None
                repeat = min(int(m.group(1)), 32)
                i = qend + 1
            elif q == "+":
                repeat = 1
                i += 1
            elif q in "*?":
                repeat = 0
                i += 1
        out.extend([atom] * repeat)

    cand = "".join(out)
    if len(cand) < max(min_len, 0) or (isinstance(max_len, int) and len(cand) > max_len):
        return None
    try:
        return cand if re.search(pattern, cand) is not None else None
    except re.error:
        return None


def _synthesize_valid_value(
    root: dict[str, Any],
    node: Any,
    active_refs: frozenset[str] = frozenset(),
    depth: int = 0,
) -> Any:
    """Build a minimal deterministic sample instance satisfying ``node`` (best-effort)."""
    if depth > 12 or not isinstance(node, dict):
        return None
    if "$ref" in node and isinstance(node["$ref"], str):
        ref = node["$ref"]
        if ref in active_refs:
            return None
        target = _resolve_local_ref(root, ref)
        return _synthesize_valid_value(root, target, active_refs | {ref}, depth + 1)
    if "const" in node:
        return copy.deepcopy(node["const"])
    if "enum" in node and isinstance(node["enum"], list) and node["enum"]:
        return copy.deepcopy(node["enum"][0])
    for comb in ("anyOf", "oneOf"):
        if isinstance(node.get(comb), list) and node[comb]:
            return _synthesize_valid_value(root, node[comb][0], active_refs, depth + 1)
    if "allOf" in node and isinstance(node["allOf"], list):
        merged, err = _flatten_allof(root, node["allOf"], active_refs)
        if merged is not None:
            return _synthesize_valid_value(root, merged, active_refs, depth + 1)

    t = node.get("type")
    if isinstance(t, list) and t:
        t = next((item for item in t if item != "null"), t[0])
    if t == "null":
        return None
    if t == "boolean":
        return True
    if t == "integer":
        val = int(node.get("minimum", 0))
        if "exclusiveMinimum" in node and val <= node["exclusiveMinimum"]:
            val = int(math.floor(node["exclusiveMinimum"])) + 1
        if "multipleOf" in node and isinstance(node["multipleOf"], int) and node["multipleOf"] > 0:
            rem = val % node["multipleOf"]
            if rem != 0:
                val += node["multipleOf"] - rem
        return val
    if t == "number":
        val_f = float(node.get("minimum", 0))
        if "exclusiveMinimum" in node and val_f <= node["exclusiveMinimum"]:
            val_f = float(node["exclusiveMinimum"]) + 1.0
        return val_f
    if t == "string":
        fmt = node.get("format")
        if fmt == "uuid":
            return "123e4567-e89b-12d3-a456-426614174000"
        if fmt == "email":
            return "a@b.com"
        if fmt == "date":
            return "2027-01-02"
        if fmt == "date-time":
            return "2027-01-02T00:00:00Z"
        if fmt == "uri":
            return "https://example.com"
        min_len = int(node.get("minLength", 1)) if isinstance(node.get("minLength"), int) else 1
        max_len = node.get("maxLength") if isinstance(node.get("maxLength"), int) else None
        if isinstance(node.get("pattern"), str):
            matched = _synthesize_from_pattern(node["pattern"], min_len=min_len, max_len=max_len)
            if matched is not None:
                return matched
        return "a" * max(min_len, 1)
    if t == "array":
        min_items = int(node.get("minItems", 0)) if isinstance(node.get("minItems"), int) else 0
        count = max(min_items, 0)
        items_schema = node.get("items")
        if count == 0:
            return []
        if isinstance(items_schema, dict):
            base = _synthesize_valid_value(root, items_schema, active_refs, depth + 1)
            if node.get("uniqueItems") and count > 1 and isinstance(base, (int, float)):
                return [base + i for i in range(count)]
            if node.get("uniqueItems") and count > 1 and isinstance(base, str):
                return [f"{base}{i}" for i in range(count)]
            return [copy.deepcopy(base) for _ in range(count)]
        return [i for i in range(count)]
    if t == "object" or "properties" in node:
        obj: dict[str, Any] = {}
        props = node.get("properties", {}) if isinstance(node.get("properties"), dict) else {}
        req = node.get("required", []) if isinstance(node.get("required"), list) else []
        for rk in req:
            if rk in props:
                obj[rk] = _synthesize_valid_value(root, props[rk], active_refs, depth + 1)
            else:
                obj[rk] = None
        min_props = node.get("minProperties")
        if isinstance(min_props, int) and len(obj) < min_props:
            for pk, pv in props.items():
                if pk not in obj:
                    obj[pk] = _synthesize_valid_value(root, pv, active_refs, depth + 1)
                    if len(obj) >= min_props:
                        break
        return obj
    return "x"


def _set_at_pointer(instance: Any, prop_path: list[str], value: Any) -> Any:
    """Place ``value`` into a copy of ``instance`` along object property keys."""
    if not prop_path:
        return value
    out = copy.deepcopy(instance) if isinstance(instance, dict) else {}
    cur = out
    for key in prop_path[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[prop_path[-1]] = value
    return out


def _pointer_to_property_path(pointer: str) -> list[str] | None:
    """Convert schema JSON Pointer like ``/properties/a/properties/b/minLength`` to ``['a', 'b']``."""
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.strip("/").split("/") if p]
    if not parts:
        return []
    # Strip trailing constraint keyword.
    parts = parts[:-1]
    prop_path: list[str] = []
    i = 0
    while i < len(parts):
        if parts[i] == "properties" and i + 1 < len(parts):
            prop_path.append(parts[i + 1])
            i += 2
        else:
            # Inside $defs/anyOf/oneOf/items/allOf — cannot map cleanly to flat path.
            return None
    return prop_path


def _find_oneof_overlap_witness(root: dict[str, Any], branches: list[Any]) -> Any | None:
    """Find a concrete JSON object matching >=2 branches of a ``oneOf``."""
    candidates: list[Any] = [
        {"x": 1},
        1,
        0,
        True,
        "a",
        [],
        {},
    ]
    # Also synthesize candidate from each branch and merge pairwise object dicts.
    branch_samples: list[Any] = []
    for br in branches:
        if isinstance(br, dict):
            s = _synthesize_valid_value(root, br)
            candidates.append(s)
            branch_samples.append(s)
    for i in range(len(branch_samples)):
        for j in range(i + 1, len(branch_samples)):
            a, b = branch_samples[i], branch_samples[j]
            if isinstance(a, dict) and isinstance(b, dict):
                merged = dict(a)
                merged.update(b)
                candidates.append(merged)

    orig_validator = Draft202012Validator({"oneOf": branches})
    anyof_validator = Draft202012Validator({"anyOf": branches})
    # Include root $defs if present.
    defs_wrapper = {k: root[k] for k in ("$defs", "definitions") if k in root}
    if defs_wrapper:
        orig_validator = Draft202012Validator({**defs_wrapper, "oneOf": branches})
        anyof_validator = Draft202012Validator({**defs_wrapper, "anyOf": branches})

    for cand in candidates:
        if anyof_validator.is_valid(cand) and not orig_validator.is_valid(cand):
            return cand
    return None


def _strip_keyword_at_pointer(schema: dict[str, Any], pointer: str) -> dict[str, Any]:
    """Return a deep copy of ``schema`` with the constraint at ``pointer`` removed/relaxed."""
    clone = copy.deepcopy(schema)
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.strip("/").split("/") if p]
    if not parts:
        return clone
    parent: Any = clone
    for seg in parts[:-1]:
        if isinstance(parent, dict) and seg in parent:
            parent = parent[seg]
        elif isinstance(parent, list) and seg.isdigit() and int(seg) < len(parent):
            parent = parent[int(seg)]
        else:
            return clone
    leaf = parts[-1]
    if isinstance(parent, dict) and leaf in parent:
        if leaf == "oneOf":
            parent["anyOf"] = parent.pop("oneOf")
        else:
            del parent[leaf]
    return clone


def _candidate_bad_value(root: dict[str, Any], keyword: str, val: Any, node: dict[str, Any]) -> Any:
    if keyword == "minLength" and isinstance(val, int) and val > 0:
        return "a" * (val - 1)
    if keyword == "maxLength" and isinstance(val, int) and val >= 0:
        return "a" * (val + 1)
    if keyword == "minimum" and isinstance(val, (int, float)):
        return val - 1
    if keyword == "maximum" and isinstance(val, (int, float)):
        return val + 1
    if keyword == "exclusiveMinimum" and isinstance(val, (int, float)):
        return val
    if keyword == "exclusiveMaximum" and isinstance(val, (int, float)):
        return val
    if keyword == "multipleOf" and isinstance(val, (int, float)) and val > 0:
        return val + (0.5 if isinstance(val, int) and node.get("type") != "integer" else 1)
    if keyword == "pattern" and isinstance(val, str):
        for probe in ("__invalid_pattern__", "!!!", ""):
            try:
                if re.search(val, probe) is None:
                    return probe
            except re.error:
                return probe
    if keyword == "minItems" and isinstance(val, int) and val > 0:
        return []
    if keyword == "maxItems" and isinstance(val, int) and val >= 0:
        elem = _synthesize_valid_value(root, node.get("items", {"type": "string"}))
        return [copy.deepcopy(elem) for _ in range(val + 1)]
    if keyword == "uniqueItems" and val is True:
        elem = _synthesize_valid_value(root, node.get("items", {"type": "string"}))
        return [copy.deepcopy(elem), copy.deepcopy(elem)]
    if keyword == "minProperties" and isinstance(val, int) and val > 0:
        return {}
    if keyword == "maxProperties" and isinstance(val, int) and val >= 0:
        base = _synthesize_valid_value(root, {**node, "maxProperties": val + 5})
        if not isinstance(base, dict):
            base = {}
        idx = 0
        while len(base) <= val:
            key = f"_extra_{idx}"
            base[key] = "x"
            idx += 1
        return base
    if keyword == "contains":
        return []
    if keyword == "default":
        return None
    return _SENTINEL


_SENTINEL = object()


def _get_parent_node(root: dict[str, Any], pointer: str) -> dict[str, Any] | None:
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.strip("/").split("/") if p]
    parent: Any = root
    for seg in parts[:-1]:
        if isinstance(parent, dict) and seg in parent:
            parent = parent[seg]
        elif isinstance(parent, list) and seg.isdigit() and int(seg) < len(parent):
            parent = parent[int(seg)]
        else:
            return None
    return parent if isinstance(parent, dict) else None


def _generate_witnesses(
    root: dict[str, Any],
    findings: list[dict[str, Any]],
    input_dialect: str = "draft-2020-12",
) -> list[dict[str, Any]]:
    """Generate and deterministically verify counterexample JSON payloads."""
    witnesses: list[dict[str, Any]] = []
    validator_cls = Draft7Validator if input_dialect == "draft-07" else Draft202012Validator
    orig_validator = validator_cls(root)
    base_instance = _synthesize_valid_value(root, root)

    for finding in findings:
        if len(witnesses) >= MAX_WITNESSES:
            break
        status = finding["status"]
        if status not in ("silently_ignored", "treated_as_anyof", "rejected_400"):
            continue
        keyword = finding["keyword"]
        pointer = finding["pointer"]
        if keyword in {"additionalProperties", "required", "$ref_recursion", "nesting_depth", "object_properties_limit", "type", "anyOf_sibling_type", "anyOf_sibling_type_or_properties", "format"}:
            continue

        relaxed_schema = _strip_keyword_at_pointer(root, pointer)
        try:
            relaxed_validator = validator_cls(relaxed_schema)
        except SchemaError:
            continue

        candidate: Any = _SENTINEL
        if keyword == "oneOf":
            parent = _get_parent_node(root, pointer)
            if parent and isinstance(parent.get("oneOf"), list):
                found = _find_oneof_overlap_witness(root, parent["oneOf"])
                if found is not None:
                    prop_path = _pointer_to_property_path(pointer)
                    if prop_path is not None:
                        candidate = _set_at_pointer(base_instance, prop_path, found)
        elif keyword == "allOf":
            parent = _get_parent_node(root, pointer)
            prop_path = _pointer_to_property_path(pointer)
            if parent and isinstance(parent.get("allOf"), list) and parent["allOf"] and prop_path is not None:
                first_branch = parent["allOf"][0]
                if isinstance(first_branch, dict):
                    partial = _synthesize_valid_value(root, first_branch)
                    candidate = _set_at_pointer(base_instance, prop_path, partial)
        else:
            parent = _get_parent_node(root, pointer)
            prop_path = _pointer_to_property_path(pointer)
            if parent is not None and prop_path is not None:
                bad_val = _candidate_bad_value(root, keyword, finding.get("value"), parent)
                if bad_val is not _SENTINEL:
                    candidate = _set_at_pointer(base_instance, prop_path, bad_val)

        if candidate is _SENTINEL:
            continue

        orig_errors = list(orig_validator.iter_errors(candidate))
        relaxed_ok = relaxed_validator.is_valid(candidate)
        if orig_errors and relaxed_ok:
            witnesses.append(
                {
                    "pointer": pointer,
                    "keyword": keyword,
                    "trigger_status": status,
                    "payload": candidate,
                    "fails_original": True,
                    "passes_relaxed_schema": True,
                    "original_error": orig_errors[0].message,
                }
            )

    return witnesses


def compile_and_audit_schema(
    schema: dict[str, Any] | str,
    targets: list[str] | None = None,
    generate_witnesses: bool = True,
) -> dict[str, Any]:
    """Compile and audit a JSON Schema across selected LLM/MCP provider profiles."""
    t0 = time.monotonic()
    deadline = t0 + MAX_WALL_TIME_S
    root, resolved_targets, metrics = _validate_and_measure_schema(schema, targets)

    compilers = {
        "openai-strict": _compile_openai_strict,
        "anthropic-tools": _compile_anthropic_tools,
        "gemini-response-schema": _compile_gemini_response_schema,
        "mcp-tool-input": _compile_mcp_tool_input,
    }

    results: dict[str, Any] = {}
    for target in resolved_targets:
        _check_deadline(deadline)
        entry = compilers[target](root, deadline)
        if generate_witnesses and target != "mcp-tool-input":
            entry["witnesses"] = _generate_witnesses(
                root, entry["findings"], input_dialect=metrics["input_dialect"]
            )
        else:
            entry["witnesses"] = []
        results[target] = entry

    return {
        "status": "ok",
        "profile_version": PROFILE_VERSION,
        "input_metrics": metrics,
        "targets_evaluated": resolved_targets,
        "results": results,
    }


def classify_schema_keyword(
    keyword: str,
    target: str,
    value: Any = None,
) -> dict[str, Any]:
    """Return the exact documented classification for a single keyword/construct on a target."""
    if not isinstance(keyword, str) or not keyword.strip():
        raise InputValidationError(
            error_type="invalid_keyword",
            field="keyword",
            message="keyword must be a non-empty string.",
            details={},
        )
    if target not in ALL_TARGETS:
        raise InputValidationError(
            error_type="unknown_target",
            field="target",
            message=f"Unknown target profile '{target}'.",
            details={"valid_targets": list(ALL_TARGETS)},
        )

    kw = keyword.strip()
    status = "unknown_or_unverified"
    note = "Keyword is not explicitly classified in this pinned profile."

    if target == "openai-strict":
        if kw in {"type", "properties", "required", "items", "enum", "anyOf", "$ref", "$defs", "definitions", "title", "description"}:
            status = "supported"
            note = "Supported under OpenAI strict: true (root must be object; all keys required; additionalProperties: false)."
        elif kw == "additionalProperties":
            status = "supported" if value is False else "rejected_400"
            note = "Must be explicitly set to false on every object."
        elif kw == "const":
            status = "rewritten"
            note = "Compile to single-item enum for strict: true compatibility."
        elif kw == "allOf":
            status = "rejected_400"
            note = "OpenAI strict: true rejects allOf; flatten object properties statically."
        elif kw == "oneOf":
            status = "rejected_400"
            note = "OpenAI strict: true rejects oneOf; use anyOf and check exclusivity client-side."
        elif kw == "prefixItems":
            status = "rejected_400"
            note = "Tuple prefixItems is not supported in OpenAI strict: true."
        elif kw in OPENAI_REJECTED_VALUE_KEYWORDS:
            status = "rejected_400"
            note = f"OpenAI strict: true rejects '{kw}'; enforce client-side."
        elif kw == "nesting_depth" and isinstance(value, (int, float)):
            status = "supported" if value <= OPENAI_MAX_NESTING_DEPTH else "rejected_400"
            note = f"OpenAI strict: true allows up to {OPENAI_MAX_NESTING_DEPTH} levels of nesting."
        elif kw == "recursive_defs":
            status = "supported"
            note = "Local recursive $defs/$ref supported within nesting/complexity caps."

    elif target == "anthropic-tools":
        if kw in {"type", "properties", "required", "items", "enum", "const", "anyOf", "$ref", "$defs", "definitions", "title", "description"}:
            status = "supported"
            note = "Supported (non-scalar enum/const and sibling anyOf+type/properties return 400)."
        elif kw == "additionalProperties":
            status = "supported" if value is False else "rejected_400"
            note = "Must be explicitly set to false on every object."
        elif kw == "minItems":
            if value is None:
                status = "partially_supported"
                note = "Supported ONLY for minItems=0 or 1; integers >1 return HTTP 400."
            elif isinstance(value, int) and not isinstance(value, bool) and value in (0, 1):
                status = "supported"
                note = f"minItems={value} is supported on Anthropic."
            else:
                status = "rejected_400"
                note = f"minItems={value} returns HTTP 400 on Anthropic (only 0 or 1 allowed)."
        elif kw == "format":
            if value is None:
                status = "partially_supported"
                note = f"Supported formats: {sorted(ANTHROPIC_SUPPORTED_FORMATS)}."
            elif value in ANTHROPIC_SUPPORTED_FORMATS:
                status = "supported"
                note = f"format='{value}' is supported on Anthropic."
            else:
                status = "rejected_400"
                note = f"format='{value}' is not in Anthropic's supported allowlist."
        elif kw == "pattern":
            status = "supported"
            note = "Supported with restricted regex grammar features (avoid lookarounds/backreferences)."
        elif kw == "allOf":
            status = "partially_supported"
            note = "Supported except conflicting types or >=2 subschemas containing $ref/anyOf/allOf."
        elif kw == "oneOf":
            status = "rejected_400"
            note = "Use anyOf instead; enforce mutual exclusivity client-side."
        elif kw == "recursive_defs":
            status = "rejected_400"
            note = "Recursive $defs/$ref schemas return HTTP 400 on Anthropic."
        elif kw in ANTHROPIC_SILENTLY_IGNORED_KEYWORDS:
            status = "silently_ignored"
            note = f"Accepted without HTTP 400 on Anthropic, but NOT enforced during decoding."
        elif kw in ANTHROPIC_REJECTED_VALUE_KEYWORDS:
            status = "rejected_400"
            note = f"Returns HTTP 400 on Anthropic; enforce client-side."

    elif target == "gemini-response-schema":
        if kw in {"type", "properties", "required", "additionalProperties", "items", "prefixItems", "enum", "minimum", "maximum", "minItems", "maxItems", "pattern", "anyOf", "$ref", "$defs", "definitions", "title", "description", "recursive_defs"}:
            status = "supported"
            note = "Supported in Gemini Interactions API response_format.schema (sibling type+anyOf ignored)."
        elif kw == "const":
            status = "rewritten"
            note = "Fold const into single-item enum for portability."
        elif kw == "format":
            if value is None:
                status = "partially_supported"
                note = f"Documented formats: {sorted(GEMINI_SUPPORTED_FORMATS)}."
            elif value in GEMINI_SUPPORTED_FORMATS:
                status = "supported"
                note = f"format='{value}' is documented as supported on Gemini."
            else:
                status = "silently_ignored"
                note = f"format='{value}' is not listed as enforced in Gemini Interactions docs."
        elif kw == "oneOf":
            status = "treated_as_anyof"
            note = "Accepted and treated identically to anyOf (mutual exclusivity NOT enforced)."
        elif kw in GEMINI_SILENTLY_IGNORED_KEYWORDS:
            status = "silently_ignored"
            note = f"Accepted without error on Gemini, but NOT enforced during constrained decoding."
        elif kw in GEMINI_UNSUPPORTED_OR_STRIPPED:
            status = "silently_ignored"
            note = f"Outside Gemini's documented subset; validate client-side."

    elif target == "mcp-tool-input":
        if kw == "type":
            status = "supported" if value in (None, "object") else "rejected_400"
            note = "MCP tool inputSchema root must be type='object'."
        elif kw in SUPPORTED_COMBINATOR_OR_META or kw in OPENAI_REJECTED_VALUE_KEYWORDS:
            status = "supported"
            note = "Valid in Draft 2020-12 (MCP default dialect); check downstream LLM host target profiles separately."

    return {
        "status": "ok",
        "profile_version": PROFILE_VERSION,
        "target": target,
        "keyword": kw,
        "value": value,
        "classification": status,
        "note": note,
    }


def list_provider_profiles() -> dict[str, Any]:
    """Return pinned provider profiles, source docs, limits, and caveats."""
    return {
        "status": "ok",
        "profile_version": PROFILE_VERSION,
        "bounds": {
            "max_schema_bytes": MAX_SCHEMA_BYTES,
            "max_depth": MAX_DEPTH,
            "max_nodes": MAX_NODES,
            "max_ref_expansions": MAX_REF_EXPANSIONS,
            "max_findings": MAX_FINDINGS,
            "max_witnesses": MAX_WITNESSES,
            "max_wall_time_s": MAX_WALL_TIME_S,
        },
        "profiles": copy.deepcopy(PROVIDER_PROFILES),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile and audit a JSON Schema across OpenAI strict, Anthropic, Gemini, and MCP profiles."
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Path to JSON Schema file.")
    parser.add_argument(
        "--targets",
        "-t",
        type=str,
        default="all",
        help="Comma-separated targets or 'all'.",
    )
    parser.add_argument("--no-witnesses", action="store_true", help="Skip counterexample witness generation.")
    args = parser.parse_args(argv)

    try:
        raw_text = args.input.read_text(encoding="utf-8")
        targets = None if args.targets.strip() == "all" else [t.strip() for t in args.targets.split(",") if t.strip()]
        result = compile_and_audit_schema(
            raw_text,
            targets=targets,
            generate_witnesses=not args.no_witnesses,
        )
        print(json.dumps(result, indent=2))
        return 0
    except InputValidationError as exc:
        print(json.dumps(exc.to_dict(), indent=2))
        return 2
    except OSError as exc:
        err = InputValidationError("io_error", "input", str(exc), {})
        print(json.dumps(err.to_dict(), indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
