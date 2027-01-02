"""FastMCP server exposing schema-portability-compiler tools.

All operations are local, read-only, deterministic, and bounded (no network
access, external ``$ref`` forbidden, explicit size/depth/node/time caps).
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

import compiler

mcp = FastMCP("schema-portability-compiler")


@mcp.tool()
def compile_and_audit_schema(
    schema: dict[str, Any] | str,
    targets: list[str] | None = None,
    generate_witnesses: bool = True,
) -> dict[str, Any]:
    """Compile a JSON Schema for OpenAI strict, Anthropic, Gemini, and MCP profiles.

    Reports rejected_400, silently_ignored, treated_as_anyof, and rewritten
    constructs with JSON Pointer paths, emits Draft-2020-12-verified
    counterexample witnesses proving silent-drop divergence, and returns a
    client-side post-validation checklist.
    """
    try:
        return compiler.compile_and_audit_schema(
            schema=schema,
            targets=targets,
            generate_witnesses=generate_witnesses,
        )
    except compiler.InputValidationError as exc:
        return exc.to_dict()


@mcp.tool()
def classify_schema_keyword(
    keyword: str,
    target: str,
    value: Any = None,
) -> dict[str, Any]:
    """Classify one JSON Schema keyword/construct against a pinned provider profile."""
    try:
        return compiler.classify_schema_keyword(
            keyword=keyword,
            target=target,
            value=value,
        )
    except compiler.InputValidationError as exc:
        return exc.to_dict()


@mcp.tool()
def list_provider_profiles() -> dict[str, Any]:
    """Return pinned provider profile metadata, source notes, bounds, and caveats."""
    return compiler.list_provider_profiles()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
