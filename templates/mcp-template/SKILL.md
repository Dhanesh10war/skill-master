---
name: your-mcp-server
description: Clear trigger condition describing the exact task this MCP server solves deterministically.
---

# your-mcp-server

## When to Use

- State the exact problem classes where the agent must call this tool instead of guessing.
- State when **not** to use this tool.

## Input Mapping Rules

- Define unambiguous parameter mapping rules and invariants.
- Specify how to recover from `validation_error` JSON responses.

## Output Synthesis Rules

- Report the exact backend/method executed and any returned confidence/caveat fields.
- Never extrapolate beyond documented bounds or omit explicit limitations.
