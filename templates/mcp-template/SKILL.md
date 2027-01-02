---
name: your-mcp-server
description: >-
  Replaces LLM guesswork for [exact problem class] by calling `[tool_name]`
  with validated inputs (signals: [keywords, file extensions]). Do not use for
  [adjacent sibling domain] or tasks requiring [out-of-scope action].
---

# your-mcp-server

## Fast-Path Selector

- **[Primary task]** -> `[tool_name](...)`
- **[Quick check]** -> `[helper_tool](...)`

## Workflow

1. Run preflight validation (`scripts/validate.py --input ... --json`) if applicable.
2. Call `[tool_name]`; on `"status": "error"`, fix the reported `field`/`message`/`details` and retry once.
3. **Closed-loop check before replying:** verify deterministic postconditions/tests pass and report exact backend, bounds, and caveats.

## Pitfalls (`Never -> Always`)

| Never | Always |
| :--- | :--- |
| [Common silent mistake] | [Exact deterministic requirement] |

## Conditional Pointers

- Read `references/[topic].md` **only** when [specific edge case].
- See `examples/[golden].json` **only** when [input format ambiguity].
