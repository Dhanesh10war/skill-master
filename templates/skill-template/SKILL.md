---
name: your-skill-name
description: >-
  Executes [deterministic workflow] using `scripts/[tool]` on [target files
  or URLs] with closed-loop verification (signals: [keywords]). Do not use for
  [adjacent sibling domain] or tasks without [required artifact].
---

# your-skill-name

## Fast-Path Selector

- **[Default path]** -> `scripts/[tool] --input ... --json`
- **[Preview destructive action]** -> add `--dry-run`

## Workflow

1. Run the deterministic helper script (non-interactive flags only, compact output).
2. Check exit code and structured error message; fix root cause instead of bypassing checks.
3. **Closed-loop check before replying:** re-run lint/test/verify command after any edit and report exact measured outputs and caveats.

## Pitfalls (`Never -> Always`)

| Never | Always |
| :--- | :--- |
| [Common silent failure] | [Exact safe pattern] |

## Conditional Pointers

- Read `references/[topic].md` **only** when [specific condition].
- Copy `examples/[fixture]` **only** when [scaffolding or formatting ambiguity].
