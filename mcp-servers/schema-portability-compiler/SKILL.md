---
name: schema-portability-compiler
description: >-
  Compiles and audits JSON Schema (Draft 2020-12 or Draft-07) for OpenAI
  `strict: true`, Anthropic Claude, Gemini Interactions
  `response_format.schema`, and MCP `inputSchema`, emitting verified
  silent-drop counterexamples. Do not use for non-LLM schemas, browser QA, or
  TypeScript-only questions.
---

# schema-portability-compiler

## Fast-Path Selector

- **Full multi-provider audit / porting** -> `compile_and_audit_schema(schema, targets=None, generate_witnesses=True)` or `python3 scripts/audit_schema.py --input schema.json --summary`.
- **Single keyword question** -> `classify_schema_keyword(keyword, target, value=...)`.
- **Profile version / bounds check** -> `list_provider_profiles()`.

## Workflow

1. Run the compact deterministic check first (never guess provider support from memory):
   ```bash
   python3 scripts/audit_schema.py --input schema.json --targets all --summary
   ```
   Pass `--out compiled.json` (or `--dry-run` first) only when you need the rewritten schemas on disk.
2. On `"status": "error"`, fix `field`/`error_type`/`message`/`details` and re-run. Never bypass external `$ref` or size/depth limits.
3. Report per target: `compatible_as_is`, findings by JSON Pointer (`rejected_400`, `silently_ignored`, `treated_as_anyof`, `rewritten`), verified `witnesses`, and `post_validation_count`.
4. **Closed-loop check before replying:** if you edited or rewrote the schema, re-run `scripts/audit_schema.py --input <rewritten.json> --targets <target> --summary` and confirm zero remaining `rejected_400` findings (exit `0`, or only documented `silently_ignored`/client-validated items remain).

## Pitfalls (`Never -> Always`)

| Never | Always |
| :--- | :--- |
| Assume Anthropic rejects `minLength`/`maxLength` with `400` | Expect `silently_ignored`; validate lengths client-side |
| Assume Anthropic accepts `minItems: 2` or recursive `$defs` | Only `minItems: 0|1` works; `>= 2` and recursion return `400` |
| Assume OpenAI `strict: true` caps nesting at `5` or allows `default` | Nesting cap is `10` (5,000 props); `default` returns `400` |
| Assume Gemini rejects `oneOf` or `minimum`/`minItems` | `minimum`/`minItems`/`maxItems` work; `oneOf` runs as `anyOf` (no exclusivity) |
| Embed secrets/PHI in `pattern`, `enum`, or `const` | Keep sensitive data out of cached schema grammars |

## Conditional Pointers

- Read `references/provider-matrix-2027-01-02.md` **only** when debugging a specific raw API `400` or comparing SDK helpers vs raw endpoints.
- See `examples/invoice-schema.json` **only** when testing a representative multi-provider fixture.
