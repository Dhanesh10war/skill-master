# schema-portability-compiler

Deterministic JSON Schema portability compiler and counterexample witness generator for **OpenAI `strict: true`**, **Anthropic Claude (`output_config.format` / `strict: true` tools)**, **Google Gemini Interactions API (`response_format.schema`)**, and **MCP tool `inputSchema`**.

## Why This Exists (Measured Pre-Build Baseline)

Even frontier models frequently confuse **HTTP 400 rejections** vs **silently ignored constraints** across providers (e.g., Anthropic accepts `minLength`/`maxLength` without enforcing them and allows `minItems: 0|1` while rejecting `>= 2`; OpenAI rejects `default` and requires all properties + `additionalProperties: false` with a 10-level nesting limit; Gemini supports `minimum`/`minItems`/`maxItems`/recursion while silently ignoring `minLength`/`maxLength`/`allOf` and treating `oneOf` as `anyOf`).

Pre-build stateless baseline on frozen `bench/prompts_dev.json` (`39` items across `6` tasks; recorded in [bench/results/baseline_dev.json](bench/results/baseline_dev.json)):

| Model Tier (Isolated Subagent, Zero Lookup Tools) | Exact Item Accuracy | Exact Tasks Passed |
| :--- | :---: | :---: |
| `flash_lite` | `25/39` (`64.1%`) | `1/6` |
| `flash` | `28/39` (`71.8%`) | `2/6` |
| `pro` | `34/39` (`87.2%`) | `2/6` |

*Disclosure:* No provider API keys were configured in the build environment, so the baseline above ran via fresh isolated Antigravity subagents instructed to use zero tools (transcripts verified zero lookup/file/web tool calls), not raw API zero-tool completions. `bench/prompts_heldout.json` is frozen and untouched.

## Tools

| Tool | Purpose |
| :--- | :--- |
| `compile_and_audit_schema(schema, targets, generate_witnesses)` | Compiles a JSON Schema per target, classifies every `rejected_400`, `silently_ignored`, `treated_as_anyof`, and `rewritten` node by JSON Pointer, emits Draft-2020-12-verified counterexample witnesses, and returns a `post_validation_required` checklist. |
| `classify_schema_keyword(keyword, target, value)` | Looks up the exact documented status of a single keyword/construct against the pinned `2027-01-02` profile. |
| `list_provider_profiles()` | Returns profile metadata, source documentation notes, bounds, and caveats. |

## Directory Structure

```text
schema-portability-compiler/
├── compiler.py                  # Pure JSON Schema AST compiler + verified witness generator
├── server.py                    # FastMCP server wrapping compiler.py
├── SKILL.md                     # Lean routing, workflow, pitfalls, closed-loop re-audit
├── scripts/
│   └── audit_schema.py          # Compact --summary / --out / --dry-run CLI wrapper
├── references/
│   └── provider-matrix-2027-01-02.md  # Full provider rules & raw-API vs SDK caveats
├── examples/
│   └── invoice-schema.json      # Multi-provider fixture with pattern/minItems/uniqueItems
├── tests/test_compiler.py       # Unit, invariant, regex-synthesis, and wrapper CLI tests
├── bench/                       # Schema bench + frozen dev/held-out prompts
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

### Via `uvx` / MCP

```bash
uvx --from ./mcp-servers/schema-portability-compiler schema-portability-compiler
```

### Standalone CLI (no `mcp` dependency required)

```bash
python3 compiler.py --input path/to/schema.json --targets all
```

### Tests & Benchmark

```bash
python3 -m unittest discover -s tests -v
python3 bench/run.py --self-check-grader
python3 bench/run.py --output bench/results/compiler_bench.json
```

*(CI runs `pytest -v` after `pip install -e . pytest`.)*

## Safety, Bounds & Explicit Limits

- **Local & read-only:** Zero network calls, zero API keys, zero disk writes during compilation.
- **External `$ref` forbidden:** Any `$ref` not starting with `#/` is rejected (`external_ref_forbidden`).
- **Hard caps:** `256 KiB` max input, depth `16`, `2,000` nodes, `128` `$ref` expansions, `200` findings, `50` witnesses, `2.0s` wall-clock timeout. `NaN`/`Infinity` constants are rejected.
- **Self-correction contract:** Validation failures return structured JSON containing `status`, `error_type`, `field`, `message`, and `details`.
- **Profile pin (`2027-01-02`):** Reflects documented raw API behavior as of `2027-01-02` (OpenAI `developers.openai.com`, Anthropic `platform.claude.com`, Gemini Interactions API `structured-output.md`, MCP `modelcontextprotocol.io`). Client SDK helpers may pre-transform schemas automatically, and providers may relax/tighten keywords over time.
- **Witness scope:** Counterexample synthesis targets top-level/nested object property paths and `oneOf`/`allOf` branches; witnesses inside deeply nested `$defs`/`items`/`anyOf` paths are conservatively omitted rather than guessed. Every emitted witness is verified with `jsonschema.Draft202012Validator` (`fails_original: true` and `passes_relaxed_schema: true`).
