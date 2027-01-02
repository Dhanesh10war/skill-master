# Provider Schema Compatibility Matrix (`2027-01-02`)

Read this file only when debugging a specific provider HTTP `400` or verifying raw API vs SDK helper behavior. Prefer calling `classify_schema_keyword` or `compile_and_audit_schema` over manual lookups.

| Construct | `openai-strict` | `anthropic-tools` | `gemini-response-schema` | `mcp-tool-input` |
| :--- | :--- | :--- | :--- | :--- |
| `additionalProperties: false` | Required on every object (`400` if missing/`true`/schema) | Required on every object (`400` if missing/`true`/schema) | Optional (`bool` or schema allowed) | Optional (recommended for 0-arg tools) |
| Optional properties | `400` — list all keys in `required`, use `null` union | Supported (omit from `required`) | Supported | Supported |
| `minimum` / `maximum` | `400` | `400` | Supported (inclusive) | Draft 2020-12 |
| `multipleOf` / `exclusiveMinimum` / `exclusiveMaximum` | `400` | `400` | Outside documented subset (strip/post-validate) | Draft 2020-12 |
| `minLength` / `maxLength` | `400` | **Silently ignored** (accepted, not enforced) | **Silently ignored** | Draft 2020-12 |
| `minItems` | `400` | `0` or `1` supported; `>= 2` returns `400` | Supported | Draft 2020-12 |
| `maxItems` | `400` | `400` | Supported | Draft 2020-12 |
| `prefixItems` | `400` | Not in allowlist | Supported | Draft 2020-12 |
| `uniqueItems` / `contains` | `400` | `400` | **Silently ignored** | Draft 2020-12 |
| `minProperties` / `maxProperties` | `400` | `400` | **Silently ignored** | Draft 2020-12 |
| `pattern` | `400` | Supported (restricted regex; no lookaround/backref) | Supported | Draft 2020-12 |
| `format` | `400` | Allowlist: `date-time`, `time`, `date`, `duration`, `email`, `hostname`, `uri`, `ipv4`, `ipv6`, `uuid` | Documented: `date-time`, `date`, `time` | Draft 2020-12 |
| `default` | `400` | Allowed | Allowed | Draft 2020-12 |
| `oneOf` | `400` (use `anyOf`) | `400` (use `anyOf`) | **Treated as `anyOf`** (no exclusivity) | Draft 2020-12 |
| `allOf` | `400` | Supported unless conflicting types or `>= 2` subschemas with `$ref`/`anyOf`/`allOf` | **Silently ignored** | Draft 2020-12 |
| Sibling `type`/`properties` + `anyOf` | Root `anyOf` `400` | `400` | **Silently ignored** | Draft 2020-12 |
| Recursive `$defs` / `$ref` | Supported (within depth `10`) | `400` | Supported | Draft 2020-12 |
| Non-scalar `enum` / `const` | `const` -> single-item `enum` | `400` | `const` -> single-item `enum` | Draft 2020-12 |
| Structural limits | Depth `10`, `5,000` properties, root must be `object` | External `$ref` `400` | Interactions API (`response_format.schema`) | Default Draft 2020-12, root `object` |

## Sources Verified `2027-01-02`

- OpenAI Structured Outputs documentation (`developers.openai.com`) — includes updated 10-level nesting and 5,000-property limits.
- Anthropic Claude Structured Outputs documentation (`platform.claude.com`) — raw API behavior (note SDK `transform_schema` helpers may strip unsupported constraints automatically).
- Google Gemini Interactions API `structured-output.md` guide (`response_format.schema`, May 2026+); legacy `generateContent` `responseSchema` differs.
- MCP specification `inputSchema` (`modelcontextprotocol.io`).
