---
name: shipgage
description: >-
  Runs autonomous Playwright browser QA, 2/2 defect replay, `.spec.ts`/JUnit
  export, and read-only fix diffs via `shipgage` CLI/MCP against live HTTP(S)
  web apps (390px/1366px, console, network, 2xx GraphQL/tRPC). Do not use for
  pure backend/CLI code, OpenAPI schemas, or architectural trade-offs.
---

# shipgage

## Fast-Path Selector

- **Pre-push local dev gate** -> `node scripts/check_shipgage.mjs --url http://127.0.0.1:4173 --mode pre-push --allow-private --json` (preview command first with `--dry-run`).
- **Staging/preview audit + `.spec.ts` / JUnit** -> `node scripts/check_shipgage.mjs --url https://staging.example.com --mode audit --v2 --out-dir ./shipgage-specs --junit ./shipgage-junit.xml --json`.
- **Interactive coding-agent loop** -> MCP tools (config snippet: `examples/mcp-config.json`): `qaforge_verify_url`, `qaforge_replay_defect`, `qaforge_synthesize_fix`, and worker-backed `qaforge_get_share_report`, `qaforge_triage_disposition`.

## Workflow

1. Preview or run `scripts/check_shipgage.mjs` (or call `qaforge_verify_url` with `allowPrivateTargets: true` for localhost only). Enable `--v2` / `QAFORGE_FF_ENGINE_V2=true` to catch `2xx` GraphQL/tRPC errors.
2. Triage findings: fix `defects` (`2/2` deterministic) first; treat `intermittentWarnings` (`1/2`) as flaky; review `coverageGaps`.
3. Optionally pass defective source files to `qaforge_synthesize_fix` for an in-memory unified diff (never writes to disk).
4. **Closed-loop check before replying:** after applying a fix, call `qaforge_replay_defect` (confirm `reproduced: false`) **and** re-run `scripts/check_shipgage.mjs --mode pre-push` expecting exit `0`. Report any exit `3` `coverageGaps` or `1`/`2` recovery steps from `references/cli-and-mcp.md`.

## Pitfalls (`Never -> Always`)

| Never | Always |
| :--- | :--- |
| Bypass `169.254.169.254` or non-HTTP(S) SSRF blocks | Fix the target URL; exit `2` is a hard safety gate |
| Run `--allow-destructive` against production | Restrict destructive flows to isolated test environments |
| Omit `QAFORGE_FF_ENGINE_V2=true` when auditing GraphQL/tRPC apps | Pass `--v2` (disabled by default in `shipgage@1.0.0`) |
| Call `qaforge_get_share_report` or `qaforge_triage_disposition` without worker config | Use only when worker URL + API key are configured |
| Assume `isError: true` returns `field`/`details` | Parse `{ error: "..." }` secret-scrubbed payload and retry once |

## Conditional Pointers

- Read `references/cli-and-mcp.md` **only** for exit-code recovery, full CLI flag list, `vector` enum values, or security/redaction rules.
- Copy `examples/mcp-config.json` **only** when registering the MCP server in an IDE/agent config.
