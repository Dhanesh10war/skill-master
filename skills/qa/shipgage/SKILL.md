---
name: shipgage
description: >-
  Autonomous Playwright browser QA, 2/2 deterministic defect verification,
  regression test synthesis (.spec.ts / JUnit XML), and read-only fix diff
  generation via the `shipgage` CLI and MCP server. Use when verifying a web
  app before shipping, debugging UI/console/network/layout/protocol regressions,
  or checking responsive 390px and 1366px views.
---

# ShipGage Web QA & Regression Verification

Use ShipGage (`npx -y shipgage`) to crawl a web application through its accessibility tree, reproduce candidate bugs across isolated Playwright contexts (`2/2` deterministic replay gate), export Playwright `.spec.ts` regression tests and JUnit XML, and synthesize minimal read-only code fixes.

## When to Use (and When Not To)

**Use when:**
- Verifying a local dev server (`http://127.0.0.1:5173`, `http://localhost:3000`) before committing or opening a PR
- Running headless browser QA against preview or staging deployments (`https://...`)
- Inspecting console exceptions, failed network requests (`>= 400`), broken images, GraphQL/tRPC protocol errors inside `2xx` responses, dead-end CTAs, accessibility gaps, and desktop (`1366x900`) vs. mobile (`390x844`) layout overlaps
- Re-verifying a single previously broken selector after applying a fix

**Do not use when:**
- Auditing pure backend/CLI/library code with no rendered web UI
- Running destructive end-to-end flows against production data without explicit opt-in and a dedicated test environment
- Relying on control-plane tools (`qaforge_get_share_report`, `qaforge_triage_disposition`) without a configured ShipGage worker URL and API key

## Prerequisites

Requires Node.js `>= 20` and Playwright Chromium:

```bash
npx -y shipgage --help
```

If Chromium is not yet installed:

```bash
npx playwright install chromium
```

## Workflow 1: Fast CLI Verification & Regression Export

Run an autonomous crawl and fail cleanly in CI or pre-push checks when `2/2` verified defects are found:

```bash
# Public preview / staging URL (set QAFORGE_FF_ENGINE_V2=true to enable 2xx GraphQL/tRPC protocol error detection)
QAFORGE_FF_ENGINE_V2=true npx -y shipgage \
  --url https://staging.example.com \
  --out-dir ./shipgage-specs \
  --junit ./shipgage-junit.xml \
  --max-pages 10 \
  --fail-on-defect

# Local dev server pre-push gate (exits non-zero on verified defects or incomplete coverage)
npx -y shipgage pre-push --url http://127.0.0.1:4173 --max-pages 5
```

CLI exit codes and recovery:

| Exit Code | Meaning | Recovery |
| :--- | :--- | :--- |
| `0` | Passed (`defectsCount === 0`) | Proceed |
| `1` | Verified `2/2` defects found (`--fail-on-defect` / `pre-push`) or runtime error | Fix reported defects, or check stderr if Chromium is missing |
| `2` | Invalid arguments or URL blocked by SSRF security policy | Fix CLI flags/URL; never bypass metadata (`169.254.169.254`) or non-HTTP(S) blocks |
| `3` | Incomplete coverage (`--fail-on-incomplete` / `pre-push` skipped frames/roots) | Review `coverageGaps` and verify cross-origin/closed-shadow surfaces manually |

Useful flags:
- `--max-pages <n>`: limit same-origin crawl breadth (default `10`)
- `--out-dir <dir>`: write generated Playwright `.spec.ts` regression tests
- `--junit <path>`: write JUnit XML report for CI test reporters
- `--no-private`: strictly block localhost and RFC1918 targets
- `--allow-destructive`: opt in to clicking controls matching delete/cancel/purge labels (disabled by default)
- `--video`: record WebM session replay artifacts
- `--verbose`: stream per-step crawl logs and full error stack traces to stderr
- `QAFORGE_FF_ENGINE_V2=true` (env var): enables engine-v2 checks including GraphQL/tRPC protocol errors hidden inside HTTP `2xx` responses (disabled by default in `shipgage@1.0.0`). Note: standalone no-op `<button>` dead-end CTAs may still pass unchecked without interactive flow heuristics.

## Workflow 2: Coding-Agent Loop via MCP (`shipgage mcp`)

```json
{
  "mcpServers": {
    "shipgage": {
      "command": "npx",
      "args": ["-y", "shipgage", "mcp", "--allow-private"]
    }
  }
}
```

### Recommended Agent Loop

1. **Audit target:** Call `qaforge_verify_url` (`url`, optional `maxPages` 1–10, `allowPrivateTargets: true` for localhost dev servers, `includeSpecs: true`).
2. **Triage output cleanly:**
   - Fix `defects` first (`2/2` deterministically reproduced).
   - Treat `intermittentWarnings` (`1/2`) as flaky signals rather than hard blockers.
   - Review `coverageGaps` (closed shadow roots or cross-origin frames blocked by policy).
3. **Synthesize a minimal patch (optional):** Pass the verified defect and relevant source contents (`{ [repoPath]: utf8Content }`) to `qaforge_synthesize_fix` to obtain a read-only unified diff without modifying files directly.
4. **Apply fix and re-verify:** Edit the code, then call `qaforge_replay_defect` (`url`, `selector`, `title`, `vector`, `allowPrivateTargets`) to confirm `reproduced: false`.
   - Supported `vector` values: `ConsoleException`, `FailedNetwork`, `BrokenImage`, `LayoutCollision`, `Accessibility`, `DeadEndFlow`, `VisualRegression`, `ProtocolError`.
5. **Control-plane snapshots / dispositions (only when configured with a worker URL):**
   - `qaforge_get_share_report`: fetch a secret-scrubbed `/share/:token` defect snapshot (`token`, optional `workerUrl`).
   - `qaforge_triage_disposition`: record `open`, `false_positive`, `third_party_noise`, or `accepted_risk` (`projectId`, `signature`, `disposition`, optional `note`, `suppressedDays` 1–90).
6. **Handle tool errors:** MCP tool errors return `isError: true` with a secret-scrubbed JSON `{ error: "..." }` payload (not `field`/`details`). Read the message, fix the URL/input or missing prerequisite, and retry once.

## Security & Operational Guardrails

- **Private network protection:** `qaforge_verify_url` and `qaforge_replay_defect` reject private/loopback IPs unless `allowPrivateTargets: true` (or `--allow-private` in MCP) is explicitly supplied; cloud metadata endpoints (`169.254.169.254`) and non-HTTP(S) URLs are always blocked.
- **Destructive action blocklist:** Controls matching delete, purge, cancel, terminate, drop, destroy, wipe, or revoke-all are skipped unless `--allow-destructive` / `allowDestructiveActions: true` is explicitly set.
- **Secret scrubbing:** Auth headers, cookies, bearer tokens, passwords, and sensitive query parameters (`token`, `key`, `secret`, `session`, `auth`, `code`, `sig`) are replaced with `[redacted]` before returning tool payloads.
- **Read-only synthesis:** `qaforge_synthesize_fix` returns unified diffs in memory and never writes directly to workspace files.
