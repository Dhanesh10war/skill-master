# ShipGage CLI Flags, Exit Codes & MCP Reference

Read this file only when tuning crawl flags, diagnosing non-zero exit codes, using control-plane tools, or debugging security blocks.

## Prerequisites

- Node.js `>= 20`
- Check CLI: `npx -y shipgage --help`
- Install Chromium if missing: `npx playwright install chromium`

## Exit Codes & Recovery

| Code | Meaning | Recovery |
| :---: | :--- | :--- |
| `0` | Passed (`defectsCount === 0`) | Proceed |
| `1` | Verified `2/2` defects (`--fail-on-defect` / `pre-push`) or runtime error | Fix defects, or inspect stderr if Chromium is missing |
| `2` | Invalid args or SSRF block | Fix flags/URL; never bypass `169.254.169.254` or non-HTTP(S) blocks |
| `3` | Incomplete coverage (`--fail-on-incomplete` / `pre-push`) | Inspect `coverageGaps` for cross-origin/closed-shadow surfaces |

## CLI Flags

- `--max-pages <n>` — same-origin crawl cap (default `10`)
- `--out-dir <dir>` — export Playwright `.spec.ts` regression tests
- `--junit <path>` — write JUnit XML report
- `--no-private` — strictly block localhost / RFC1918 targets
- `--allow-destructive` — opt in to delete/cancel/purge controls (disabled by default)
- `--video` — record WebM replay artifacts
- `--verbose` — stream per-step logs to stderr
- `QAFORGE_FF_ENGINE_V2=true` — enables `2xx` GraphQL/tRPC protocol error detection (disabled by default in `shipgage@1.0.0`). Standalone no-op `<button>` dead-end CTAs may still pass unchecked.

## Supported `vector` Values (`qaforge_replay_defect`)

`ConsoleException`, `FailedNetwork`, `BrokenImage`, `LayoutCollision`, `Accessibility`, `DeadEndFlow`, `VisualRegression`, `ProtocolError`.

## Control-Plane Tools (Worker URL + API Key Required)

- `qaforge_get_share_report(token, workerUrl?)` — fetch secret-scrubbed `/share/:token` snapshot.
- `qaforge_triage_disposition(projectId, signature, disposition, note?, suppressedDays?)` — record `open`, `false_positive`, `third_party_noise`, or `accepted_risk` (`suppressedDays` 1–90).

## Security & Operational Guardrails

- Private/loopback IPs rejected unless `allowPrivateTargets: true` (or `--allow-private` in MCP); `169.254.169.254` and non-HTTP(S) URLs are always blocked.
- Destructive action labels (`delete`, `purge`, `cancel`, `terminate`, `drop`, `destroy`, `wipe`, `revoke-all`) are skipped unless explicitly opted in.
- Sensitive headers, cookies, bearer tokens, passwords, and query params (`token`, `key`, `secret`, `session`, `auth`, `code`, `sig`) are scrubbed to `[redacted]`.
- `qaforge_synthesize_fix` returns in-memory unified diffs only — never writes to disk.
- MCP errors return `isError: true` with `{ error: "..." }` (not `field`/`details`).
