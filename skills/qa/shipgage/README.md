# shipgage

Skill Master entry, contract tests, and seeded-defect Playwright benchmark wrapping [`shipgage@1.0.0`](https://www.npmjs.com/package/shipgage) (MIT, Node `>= 20`, upstream source at [`Dhanesh10war/ShipGage`](https://github.com/Dhanesh10war/ShipGage)).

ShipGage crawls a web application through its accessibility tree in headless Chromium, enforces a **`2/2` deterministic replay gate** before classifying defects, exports Playwright `.spec.ts` regression tests and JUnit XML, synthesizes bounded read-only unified diffs, and exposes a stdio MCP server (`shipgage mcp`).

## Limits & Caveats

- **Requires Chromium:** Playwright Chromium must be installed locally (`npx playwright install chromium`).
- **`QAFORGE_FF_ENGINE_V2=true` required for `2xx` protocol errors:** In `shipgage@1.0.0`, GraphQL/tRPC errors hidden inside HTTP `200` responses are **missed by default** and caught when `QAFORGE_FF_ENGINE_V2=true` is set (verified below).
- **Known non-detections in `shipgage@1.0.0`:**
  - The standalone no-op button fixture (`/dead-end`, `<button type="button">Submit order</button>`) passed with `0` defects in both default and `engine_v2` modes.
  - The broken-image fixture (`/broken-image`) is reported as `NETWORK_FAILURE` + `CONSOLE_ERROR` (HTTP `404`), not a separate `BrokenImage` JUnit type.
  - On `/a11y-missing-name`, `button#icon-only` was caught (`A11Y_VIOLATION`), while `<img src="/ok.svg">` missing `alt` was not emitted as a separate failure.
- **Control-plane tools require backend config:** `qaforge_get_share_report` and `qaforge_triage_disposition` require a ShipGage worker URL (and API key if enforced).
- **Error payload schema:** Unlike `quantum-state-optimizer`'s `{ field, message, details }` schema, ShipGage MCP tool errors return `isError: true` with a secret-scrubbed `{ error: "..." }` JSON payload.
- **Coverage boundaries:** Closed shadow roots and cross-origin frames blocked by policy are reported as `coverageGaps` (exiting `3` under `pre-push` / `--fail-on-incomplete`).
- **No LLM encoding eval yet:** Contract tests and browser defect benchmarks are verified below; a stateless zero-tool `SKILL.md` encoding eval suite has not yet been recorded for this entry.

## Benchmark Summary

Frozen local HTTP fixture suite under [`bench/`](bench/) (`7` isolated routes: `1` clean control + `6` seeded defects, run against `shipgage@1.0.0` on Node `v20.20.2`, `max-pages=1`, `--fail-on-defect`, recorded in [`bench/results/shipgage_1.0.0.json`](bench/results/shipgage_1.0.0.json)):

| Case | Expected | Default CLI | `QAFORGE_FF_ENGINE_V2=true` |
| :--- | :--- | :--- | :--- |
| `clean_control` | `exit 0`, `0` defects | `PASS` (`0`, `2,953.7 ms`) | `PASS` (`0`, `2,912.7 ms`) |
| `console_exception` | `exit 1` | `PASS` (`CONSOLE_ERROR`, `1` spec) | `PASS` (`CONSOLE_ERROR`, `1` spec) |
| `failed_network` | `exit 1` | `PASS` (`CONSOLE_ERROR`, `NETWORK_FAILURE`, `2` specs) | `PASS` (`CONSOLE_ERROR`, `NETWORK_FAILURE`, `2` specs) |
| `broken_image` | `exit 1` | `PASS` (`CONSOLE_ERROR`, `NETWORK_FAILURE`, `2` specs) | `PASS` (`CONSOLE_ERROR`, `NETWORK_FAILURE`, `2` specs) |
| `protocol_error_graphql` | `exit 1` | `MISS` (`0` defects, `2,819.0 ms`) | `PASS` (`PROTOCOL_ERROR`, `1` spec, `3,751.4 ms`) |
| `accessibility_missing_name` | `exit 1` | `PASS` (`A11Y_VIOLATION`, `1` spec) | `PASS` (`A11Y_VIOLATION`, `1` spec) |
| `dead_end_cta` | `exit 1` | `MISS` (`0` defects, `2,766.0 ms`) | `MISS` (`0` defects, `2,775.5 ms`) |
| **Summary** | | **`5/7` gate (`4/6` recall, `0` FPs, `3,780.9 ms` med)** | **`6/7` gate (`5/6` recall, `0` FPs, `3,751.4 ms` med)** |

JUnit XML was exported on `7/7` cases in both modes.

## Installation & MCP Config

No repo clone needed — runs directly via npm:

```bash
npx -y shipgage@1.0.0 --help
npx playwright install chromium   # if Chromium is not already installed
```

MCP client configuration:

```json
{
  "mcpServers": {
    "shipgage": {
      "command": "npx",
      "args": ["-y", "shipgage@1.0.0", "mcp", "--allow-private"],
      "env": {
        "QAFORGE_FF_ENGINE_V2": "true"
      }
    }
  }
}
```

Remove `"--allow-private"` when targeting only public staging/preview URLs.

## Local Verification

```bash
# Fast Chromium-free contract tests (run in CI)
npm test

# Full Playwright seeded-defect benchmark (requires Chromium installed)
npm run bench
```

Set `SHIPGAGE_OFFLINE=1` when `shipgage@1.0.0` is already in your local npm cache.

## Security Guardrails

- **SSRF protection:** Blocks `169.254.169.254` and non-HTTP(S) URLs unconditionally; rejects private/loopback IPs in MCP unless `allowPrivateTargets: true` / `--allow-private` is explicitly passed (and CLI `--no-private` blocks loopback).
- **Destructive action blocklist:** Skips delete/purge/cancel/terminate/drop/destroy/wipe/revoke-all controls unless explicitly opted in.
- **Secret scrubbing:** Redacts auth headers, cookies, bearer tokens, passwords, and sensitive query parameters (`token`, `key`, `secret`, `session`, `auth`, `code`, `sig`).
- **Read-only synthesis:** `qaforge_synthesize_fix` returns unified diffs in memory without modifying workspace files.

## Directory Structure

```text
skills/qa/shipgage/
├── SKILL.md                           # Lean routing, fast-path CLI/MCP loop, pitfalls
├── scripts/
│   └── check_shipgage.mjs             # Zero-dep SSRF-safe CLI wrapper (--dry-run, --v2, --json)
├── references/
│   └── cli-and-mcp.md                 # Full flags, exit-code recovery, vectors, guardrails
├── examples/
│   └── mcp-config.json                # Copy-ready MCP registration snippet
├── README.md                          # Install, benchmark summary, and honest limits
├── package.json                       # Node >=20 test/bench scripts
├── tests/
│   ├── contract.test.mjs              # 6 Chromium-free CLI & MCP contract tests
│   └── wrapper.test.mjs               # Offline SSRF/dry-run/flag unit tests
└── bench/
    ├── fixture_server.mjs             # Local deterministic 7-route HTTP test app
    ├── run_bench.mjs                  # Dual-mode (default vs. engine_v2) benchmark runner
    └── results/shipgage_1.0.0.json    # Recorded measured output
```
