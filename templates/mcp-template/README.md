# your-mcp-server

One-sentence description of what deterministic capability this MCP server provides and what LLM failure mode it fixes.

## Limits & Caveats

- Hard input bounds:
- Wall-clock timeouts:
- Known non-goals / failure modes:

## Benchmark Summary

| Set | Model | Score | Latency | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Solver / core tests | N/A | | | |
| Dev encoding eval | | | | |
| Held-out encoding eval | | | | Never used for tuning |

## Installation & MCP Config

```json
{
  "mcpServers": {
    "your-mcp-server": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/<owner>/skill-master#subdirectory=mcp-servers/your-mcp-server",
        "your-mcp-server"
      ]
    }
  }
}
```

## Tool Reference & Error Schema

Malformed inputs return:

```json
{
  "status": "error",
  "error_type": "validation_error",
  "field": "<param_name>",
  "message": "<actionable fix>",
  "details": {}
}
```
