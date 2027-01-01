# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability (command injection, path traversal, arbitrary code execution, secret leakage, or unsafe deserialization) in any skill or MCP server in this repository:

- **Do not** open a public issue with exploit details.
- Report it privately through GitHub Security Advisories (**Security -> Advisories -> Report a vulnerability**).
- Include the affected entry path, reproduction steps, and potential impact.

## Security Expectations for Every Entry

1. **Secrets** — Credentials must come exclusively from environment variables or OS secret stores. Never commit `.env` files, tokens, or private keys, and never print secret values in tool outputs or logs.
2. **Least privilege** — Tools should default to local, read-only execution unless mutation or network access is explicitly required and documented.
3. **Input bounds & timeouts** — Enforce strict schema validation, collection size caps, and execution timeouts to prevent denial-of-service loops.
4. **No unsafe execution** — Avoid `shell=True`, `eval`, `exec`, `pickle`, and unvalidated path joins on model-supplied inputs.
5. **Dependencies** — Pin compatible version ranges and isolate heavy optional backends behind package extras.
