# Security Policy

## Credential Isolation Design

`colab-headless-mcp` is designed so AI agents can orchestrate cloud GPU/CPU workloads without ever seeing or persisting long-lived credentials on remote Colab runtimes:

1. **Local OAuth credentials (`0600`)**: `colab-headless-mcp auth` writes `colab_oauth.json` atomically with mode `0600` (POSIX) under the user's local config directory. Refresh tokens are never sent to Colab runtimes or returned to MCP clients.
2. **Ephemeral Google Drive staging**: `colab_bootstrap_drive` refreshes your local `rclone` remote and extracts **only** the short-lived (~1 hour) `access_token`, injecting it solely into Colab kernel RAM (`os.environ`). Neither `refresh_token` nor `rclone.conf` is written to Colab disk.
3. **SHA256-verified remote binary bootstrap**: When installing static `rclone` inside a Colab container, `colab_bootstrap_drive` downloads `https://downloads.rclone.org/SHA256SUMS` and verifies the archive digest before extracting or executing the binary (falling back to `apt-get` if unavailable).
4. **Explicit operator allowlist for secrets**: `colab_inject_secret` can never read arbitrary files or arbitrary environment variables. Only variables explicitly mapped by the human operator in `COLAB_MCP_SECRET_MAP` (with mode `0600` enforced on POSIX) or `COLAB_MCP_ALLOWED_ENV` may be injected into kernel RAM.
5. **Output redaction**: Error responses, tracebacks, and stderr returned through MCP or CLI are scrubbed for Google OAuth tokens (`ya29.*`, `1//*`), `Bearer` headers, JSON token fields, and any secret injected during that call.
6. **Input validation**: Remote paths reject null bytes and `..` traversal; `rclone` remote names and environment variable names are validated against strict regular expression allowlists.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Instead, use GitHub's private Security Advisory reporting feature on this repository or contact the maintainers privately with reproduction details.
