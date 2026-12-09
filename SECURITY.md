# Security Policy

## Credential Isolation Design

`colab-headless-mcp` is designed so AI agents can orchestrate cloud GPU/CPU workloads without ever seeing or persisting long-lived credentials on remote Colab runtimes:

1. **Local OAuth credentials (`0600`)**: `colab-headless-mcp auth` writes `colab_oauth.json` atomically with mode `0600` (POSIX) under the user's local config directory. Refresh tokens are never sent to Colab runtimes or returned to MCP clients.
2. **Ephemeral Google Drive staging & background auto-refresh**: `colab_bootstrap_drive` refreshes your local `rclone` remote (using an isolated `0600` temp config when force-minting so user `rclone.conf` is never mutated) and extracts **only** the short-lived (~1 hour) `access_token`, writing a mode-`0600` config strictly inside Linux RAM tmpfs (`/dev/shm/.colab_rclone_ephemeral.conf`, falling back to `os.environ` if `/dev/shm` is unavailable). Optional `auto_refresh_minutes` runs strictly inside the local MCP server process, periodically re-minting short-lived tokens locally without ever transmitting `refresh_token` or `client_secret` to Colab.
3. **SHA256-verified remote binary bootstrap**: When installing static `rclone` inside a Colab container, `colab_bootstrap_drive` downloads `https://downloads.rclone.org/SHA256SUMS` and verifies the archive digest before extracting or executing the binary (falling back to `apt-get` if unavailable).
4. **Explicit operator allowlist for secrets**: `colab_inject_secret` can never read arbitrary files or arbitrary environment variables. Only variables explicitly mapped by the human operator in `COLAB_MCP_SECRET_MAP` (with mode `0600` enforced on POSIX) or `COLAB_MCP_ALLOWED_ENV` may be injected into kernel RAM.
5. **Output & runtime token redaction**: `colab_status` and `colab_list` redact runtime proxy JWTs (`connectionInfo.token`) before returning payloads. Error responses, tracebacks, log tails, and stderr returned through MCP or CLI are scrubbed for Google OAuth tokens (`ya29.*`, `1//*`), JWTs (`eyJ*.*.*`), `Bearer` headers, JSON token fields, and any secret injected during that call.
6. **Input validation & archive extraction guards**: Remote paths reject null bytes and `..` traversal; recursive uploads refuse symlinks escaping the source root; `pack=true` `.tar.gz` extraction rejects symlinks, hardlinks, device nodes, and any member escaping the target directory; `rclone` remote names, `job_id` values, and environment variable names are validated against strict regular expression allowlists.
7. **Bounded resource guards**: Idle keepalive enforces an explicit finite upper cap (`keepalive_minutes <= 720`, with optional `auto_delete_on_expire`), and all background keepalive/refresh/job-exit watchers stop automatically on `colab_delete` or MCP server shutdown.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Instead, use GitHub's private Security Advisory reporting feature on this repository or contact the maintainers privately with reproduction details.
