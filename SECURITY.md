# Security Policy

## Credential Isolation Design

`colab-headless-mcp` is designed so AI agents can orchestrate cloud GPU/CPU workloads without ever seeing or persisting long-lived credentials on remote Colab runtimes:

1. **Local OAuth credentials (`0600`)**: `colab-headless-mcp auth` and `colab-headless-mcp auth-drive` write `colab_oauth.json` and `drive_token.json` atomically with mode `0600` (POSIX) under the user's local config directory. Refresh tokens and `client_secret` values are never sent to Colab runtimes or returned to MCP clients.
2. **Ephemeral Google Drive staging & background auto-refresh**: `connect_drive` refreshes your local Drive OAuth token directly against `https://oauth2.googleapis.com/token` when remaining TTL is below `min_ttl_seconds`, extracts **only** the short-lived (~1 hour) `access_token` + `expiry`, and writes a mode-`0600` JSON file strictly inside Linux RAM tmpfs (`/dev/shm/.colab_drive_token.json`, falling back to `COLAB_DRIVE_TOKEN_JSON` in kernel memory if `/dev/shm` is unavailable). Optional `auto_refresh_minutes` runs strictly inside the local MCP server process, periodically re-minting short-lived tokens locally and hot-updating `/dev/shm` without ever transmitting `refresh_token` or `client_secret` to Colab.
3. **Zero third-party remote binary downloads**: Remote Drive transfers use a small, self-contained pure-Python module (`colab_drive`) deployed directly from this package into Colab's `site-packages`, speaking Google's official Drive v3 REST API over HTTPS using Colab's pre-installed `requests` library — no external binaries are downloaded or installed onto the Colab runtime.
4. **Explicit operator allowlist for secrets**: `inject_secret` can never read arbitrary files or arbitrary environment variables. Only variables explicitly mapped by the human operator in `COLAB_MCP_SECRET_MAP` (with mode `0600` enforced on POSIX) or `COLAB_MCP_ALLOWED_ENV` may be injected into kernel RAM.
5. **Output & runtime token redaction**: `status` and `list` redact runtime proxy JWTs (`connectionInfo.token`) before returning payloads. Error responses, tracebacks, log tails, and stderr returned through MCP or CLI are scrubbed for Google OAuth tokens (`ya29.*`, `1//*`), JWTs (`eyJ*.*.*`), `Bearer` headers, JSON token fields, and any secret injected during that call.
6. **Input validation & archive extraction guards**: Remote paths reject null bytes and `..` traversal; recursive uploads refuse symlinks escaping the source root; `pack=true` `.tar.gz` extraction rejects symlinks, hardlinks, device nodes, and any member escaping the target directory; `job_id` values and environment variable names are validated against strict regular expression allowlists.
7. **Bounded resource guards**: Idle keepalive enforces an explicit finite upper cap (`keepalive_minutes <= 720`, with optional `auto_delete_on_expire`), and all background keepalive/refresh/job-exit watchers stop automatically on `delete` or MCP server shutdown.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Instead, use GitHub's private Security Advisory reporting feature on this repository or contact the maintainers privately with reproduction details.
