# colab-headless-mcp

**Zero-dependency headless stdio MCP server and CLI for Google Colab GPU/TPU/CPU runtimes — no browser tab or Chrome extension required.**

`colab-headless-mcp` bridges any stdio Model Context Protocol (MCP) client (**Claude Code**, **Cursor**, **Windsurf**, **Codex**, **Antigravity**, etc.) directly to Google's official headless Colab MCP API (`https://colaboratory.googleapis.com/mcp`), turning Google Colab into a scriptable, multi-slot cloud compute workstation for AI agents and automated pipelines.

- **Headless & browserless**: runs natively on Linux servers, SSH hosts, containers, and local terminals without a Chrome extension or open notebook tab.
- **Zero external runtime dependencies**: 100% pure Python 3.10+ standard library.
- **Universal stdio MCP compatibility**: static `tools/list` — works with every MCP client (does not require `notifications/tools/list_changed`).
- **Multi-slot parallel orchestration**: provision and reuse named GPU/TPU/CPU slots concurrently (`slot="train"`, `slot="etl"`) with advisory file locking and atomic state persistence.
- **Long-running job continuation**: automatically continues executions past the 600 s HTTP stream window using the same `executionId`.
- **Direct Jupyter file transfer**: 4 MiB chunked binary uploads and streaming atomic downloads via runtime `connectionInfo`.
- **Zero-refresh-token Google Drive staging**: `colab_bootstrap_drive` mints **only** a short-lived (~1 h) OAuth `access_token` from local `rclone` and injects it strictly into Colab RAM (`os.environ`). Neither `refresh_token` nor `rclone.conf` ever touches Colab disk.
- **Allowlist-only secret injection**: `colab_inject_secret` forwards only operator-allowlisted `0600` secret files or environment variables into Colab kernel RAM, with automatic token/secret redaction across all error outputs.

---

## How It Differs from Official `googlecolab/colab-mcp`

Google's official [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) and `colab-headless-mcp` serve different workflows:

| Capability | Official `googlecolab/colab-mcp` | `colab-headless-mcp` |
|---|---|---|
| **Primary workflow** | Interactive `.ipynb` notebook editing in a local browser tab | **Headless GPU/CPU compute orchestration & automation** |
| **Browser / Chrome extension** | Connects through local browser / extension workflow | **Not required** (direct OAuth PKCE to `colaboratory.googleapis.com/mcp`, SSH-friendly `--manual` flow) |
| **MCP client requirements** | Requires client support for `notifications/tools/list_changed` | **Any stdio MCP client** (standard static `tools/list`) |
| **Multi-runtime parallelism** | Single-notebook oriented | **Named multi-slot registry (`slot`)** with lock-protected atomic state |
| **Long training jobs (>10 min)** | Bounded by single request window | **Automatic `executionId` continuation** across 600 s windows |
| **Large data & Drive I/O** | Notebook / Drive FUSE workflows | **4 MiB chunked Jupyter transfer + RAM-only ephemeral `rclone` Drive staging** to Colab NVMe `/tmp` |
| **Secret isolation** | — | **Allowlist-only RAM injection (`0600` enforced) + error redaction** |
| **Runtime dependencies** | Python + `uv` dependency stack | **Zero third-party runtime dependencies** (stdlib only) + standalone CLI |

---

## Architecture

```text
MCP Client (Claude Code / Cursor / Windsurf / Antigravity / Codex)
        │  JSON-RPC 2.0 over stdio
        ▼
┌────────────────────┐  OAuth 2.0 PKCE (0600 local token, in-memory refresh)
│ colab-headless-mcp │────────────────────────────────────► Google Colab MCP API
└─────────┬──────────┘  Streamable HTTP + SSE + auto 401/session recovery
          │
          ├──► Jupyter connectionInfo (4 MiB chunked upload / streaming download)
          └──► Ephemeral rclone access_token (RAM-only) ──► Colab NVMe /tmp ↔ Google Drive
```

---

## Installation

### With `uv` (recommended)

```bash
uv tool install git+https://github.com/hslisten/colab-headless-mcp.git
# or from a local checkout:
uv tool install .
```

### With `pip` / `pipx`

```bash
pip install .
# or:
pipx install .
```

---

## One-Time Google OAuth Setup

1. Open [Google Cloud Console](https://console.cloud.google.com/), create or select a project, and enable the **Colaboratory API** (`colaboratory.googleapis.com`).
2. Under **APIs & Services → Credentials**, create an **OAuth 2.0 Client ID** of type **Desktop app** and download `client_secret.json`.
3. Run the built-in PKCE login helper:

```bash
colab-headless-mcp auth \
  --client-secret ~/Downloads/client_secret.json \
  --project <YOUR_GCP_PROJECT_ID>
```

On headless servers (SSH / containers), pass `--manual` to paste the localhost redirect URL.

Credentials are stored atomically with mode `0600` at `~/.config/colab-headless-mcp/colab_oauth.json` (respecting `XDG_CONFIG_HOME` or `COLAB_MCP_CONFIG_DIR`).

If you already have `gcloud` Application Default Credentials with `colaboratory` scope:

```bash
colab-headless-mcp auth --set-project <YOUR_GCP_PROJECT_ID>
```

---

## Connecting Your MCP Client

### Claude Code / Cursor / Windsurf / Antigravity / Codex

Add `colab-headless-mcp` to your MCP configuration (either installed globally or zero-install via `uvx`):

```json
{
  "mcpServers": {
    "colab": {
      "command": "colab-headless-mcp",
      "args": ["serve"],
      "env": {
        "COLAB_MCP_ALLOWED_ENV": "HF_TOKEN,WANDB_API_KEY"
      }
    }
  }
}
```

Or zero-install with `uvx`:

```json
{
  "mcpServers": {
    "colab": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/hslisten/colab-headless-mcp.git",
        "colab-headless-mcp",
        "serve"
      ]
    }
  }
}
```

### Environment Variables

| Variable | Purpose |
|---|---|
| `COLAB_MCP_CONFIG_DIR` | Override config/state directory (default: `$XDG_CONFIG_HOME/colab-headless-mcp` or `~/.config/colab-headless-mcp`) |
| `COLAB_MCP_URL` | Override upstream Colab MCP endpoint (default: `https://colaboratory.googleapis.com/mcp`) |
| `COLAB_PROJECT` | Override GCP quota project header (`X-Goog-User-Project`) |
| `COLAB_ACCESS_TOKEN` | Provide a pre-minted OAuth access token directly (skips local OAuth file) |
| `RCLONE_CONFIG` | Override path to local `rclone.conf` for `colab_bootstrap_drive` |
| `COLAB_MCP_SECRET_MAP` | Comma-separated `ENV_NAME=/path/to/0600_file` allowlist for `colab_inject_secret` |
| `COLAB_MCP_ALLOWED_ENV` | Comma-separated local env var names allowlisted for `colab_inject_secret` |

---

## MCP Tools

| Tool | Description |
|---|---|
| `colab_status` | Query Colab subscription tier, eligible GPU/TPU/CPU specs, and active runtimes |
| `colab_ensure_runtime` | Provision or reuse a named hardware `slot` (`auto`, `gpu_h100`, `gpu_a100_highmem`, `gpu_a100`, `gpu_g4`, `gpu_l4`, `gpu_t4_highmem`, `gpu_t4`, `tpu_v6e1`, `tpu_v5e1`, `cpu_highmem`, `cpu`) |
| `colab_exec` | Run Python code in a persistent kernel session with automatic 600 s continuation |
| `colab_run_script` | Execute a local `.py` file as `__main__` on Colab and remove the temp file on exit |
| `colab_upload` | Upload local files directly to Colab via 4 MiB Jupyter chunks |
| `colab_download` | Stream-download files from Colab atomically via staging `.part` files |
| `colab_bootstrap_drive` | Install SHA256-verified `rclone` on Colab and inject a short-lived (~1 h) Drive `access_token` in RAM only |
| `colab_inject_secret` | Inject an operator-allowlisted secret into Colab kernel RAM without exposing values in prompts or logs |
| `colab_list` | List running Colab runtimes and local managed slots |
| `colab_delete` | Destroy a runtime immediately to stop compute-unit billing |

---

## Standalone CLI

Every MCP tool is also available directly from the command line:

```bash
colab-headless-mcp status
colab-headless-mcp ensure --slot gpu --spec gpu_l4
colab-headless-mcp bootstrap-drive --slot gpu --remote gdrive
colab-headless-mcp exec --slot gpu --code "import torch; print(torch.cuda.get_device_name(0))"
colab-headless-mcp upload --slot gpu --local ./train.py --remote train.py
colab-headless-mcp download --slot gpu --remote output.json --local ./output.json
colab-headless-mcp delete --slot gpu
```

---

## Security Model

See [SECURITY.md](SECURITY.md) for the complete credential-isolation design:

- OAuth `refresh_token` and `client_secret` remain strictly local (`0600`); Colab receives only ephemeral (~1 h) `access_token` values in RAM.
- `rclone` remote names are validated against `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` to prevent code injection.
- Static `rclone` downloads are verified against official `SHA256SUMS` before execution.
- `colab_inject_secret` refuses any variable or file not explicitly allowlisted by the human operator via `COLAB_MCP_SECRET_MAP` (`0600` enforced) or `COLAB_MCP_ALLOWED_ENV`.
- Error messages and stderr outputs are scrubbed for OAuth tokens, Bearer headers, and injected secrets.

---

## Development

```bash
uv run --group dev ruff check .
uv run --group dev pytest -q
```

## License

[MIT](LICENSE)
