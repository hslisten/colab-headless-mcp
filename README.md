# colab-headless-mcp

[![CI](https://github.com/hslisten/colab-headless-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/hslisten/colab-headless-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/hslisten/colab-headless-mcp)](https://github.com/hslisten/colab-headless-mcp/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**Zero-dependency headless stdio MCP server and CLI for Google Colab GPU/TPU/CPU runtimes — no browser tab or Chrome extension required.**

`colab-headless-mcp` bridges any stdio Model Context Protocol (MCP) client (**Claude Code**, **Cursor**, **Windsurf**, **Codex**, **Antigravity**, etc.) directly to Google's official headless Colab MCP API (`https://colaboratory.googleapis.com/mcp`), turning Google Colab into a scriptable, multi-slot cloud compute workstation for AI agents and automated pipelines.

- **Headless & browserless**: runs natively on Linux servers, SSH hosts, containers, and local terminals without a Chrome extension or open notebook tab.
- **Zero external runtime dependencies**: 100% pure Python 3.10+ standard library.
- **Universal concurrent stdio MCP server**: static `tools/list` (works with every MCP client without `notifications/tools/list_changed`) with thread-pooled `tools/call` dispatch and lock-protected stdout so multi-slot operations and non-blocking inspections run concurrently.
- **Multi-slot parallel orchestration, capacity polling & bounded keepalive**: provision and reuse named GPU/TPU/CPU slots concurrently (`slot="train"`, `slot="etl"`) with minimum-spec priority lists (`gpu_h100,gpu_a100_highmem,gpu_a100`), optional `wait_timeout_seconds` capacity polling, and bounded `keepalive_minutes` (with optional `auto_delete_on_expire` cost fuse).
- **Resilient execution (`colab_exec` + `colab_job`) with live GPU/RAM/disk telemetry**: `colab_exec` runs inline Python, local `.py` files (`path` + `args`), or shell `command`s with 240 s auto-continuing stream windows; `colab_job` launches detached Python or shell subprocesses with live unbuffered logs, non-blocking GPU/RAM/`/tmp` telemetry on every heartbeat, `post_command` artifact hooks, optional `delete_runtime_on_exit`, and `all_slots=true` job aggregation.
- **Non-blocking runtime introspection & kernel rescue (`colab_inspect`)**: check kernel `idle`/`busy` state, list remote directories, stream/tail logs via HTTP `Range`, or `interrupt` / `restart` a stuck kernel strictly via Jupyter REST APIs — without destroying the VM or losing `/tmp` data.
- **Fast concurrent file & directory transfer**: 4 MiB chunked binary uploads and streaming atomic downloads with bounded concurrent directory transfers (`concurrency=4`), automatic retries, and optional `pack=true` `.tar.gz` single-shot repo sync.
- **Optional auto-refreshing RAM-only Google Drive staging**: `colab_bootstrap_drive` (optional, requires local `rclone`) force-mints **only** a fresh short-lived (~1 h) OAuth `access_token` into Linux RAM tmpfs (`/dev/shm`, `0600`), with optional `auto_refresh_minutes` (e.g. `45`) so multi-hour detached jobs stay authenticated automatically without ever sending a `refresh_token` off localhost. All other 10 tools work with zero external binaries.
- **Allowlist-only secret injection & JWT redaction**: `colab_inject_secret` forwards only operator-allowlisted `0600` secret files or environment variables into Colab kernel RAM, and `colab_status` / `colab_list` / error handlers automatically redact proxy JWTs, OAuth tokens, and injected secrets.

---

## How It Differs from Official `googlecolab/colab-mcp`

Google's official [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) and `colab-headless-mcp` serve different workflows:

| Capability | Official `googlecolab/colab-mcp` | `colab-headless-mcp` |
|---|---|---|
| **Primary workflow** | Interactive `.ipynb` notebook editing in a local browser tab | **Headless GPU/CPU compute orchestration & automation** |
| **Browser / Chrome extension** | Connects through local browser / extension workflow | **Not required** (direct OAuth PKCE to `colaboratory.googleapis.com/mcp`, SSH-friendly `--manual` flow) |
| **MCP client requirements** | Requires client support for `notifications/tools/list_changed` | **Any stdio MCP client** (standard static `tools/list`) |
| **Multi-runtime parallelism** | Single-notebook oriented | **Named multi-slot registry (`slot`)** with lock-protected atomic state |
| **Long training jobs (>10 min)** | Bounded by single request window | **240 s auto-continuing `colab_exec` + detached `colab_job` supervisor** with live non-blocking log tailing |
| **Non-blocking observability** | — | **`colab_inspect` (`kernel` / `ls` / `tail` / `interrupt` / `restart`)** via Jupyter REST APIs even while the kernel is busy |
| **Large data & Drive I/O** | Notebook / Drive FUSE workflows | **4 MiB chunked file/directory transfer + RAM-only `/dev/shm` hot-refreshable `rclone` staging** to Colab NVMe `/tmp` |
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
          ├──► Jupyter connectionInfo (4 MiB chunked upload/download + non-blocking REST inspect & job logs)
          └──► Ephemeral rclone access_token (RAM-only /dev/shm) ──► Colab NVMe /tmp ↔ Google Drive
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
2. Under **Google Auth Platform → Audience** (or **OAuth consent screen**), switch the publishing status from **Testing** to **In production** (for personal self-use, you do **not** need to submit for Google verification; leaving an app in *Testing* causes Google to expire OAuth `refresh_token`s every 7 days).
3. Under **APIs & Services → Credentials**, create an **OAuth 2.0 Client ID** of type **Desktop app** and download `client_secret.json`.
4. Run the built-in PKCE login helper:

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

### Optional: Google Drive Staging (`rclone`)

`rclone` is **optional** and **not required** for core usage. Ten of the eleven tools — including GPU/TPU/CPU provisioning, `colab_exec`, `colab_job`, `colab_inspect`, direct `colab_upload` / `colab_download`, and `colab_inject_secret` — work out of the box with zero external binaries.

Only `colab_bootstrap_drive` uses a locally installed [`rclone`](https://rclone.org/) binary with a configured Google Drive remote (for example, created via `rclone config` as `gdrive`) so it can refresh and forward **only** a short-lived (~1 h) `access_token` into Colab RAM tmpfs (`/dev/shm`) for high-throughput Drive ↔ Colab NVMe staging. If you transfer data directly from your local machine, use `colab_upload` / `colab_download` instead and skip `rclone` completely.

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
| `colab_status` | Query Colab subscription tier, eligible GPU/TPU/CPU specs, sanitized active runtimes (JWTs redacted), and slot uptime, kernel state, keepalive, and Drive auto-refresh diagnostics |
| `colab_ensure_runtime` | Provision or reuse a named hardware `slot` with smart fallback aliases (`auto`, `gpu_best`, `tpu_best`, `cpu_best`), minimum-spec priority lists, `wait_timeout_seconds` capacity polling, and bounded `keepalive_minutes` (`auto_delete_on_expire`) |
| `colab_exec` | Run inline Python (`code`), a local `.py` file (`path` + `args`), or a shell/argv `command` in a persistent kernel session with 240 s auto-continuing stream windows |
| `colab_job` | Launch and manage detached background Python or shell jobs (`start` with `post_command` & `delete_runtime_on_exit`, `status` with live GPU/RAM/disk telemetry, `logs` with `offset` streaming, `list` with `all_slots=true`, `kill`) under `/tmp/colab-jobs/<job_id>/` |
| `colab_inspect` | Non-blocking Jupyter REST inspection & kernel control (`kernel` idle/busy state, `ls` directory listing, HTTP `Range` `tail`/`offset` logs, `interrupt` stuck kernel, `restart` kernel without losing `/tmp`) |
| `colab_upload` | Upload local files or directories (`recursive=true` with bounded concurrency, or `pack=true` single-shot `.tar.gz` sync with traversal guards and default `.git`/`__pycache__`/`.venv` excludes) |
| `colab_download` | Stream-download files or directories (`recursive=true` with bounded concurrency) from Colab atomically via staging `.part` files with retry |
| `colab_bootstrap_drive` | *(Optional; requires local `rclone`)* Install SHA256-verified `rclone` on Colab and hot-refresh a guaranteed-fresh (~1 h) Drive `access_token` in RAM-only `/dev/shm` (`0600`) with `min_ttl_seconds`, `force_refresh`, `verify_quota=false`, and optional `auto_refresh_minutes` |
| `colab_inject_secret` | Inject an operator-allowlisted secret into Colab kernel RAM without exposing values in prompts or logs |
| `colab_list` | List sanitized active Colab runtimes alongside local slots (`uptime_minutes`, `stale`, `kernel_state`, keepalive/refresh state, optional `prune_stale=true`) |
| `colab_delete` | Destroy a runtime immediately to stop compute-unit billing and cancel active background watchers |

---

## Example: Unattended Overnight GPU Job with Live Telemetry

An AI agent (or shell script) can provision an H100/A100, sync a repo in ~2 s, launch a detached training job with automatic artifact backup and zero-waste cleanup, and monitor GPU/RAM/disk live without blocking the kernel:

```bash
# 1. Wait up to 5 min for H100 or A100 HighMem (never downgrade below A100 HighMem)
colab-headless-mcp ensure --slot train --spec gpu_h100,gpu_a100_highmem --wait-timeout 300

# 2. Pack & sync local repo as a single .tar.gz + enable 45-min background Drive token auto-refresh
colab-headless-mcp upload --slot train --local ./src --remote /tmp/work/src --pack
colab-headless-mcp bootstrap-drive --slot train --remote gdrive --auto-refresh 45

# 3. Launch detached training with post-exit log/checkpoint backup and automatic VM deletion
colab-headless-mcp job start --slot train --job-id run-01 \
  --command "torchrun --nproc_per_node=1 /tmp/work/src/train.py" \
  --post-command 'rclone copy "$COLAB_JOB_LOG" gdrive:runs/run-01/ && rclone copy /tmp/checkpoints gdrive:runs/run-01/ckpt/' \
  --delete-runtime-on-exit
```

Non-blocking `colab_job(action="status")` response (safe to poll at any time):

```json
{
  "ok": true,
  "job_id": "run-01",
  "status": "running",
  "elapsed_s": 842.5,
  "heartbeat_age_s": 4.2,
  "telemetry": {
    "cpu_load_1m": 3.14,
    "ram_used_gb": 18.4,
    "ram_total_gb": 83.48,
    "ram_pct": 22.0,
    "tmp_free_gb": 194.6,
    "gpus": [{ "index": 0, "name": "NVIDIA H100 80GB HBM3", "util_pct": 98, "mem_used_mb": 46120, "mem_total_mb": 81559, "temp_c": 64 }]
  },
  "log_tail": "step=1200 loss=0.4128 lr=3.0e-4\n"
}
```

---

## Standalone CLI

Every MCP tool is also available directly from the command line:

```bash
colab-headless-mcp status
colab-headless-mcp ensure --slot gpu --spec gpu_h100,gpu_a100_highmem --wait-timeout 300 --keepalive 120 --auto-delete-on-expire
colab-headless-mcp bootstrap-drive --slot gpu --remote gdrive --auto-refresh 45
colab-headless-mcp exec --slot gpu --command "nvidia-smi"
colab-headless-mcp job start --slot gpu --command "torchrun train.py" --post-command 'rclone copy "$COLAB_JOB_LOG" gdrive:runs/' --delete-runtime-on-exit
colab-headless-mcp job status --slot gpu --job-id <JOB_ID>
colab-headless-mcp job list --all-slots
colab-headless-mcp upload --slot gpu --local ./src --remote /tmp/src --pack
colab-headless-mcp download --slot gpu --remote /tmp/artifacts --local ./artifacts --recursive --concurrency 4
colab-headless-mcp inspect kernel --slot gpu
colab-headless-mcp inspect interrupt --slot gpu
colab-headless-mcp list --prune-stale
colab-headless-mcp delete --slot gpu
```

---

## Security Model

See [SECURITY.md](SECURITY.md) for the complete credential-isolation design:

- OAuth `refresh_token` and `client_secret` remain strictly local (`0600`); Colab receives only ephemeral (~1 h) `access_token` values in RAM-only `/dev/shm` (`0600`).
- `rclone` remote names and `job_id` values are validated against strict allowlist patterns; recursive uploads refuse symlinks escaping the source root.
- Static `rclone` downloads are verified against official `SHA256SUMS` before execution.
- `colab_inject_secret` refuses any variable or file not explicitly allowlisted by the human operator via `COLAB_MCP_SECRET_MAP` (`0600` enforced) or `COLAB_MCP_ALLOWED_ENV`.
- `colab_status` and `colab_list` redact runtime proxy JWTs (`connectionInfo.token`), and error messages, log tails, and stderr outputs are scrubbed for OAuth tokens, JWTs, Bearer headers, and injected secrets.

See [CHANGELOG.md](CHANGELOG.md) for release notes.

---

## Development

```bash
uv run --group dev ruff check .
uv run --group dev ruff format --check .
uv run --group dev mypy src/colab_headless_mcp
uv run --group dev pytest --cov=colab_headless_mcp -q
uv build
```

## License

[MIT](LICENSE)
