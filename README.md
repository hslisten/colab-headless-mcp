# colab-headless-mcp

[![CI](https://github.com/hslisten/colab-headless-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/hslisten/colab-headless-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/hslisten/colab-headless-mcp)](https://github.com/hslisten/colab-headless-mcp/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**Turn Google Colab GPU/TPU/CPU runtimes into a scriptable, multi-slot cloud workstation for any stdio MCP client — no browser tab, Chrome extension, or third-party dependencies.**

Works with **Claude Code**, **Cursor**, **Windsurf**, **Codex**, **Antigravity**, and any other stdio MCP host, plus a standalone CLI.

- **Headless & zero dependencies**: pure Python 3.10+ stdlib talking directly to `colaboratory.googleapis.com/mcp` and Google OAuth 2.0 / Drive v3 REST APIs (SSH/container friendly).
- **Minimum-spec orchestration & cost guardrails**: named parallel slots, capacity wait-polling (`gpu_h100,gpu_a100_highmem`), bounded idle keepalive, and automatic VM deletion on expire or job exit.
- **Autonomous detached jobs with live telemetry**: run Python or shell jobs immune to proxy drops, with non-blocking GPU/RAM/`/tmp` telemetry, incremental log streaming, and `post_command` backup hooks.
- **Credential isolation & native Drive v3 API**: OAuth `refresh_token` and allowlisted secrets never leave localhost (`0600`); `connect_drive` stages a 1-hour short-lived `access_token` in RAM-only `/dev/shm` with background hot-refresh and deploys the pure-Python `colab_drive` REST module into Colab.

---

## See It in Action

Provision an H100/A100 (waiting for capacity without downgrading), pack & sync a repo in ~2 s, connect Google Drive with 45-min background token refresh, launch a detached training job with automatic artifact backup and VM cleanup, and inspect GPU telemetry live without blocking the kernel:

```bash
# 1. Poll up to 5 min for H100 or A100 HighMem
colab-headless-mcp ensure --slot train --spec gpu_h100,gpu_a100_highmem --wait-timeout 300

# 2. Pack & sync local code as a single .tar.gz + connect Google Drive (auto-refresh every 45m)
colab-headless-mcp upload --slot train --local ./src --remote /tmp/work/src --pack
colab-headless-mcp connect-drive --slot train --auto-refresh 45

# 3. Run detached training with post-exit Drive backup (even on failure) and zero-waste VM auto-delete
colab-headless-mcp job start --slot train --job-id run-01 \
  --command "torchrun --nproc_per_node=1 /tmp/work/src/train.py" \
  --post-command 'python -m colab_drive upload "$COLAB_JOB_LOG" runs/run-01 && python -m colab_drive upload /tmp/checkpoints/best.pt runs/run-01' \
  --delete-runtime-on-exit
```

Inside your Colab Python scripts, import `colab_drive` directly (gentle `25 MiB/s` default throttling, `.part` atomic downloads with `Content-Length` verification, 16 MiB resumable uploads, and automatic `401` token re-read):

```python
import colab_drive

colab_drive.download_dir("datasets/train", "/tmp/work/train", suffix=".parquet", max_mb_s=25.0)
# ... train on local NVMe /tmp/work ...
colab_drive.upload("/tmp/checkpoints/best.pt", "runs/run-01")
```

Non-blocking `job(action="status")` snapshot while training runs:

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

## Quickstart (3 Steps)

### 1. Install

```bash
uv tool install git+https://github.com/hslisten/colab-headless-mcp.git
# or: pip install git+https://github.com/hslisten/colab-headless-mcp.git
```

### 2. One-Time Google OAuth Setup

1. In [Google Cloud Console](https://console.cloud.google.com/), enable **Colaboratory API** (`colaboratory.googleapis.com`). If you also plan to stage datasets via Google Drive, enable **Google Drive API** (`drive.googleapis.com`) in the same project.
2. Under **Google Auth Platform → Audience**, switch publishing status from **Testing** to **In production** *(personal self-use does not require Google verification; leaving it in Testing expires refresh tokens every 7 days)*.
3. Under **Credentials**, create a **Desktop app** OAuth 2.0 Client ID, download `client_secret.json`, and sign in:

```bash
# Authorize Colab runtimes (stores 0600 credentials at ~/.config/colab-headless-mcp/colab_oauth.json)
colab-headless-mcp auth \
  --client-secret ~/Downloads/client_secret.json \
  --project <YOUR_GCP_PROJECT_ID>

# Optional: authorize Google Drive (automatically reuses client_id/client_secret from colab_oauth.json)
colab-headless-mcp auth-drive
# Or pass --client-secret ~/Downloads/client_secret.json explicitly; add --manual on headless SSH/containers.
```

*(Already using `gcloud` ADC with `colaboratory` scope? Run `colab-headless-mcp auth --set-project <PROJECT_ID>`.)*

### 3. Connect Your MCP Client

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

*(Zero-install alternative: set `"command": "uvx"` and `"args": ["--from", "git+https://github.com/hslisten/colab-headless-mcp.git", "colab-headless-mcp", "serve"]`.)*

---

## Why Not Official `googlecolab/colab-mcp`?

Google's official [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) targets interactive `.ipynb` editing in a local browser; `colab-headless-mcp` targets **headless automation and multi-hour compute**:

| | Official `googlecolab/colab-mcp` | `colab-headless-mcp` |
|---|---|---|
| **Browser / Extension** | Required | **None** (direct OAuth PKCE; SSH `--manual` supported) |
| **MCP Compatibility** | Needs `notifications/tools/list_changed` | **Any stdio MCP client** (static `tools/list`, concurrent dispatch) |
| **Hardware & Parallelism** | Single notebook | **Named multi-slot registry**, minimum-spec polling, bounded keepalive |
| **Long Jobs (>10 min)** | Single request window | **Detached supervisor** + live GPU/RAM/disk telemetry + `post_command` + auto-delete |
| **Non-Blocking Ops** | — | **Jupyter REST** kernel status, `ls`, Range `tail`/`offset`, `interrupt`/`restart` |
| **Large Data & Secrets** | Notebook / Drive FUSE | **Concurrent / `.tar.gz` transfer**, native Drive v3 REST (`colab_drive`) with RAM-only `/dev/shm` auto-refresh, allowlisted secrets |

```text
MCP Client ──stdio──► colab-headless-mcp ──OAuth PKCE──► Google Colab MCP API
                              ├──► Jupyter REST (chunked/concurrent I/O, inspect, job logs/telemetry)
                              └──► RAM-only /dev/shm/.colab_drive_token.json ──► colab_drive (Drive v3 REST)
```

---

## MCP Tools (11)

*(Exposed without a redundant `colab_` prefix so MCP hosts render clean names like `colab:exec` / `colab_job`; legacy `colab_*` names remain accepted as aliases on `tools/call`.)*

| Tool | Role |
|---|---|
| `status` | Subscription tier, eligible hardware specs, sanitized active runtimes, and slot/keepalive/refresh state |
| `ensure_runtime` | Provision/reuse a named slot with priority fallback, `wait_timeout_seconds` polling, bounded `keepalive_minutes`, or `rename_to` / `swap` |
| `exec` | Run inline Python (`code`), local `.py` (`path` + `args`), or shell `command` with 240 s auto-continuing windows |
| `job` | Detached Python/shell jobs (`start` with `post_command` & `delete_runtime_on`, `status` + telemetry, `logs`, concurrent `list` / `all_slots` + `tail_lines`, `kill` with `keep_runtime=true`, `watch`) |
| `inspect` | Non-blocking Jupyter REST inspection & rescue (`kernel`, `ls`, `tail`/`offset`, `interrupt`, `restart`) |
| `upload` | Chunked file upload, concurrent recursive directory upload, or single-shot `.tar.gz` sync (`pack=true`) |
| `download` | Atomic streaming file download or concurrent recursive directory download |
| `connect_drive` | Mint a short-lived (~1 h) Drive token locally, stage it into RAM-only `/dev/shm` (`0600`) with optional `auto_refresh_minutes`, and deploy `colab_drive` (Google Drive v3 REST) into Colab |
| `inject_secret` | Inject an operator-allowlisted local secret (`0600` file or env var) into Colab kernel RAM |
| `list` | Fast runtime/slot inventory with stale detection and optional `prune_stale=true` |
| `delete` | Destroy a runtime immediately and stop all background keepalive/refresh/job watchers |

---

## Reference (Native Drive API, Env Vars & CLI)

<details>
<summary><strong>Native Google Drive Staging (<code>colab_drive</code>)</strong></summary>

1. Run `colab-headless-mcp auth-drive` once locally (stores `0600` OAuth credentials at `~/.config/colab-headless-mcp/drive_token.json`).
2. Call `connect_drive(slot="train", auto_refresh_minutes=45)` — mints a short-lived (~1 h) `access_token` locally via `https://oauth2.googleapis.com/token`, writes `/dev/shm/.colab_drive_token.json` (`0600`, zero `refresh_token`/`client_secret`), and installs the pure-Python `colab_drive` module into Colab's `site-packages`.
3. Use `colab_drive` from Python (`about()`, `ls()`, `exists()`, `mkdir()`, `download()`, `download_dir()`, `upload()`) or shell (`python -m colab_drive upload|download|download-dir|ls|about ...`):
   - **Gentle throttling by default**: `max_mb_s=25.0`, `workers=1` to prevent sudden bandwidth spikes on Colab.
   - **Crash-safe atomic downloads**: writes to `.part` temp files, verifies `Content-Length` and Drive metadata size, then atomically renames (`os.replace`); `download_dir` skips already-complete local files automatically.
   - **Resumable uploads**: uses official `uploadType=resumable` in 16 MiB chunks, updating existing files in-place (`PATCH`) or creating new ones (`POST`).
   - **Seamless hot-refresh**: every request dynamically reads `/dev/shm/.colab_drive_token.json` and retries `401`/`429`/`5xx` with exponential backoff.

</details>

<details>
<summary><strong>Environment Variables</strong></summary>

| Variable | Purpose |
|---|---|
| `COLAB_MCP_CONFIG_DIR` | Override config/state directory (default: `$XDG_CONFIG_HOME/colab-headless-mcp` or `~/.config/colab-headless-mcp`) |
| `COLAB_MCP_URL` | Override upstream Colab MCP endpoint (default: `https://colaboratory.googleapis.com/mcp`) |
| `COLAB_PROJECT` | Override GCP quota project header (`X-Goog-User-Project`) |
| `COLAB_ACCESS_TOKEN` | Provide a pre-minted Colab OAuth access token directly (skips local OAuth file) |
| `COLAB_MCP_SECRET_MAP` | Comma-separated `ENV_NAME=/path/to/0600_file` allowlist for `inject_secret` |
| `COLAB_MCP_ALLOWED_ENV` | Comma-separated local env var names allowlisted for `inject_secret` |

</details>

<details>
<summary><strong>Standalone CLI Cheatsheet</strong></summary>

```bash
colab-headless-mcp auth --client-secret ~/Downloads/client_secret.json --project <PROJECT_ID>
colab-headless-mcp auth-drive
colab-headless-mcp status
colab-headless-mcp ensure --slot gpu --spec gpu_h100,gpu_a100_highmem --wait-timeout 300 --keepalive 120 --auto-delete-on-expire
colab-headless-mcp ensure --slot gpu --rename-to train --swap
colab-headless-mcp connect-drive --slot gpu --auto-refresh 45
colab-headless-mcp exec --slot gpu --command "nvidia-smi"
colab-headless-mcp job start --slot gpu --command "torchrun train.py" --post-command 'python -m colab_drive upload "$COLAB_JOB_LOG" runs/' --delete-runtime-on on_finish
colab-headless-mcp job watch --slot gpu --job-id <JOB_ID> --delete-runtime-on on_success
colab-headless-mcp job status --slot gpu --job-id <JOB_ID>
colab-headless-mcp job list --all-slots --tail-lines 3
colab-headless-mcp upload --slot gpu --local ./src --remote /tmp/src --pack
colab-headless-mcp download --slot gpu --remote /tmp/artifacts --local ./artifacts --recursive --concurrency 4
colab-headless-mcp inspect kernel --slot gpu
colab-headless-mcp inspect interrupt --slot gpu
colab-headless-mcp list --prune-stale
colab-headless-mcp delete --slot gpu
```

</details>

---

## Security & Development

- **Security**: OAuth `refresh_token`, `client_secret`, and allowlisted secrets remain strictly local (`0600`), remote Drive staging writes only short-lived 1-hour `access_token` JSON to RAM-only `/dev/shm`, remote tar extraction and path handling block traversal/symlink escapes, and runtime JWTs/tokens are automatically scrubbed. See [SECURITY.md](SECURITY.md) for the full threat model and [CHANGELOG.md](CHANGELOG.md) for release notes.
- **Development** (see [CONTRIBUTING.md](CONTRIBUTING.md)):

```bash
uv run --group dev ruff check .
uv run --group dev ruff format --check .
uv run --group dev mypy src/colab_headless_mcp
uv run --group dev pytest --cov=colab_headless_mcp -q
uv build
```

## License

[MIT](LICENSE)
