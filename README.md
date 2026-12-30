# colab-headless-mcp

[![CI](https://github.com/hslisten/colab-headless-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/hslisten/colab-headless-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/hslisten/colab-headless-mcp)](https://github.com/hslisten/colab-headless-mcp/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**Turn Google Colab GPU/TPU/CPU runtimes into a scriptable, multi-slot cloud workstation for any stdio MCP client — no browser tab, Chrome extension, or third-party dependencies.**

Works with **Claude Code**, **Cursor**, **Windsurf**, **Codex**, **Antigravity**, and any other stdio MCP host, plus a standalone CLI.

- **Headless & zero dependencies**: pure Python 3.10+ stdlib talking directly to `colaboratory.googleapis.com/mcp` and Google OAuth 2.0 / Drive v3 REST APIs (SSH/container friendly).
- **Cross-session persistent lifecycle daemon**: bounded idle keepalive, 45-min Drive token hot-refresh, and retry-backed job-exit auto-delete persist in `colab_runtime_state.json` and run inside an on-demand detached single-instance daemon (`colab-headless-mcp daemon`) — surviving MCP reconnects, IDE restarts, and one-shot CLI invocations, then exiting automatically once no policies remain.
- **Autonomous detached jobs with live telemetry**: run Python or shell jobs immune to proxy drops, with race-free `kill` (`post_command` & graceful `SIGTERM` handling), startup failure diagnostics, duplicate `job_id` guards, non-blocking GPU/RAM/`/tmp` telemetry, incremental log streaming, and `post_command` backup hooks.
- **Credential isolation & native Drive v3 API**: OAuth `refresh_token` and allowlisted secrets never leave localhost (`0600` files in a `0700` dir on POSIX); `connect_drive` stages a 1-hour short-lived `access_token` in RAM-only `/dev/shm` and deploys `colab_drive` (thread-local connection pooling, `read_bytes`/`cat`, `delete`/`rm`, `upload_dir`, recursive `download_dir`, MD5 verification, and resumable `308 Range` uploads).

---

## See It in Action

Provision an H100/A100 (polling for capacity without downgrading), pack & sync a repo (automatically pruning `target/`, `.git/`, `.env*`, and local secrets), connect Google Drive with persistent 45-min token refresh, launch a detached training job with automatic artifact backup and retry-backed VM cleanup, and inspect GPU telemetry live without blocking the kernel:

```bash
# 1. Poll up to 5 min for H100 or A100 HighMem
colab-headless-mcp ensure --slot train --spec gpu_h100,gpu_a100_highmem --wait-timeout 300

# 2. Pack & sync local code as a single .tar.gz + connect Drive (auto-refresh runs in detached daemon)
colab-headless-mcp upload --slot train --local ./src --remote /tmp/work/src --pack
colab-headless-mcp connect-drive --slot train --auto-refresh 45

# 3. Run detached training with post-exit Drive backup (even on failure) and zero-waste VM auto-delete
colab-headless-mcp job start --slot train --job-id run-01 \
  --command "torchrun --nproc_per_node=1 /tmp/work/src/train.py" \
  --post-command 'python -m colab_drive upload "$COLAB_JOB_LOG" runs/run-01 && python -m colab_drive upload /tmp/checkpoints/best.pt runs/run-01' \
  --delete-runtime-on-exit
```

> **Cross-session persistence**: `--keepalive`, `--auto-refresh`, `--delete-runtime-on*`, and `job watch` persist in `colab_runtime_state.json` and automatically spawn an on-demand background `daemon` process (view with `colab-headless-mcp daemon status` or stop with `colab-headless-mcp daemon stop`). Policies stay visible across all MCP sessions and CLI calls and continue running after CLI exit or MCP reconnect.

Inside your Colab Python scripts, import `colab_drive` directly (gentle `25 MiB/s` default throttling, `.part` atomic downloads with `Content-Length` verification, optional MD5 checks, 16 MiB resumable uploads with `308 Range` reconciliation, and automatic `401` token re-read):

```python
import colab_drive

colab_drive.download_dir(
    "datasets/train", "/tmp/work/train", suffix=".parquet", recursive=True, verify_md5=True
)
manifest = colab_drive.read_bytes("datasets/manifest.json")
# ... train on local NVMe /tmp/work ...
colab_drive.upload_dir(
    "/tmp/checkpoints/bundle", "runs/run-01/bundle", skip_existing=True, verify_md5=True
)
colab_drive.delete("runs/old/tmp.tar.gz", missing_ok=True)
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

## Prerequisites

- **Python 3.10+** (tested on Ubuntu, macOS, and Windows across Python 3.10–3.13).
- A **Google account** and a **Google Cloud project** (used only to host your personal OAuth 2.0 Desktop client and quota header).
- **Colab tier note**: Free accounts generally have access to `cpu` and `gpu_t4`; `gpu_l4`, `gpu_a100*`, `gpu_h100`, `gpu_g4`, and TPU specs require Colab Pro / Pro+ / Pay-as-you-go compute units.

---

## Quickstart (3 Steps)

### 1. Install

```bash
# Latest main
uv tool install git+https://github.com/hslisten/colab-headless-mcp.git
# Pinned release tag (recommended for reproducible setups)
uv tool install git+https://github.com/hslisten/colab-headless-mcp.git@v0.7.1
# Upgrade later
uv tool install --upgrade git+https://github.com/hslisten/colab-headless-mcp.git
# or: pip install git+https://github.com/hslisten/colab-headless-mcp.git@v0.7.1
```

> **Upgrading from `v0.5.x`?** `v0.6.0+` removed `rclone` and replaced `bootstrap_drive` / `bootstrap-drive` with native Google OAuth 2.0 + Drive v3 REST (`colab-headless-mcp auth-drive` + `connect_drive` / `colab_drive`). Run `auth-drive` once after upgrading.

### 2. One-Time Google OAuth Setup

1. In [Google Cloud Console](https://console.cloud.google.com/), enable **Colaboratory API** (`colaboratory.googleapis.com`). If you also plan to stage datasets via Google Drive, enable **Google Drive API** (`drive.googleapis.com`) in the same project.
2. Under **Google Auth Platform → Audience**, switch publishing status from **Testing** to **In production** *(personal self-use does not require Google verification; leaving it in Testing expires refresh tokens every 7 days)*.
3. Under **Credentials**, create a **Desktop app** OAuth 2.0 Client ID, download `client_secret.json`, and sign in:

```bash
# Authorize Colab runtimes (stores 0600 credentials at ~/.config/colab-headless-mcp/colab_oauth.json)
# --project is optional when client_secret.json already includes project_id; add --manual on headless SSH/containers.
colab-headless-mcp auth \
  --client-secret ~/Downloads/client_secret.json \
  --project <YOUR_GCP_PROJECT_ID>

# Optional: authorize Google Drive (automatically reuses client_id/client_secret from colab_oauth.json)
colab-headless-mcp auth-drive
# Or pass --client-secret ~/Downloads/client_secret.json explicitly; add --manual on headless SSH/containers.
```

> **What to expect on first login**: Because your self-created OAuth app is unverified, Google shows a **"Google hasn't verified this app"** warning — click **Advanced → Go to \<your app name\> (unsafe)** to approve your own client.
>
> **OAuth scopes requested** (transparent disclosure):
> - `auth` (Colab): `colaboratory`, `cloud-platform`, `openid`, `userinfo.email`
> - `auth-drive` (optional Drive staging): `https://www.googleapis.com/auth/drive` (full Drive read/write so `colab_drive` can access existing datasets and folders, not just app-created files)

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

*(Zero-install alternative: set `"command": "uvx"` and `"args": ["--from", "git+https://github.com/hslisten/colab-headless-mcp.git@v0.7.1", "colab-headless-mcp", "serve"]`. Sharing one config directory across multiple projects? Add `"COLAB_MCP_REQUIRE_SLOT": "1"` to prevent accidental operations on the global `default_slot`.)*

---

## Why Not Official `googlecolab/colab-mcp`?

Google's official [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) targets interactive `.ipynb` editing in a local browser; `colab-headless-mcp` targets **headless automation and multi-hour compute**:

| | Official `googlecolab/colab-mcp` | `colab-headless-mcp` |
|---|---|---|
| **Browser / Extension** | Required | **None** (direct OAuth PKCE; SSH `--manual` supported) |
| **MCP Compatibility** | Needs `notifications/tools/list_changed` | **Any stdio MCP client** (static `tools/list`, concurrent dispatch, progress & cancellation) |
| **Hardware & Parallelism** | Single notebook | **Named multi-slot registry**, minimum-spec polling, cross-session daemon keepalive |
| **Long Jobs (>10 min)** | Single request window | **Detached supervisor** + live GPU/RAM/disk telemetry + `post_command` + retry-backed auto-delete |
| **Non-Blocking Ops** | — | **Jupyter REST** kernel status, `ls`, Range `tail`/`offset`, `interrupt`/`restart`, 401 JWT refresh |
| **Large Data & Secrets** | Notebook / Drive FUSE | **Concurrent / `.tar.gz` pack upload & download**, native Drive v3 REST (`colab_drive`), allowlisted secrets |

```text
MCP Clients (A, B, ...) ──stdio──► colab-headless-mcp ──OAuth PKCE──► Google Colab MCP API
CLI (one-shot)          ─────────►         │
                                           ├──► colab_runtime_state.json ◄──► detached daemon (keepalive / refresh / auto-delete)
                                           ├──► Jupyter REST (chunked/concurrent I/O, pack/unpack, inspect, job logs/telemetry)
                                           └──► RAM-only /dev/shm/.colab_drive_token.json ──► colab_drive (Drive v3 REST)
```

---

## MCP Tools (11)

*(Exposed without a redundant `colab_` prefix so MCP hosts render clean names like `colab:exec` / `colab_job`; legacy `colab_*` names remain accepted as aliases on `tools/call`.)*

| Tool | Role |
|---|---|
| `status` | Subscription tier, eligible specs, sanitized active runtimes (concurrently fetched), slot/lifecycle diagnostics, and daemon status |
| `ensure_runtime` | Provision/reuse a named slot with priority fallback, `wait_timeout_seconds` polling (with MCP progress/cancel), persistent `keepalive_minutes`, or `rename_to` / `swap` |
| `exec` | Run inline Python (`code`), local `.py` (`path` + `args`), or streaming shell `command` with 240 s auto-continuing windows, per-slot locking, and HTTP 429/`RESOURCE_EXHAUSTED` backoff |
| `job` | Detached Python/shell jobs (`start` with duplicate guard, startup diagnostics, optional `hold_kernel`, `post_command` & `delete_runtime_on`, `status` + telemetry, `logs`, concurrent `list` / `all_slots` + `tail_lines`, race-free `kill` with `keep_runtime=true`, `watch`) |
| `inspect` | Non-blocking Jupyter REST inspection & rescue (`kernel`, `ls`, `tail`/`offset`, `interrupt`, `restart`) with auto proxy-JWT refresh |
| `upload` | Chunked file upload, concurrent recursive directory upload (`os.walk` pruning + secret/artifact default excludes, `use_default_excludes`), or `.tar.gz` sync (`pack=true`) |
| `download` | Atomic streaming download (`Content-Length` verified), concurrent recursive directory download, or remote `.tar.gz` sync (`pack=true`) |
| `connect_drive` | Mint a short-lived (~1 h) Drive token locally, stage it into RAM-only `/dev/shm` (`0600`) with persistent `auto_refresh_minutes`, and deploy `colab_drive` (Drive v3 REST) into Colab |
| `inject_secret` | Inject an operator-allowlisted local secret (`0600` file or env var) into idle Colab kernel RAM |
| `list` | Fast runtime/slot inventory with stale detection, persisted lifecycle visibility, and optional `prune_stale=true` |
| `delete` | Destroy a runtime immediately (idempotent with retries) and stop all keepalive/refresh/job watchers |

> **AI Agent Skill included**: copy or link [`skills/colab-workflow/SKILL.md`](skills/colab-workflow/SKILL.md) into your agent host (Claude Code, Codex, Antigravity, etc.) for best-practice offloading workflows covering right-sized GPU/CPU selection, Drive NVMe staging, detached training, and cost hygiene.

---

## Reference (Hardware Specs, Native Drive API, Env Vars & CLI)

<details>
<summary><strong>Hardware Specs & Fallback Aliases</strong></summary>

| Alias | Expands To |
|---|---|
| `auto` / `gpu_best` | `gpu_h100, gpu_a100_highmem, gpu_a100, gpu_g4, gpu_l4, gpu_t4_highmem, gpu_t4` *(filtered by account eligibility)* |
| `tpu_best` | `tpu_v6e1, tpu_v5e1` |
| `cpu_best` | `cpu_highmem, cpu` |

Individual specs: `gpu_h100`, `gpu_a100_highmem`, `gpu_a100`, `gpu_g4`, `gpu_l4`, `gpu_t4_highmem`, `gpu_t4`, `tpu_v6e1`, `tpu_v5e1`, `cpu_highmem`, `cpu`.

</details>

<details>
<summary><strong>Native Google Drive Staging (<code>colab_drive</code>)</strong></summary>

1. Run `colab-headless-mcp auth-drive` once locally (stores `0600` OAuth credentials at `~/.config/colab-headless-mcp/drive_token.json`).
2. Call `connect_drive(slot="train", auto_refresh_minutes=45)` — mints a short-lived (~1 h) `access_token` locally via `https://oauth2.googleapis.com/token`, writes `/dev/shm/.colab_drive_token.json` (`0600`, zero `refresh_token`/`client_secret`), and installs the pure-Python `colab_drive` module into Colab's `site-packages`.
3. Use `colab_drive` from Python or shell (`python -m colab_drive ...`):
   - **Python API**: `about()`, `ls()`, `exists()`, `mkdir()`, `read_bytes()`, `delete(permanent=False, missing_ok=False)`, `download(verify_md5=False)`, `download_dir(recursive=False, verify_md5=False)`, `upload()`, `upload_dir(recursive=True, skip_existing=False, verify_md5=False)`.
   - **CLI subcommands**: `about`, `ls`, `exists`, `mkdir`, `cat`, `rm`, `download`, `download-dir`, `upload`, `upload-dir`.
   - **Reliability**: thread-local `requests.Session()` connection pooling, `max_mb_s=25.0` gentle default throttling, `.part` atomic downloads with `Content-Length` + size verification, `md5Checksum` + `modifiedTime` metadata (`orderBy="modifiedTime desc"`), per-path `mkdir` locking, 16 MiB resumable uploads with `308 Range` / `bytes */<size>` offset reconciliation, and extended `401`/`429`/`5xx` jittered exponential backoff covering daemon busy retries.

</details>

<details>
<summary><strong>Environment Variables</strong></summary>

| Variable | Purpose |
|---|---|
| `COLAB_MCP_CONFIG_DIR` | Override config/state directory (default: `$XDG_CONFIG_HOME/colab-headless-mcp` or `~/.config/colab-headless-mcp`) |
| `COLAB_MCP_URL` | Override upstream Colab MCP endpoint (default: `https://colaboratory.googleapis.com/mcp`) |
| `COLAB_PROJECT` | Override GCP quota project header (`X-Goog-User-Project`) |
| `COLAB_ACCESS_TOKEN` | Provide a pre-minted Colab OAuth access token directly (skips local OAuth file; not suitable for overnight daemon runs) |
| `GOOGLE_APPLICATION_CREDENTIALS` | Override fallback `gcloud` ADC credentials path |
| `COLAB_MCP_SECRET_MAP` | Comma-separated `ENV_NAME=/path/to/0600_file` allowlist for `inject_secret` |
| `COLAB_MCP_ALLOWED_ENV` | Comma-separated local env var names allowlisted for `inject_secret` |
| `COLAB_MCP_REQUIRE_SLOT` | Set to `1` / `true` to require explicit `slot` (or `runtime`) on mutating/single-slot calls when sharing one state dir across projects |
| `COLAB_MCP_REQUIRE_PAID_OK` | Set to `1` / `true` to block creating a new runtime on paid tiers until `ensure_runtime(paid_ok=true)` / `ensure --paid-ok` |
| `COLAB_MCP_INSTRUCTIONS_FILE` | Optional text file returned as MCP `initialize` server instructions (truncated at 4,000 chars for client compatibility) |
| `COLAB_MCP_DAEMON_MODE` | `daemon` (default: detached cross-session daemon) or `inprocess` (process-local threads) |

</details>

<details>
<summary><strong>Long Jobs: <code>keepalive_minutes</code> vs <code>hold_kernel</code></strong></summary>

Colab reclaims idle virtual machines, and a normal detached `job` leaves the Python kernel idle:

- `ensure_runtime(keepalive_minutes=...)`: the local cross-session daemon pings the idle kernel periodically. Stops if the local machine goes offline.
- `job(action="start", hold_kernel=true)` / `--hold-kernel`: runs the job in a dedicated `held-*` kernel session that stays busy **on Colab** until the job ends, leaving the main kernel free for `exec`, Drive refreshes, and `inspect`. Busy checks and `interrupt`/`restart` skip `held-*` kernels; idle `held-*` sessions are cleaned up best-effort on new held starts and `kill`. *Experimental for runs longer than ~90 minutes; does not bypass Colab's hard VM ceilings, and `delete_runtime_on` still requires the local daemon to be online when the job finishes.*

</details>

<details>
<summary><strong>Standalone CLI Cheatsheet</strong></summary>

```bash
colab-headless-mcp auth --client-secret ~/Downloads/client_secret.json --project <PROJECT_ID>
colab-headless-mcp auth-drive
colab-headless-mcp status
colab-headless-mcp daemon status
colab-headless-mcp daemon stop
colab-headless-mcp ensure --slot gpu --spec gpu_h100,gpu_a100_highmem --wait-timeout 300 --keepalive 120 --auto-delete-on-expire
colab-headless-mcp ensure --slot gpu --rename-to train --swap
colab-headless-mcp connect-drive --slot gpu --auto-refresh 45
colab-headless-mcp exec --slot gpu --command "nvidia-smi"
colab-headless-mcp job start --slot gpu --command "torchrun train.py" --post-command 'python -m colab_drive upload "$COLAB_JOB_LOG" runs/' --delete-runtime-on on_finish
colab-headless-mcp job start --slot gpu --command "python train.py" --hold-kernel
colab-headless-mcp job watch --slot gpu --job-id <JOB_ID> --delete-runtime-on on_success
colab-headless-mcp job status --slot gpu --job-id <JOB_ID>
colab-headless-mcp job list --all-slots --tail-lines 3
colab-headless-mcp upload --slot gpu --local ./src --remote /tmp/src --pack
colab-headless-mcp download --slot gpu --remote /tmp/artifacts --local ./artifacts --pack
colab-headless-mcp download --slot gpu --remote /tmp/artifacts --local ./artifacts --recursive --concurrency 4
colab-headless-mcp inspect kernel --slot gpu
colab-headless-mcp inspect interrupt --slot gpu
colab-headless-mcp list --prune-stale
colab-headless-mcp delete --slot gpu
```

</details>

---

## Security & Development

- **Security**: OAuth `refresh_token`, `client_secret`, and allowlisted secrets remain strictly local (`0600` files in a `0700` dir on POSIX), remote Drive staging writes only short-lived 1-hour `access_token` JSON to RAM-only `/dev/shm`, default directory upload excludes block `.env*`, `client_secret*.json`, `colab_oauth.json`, `drive_token.json`, `*.pem`, `*.key`, `target/`, `build/`, and `dist/`, tar pack/unpack blocks traversal/symlink escapes, and MCP + CLI outputs/errors/results are automatically scrubbed. See [SECURITY.md](SECURITY.md) for the full threat model and [CHANGELOG.md](CHANGELOG.md) for release notes.
- **Development** (see [CONTRIBUTING.md](CONTRIBUTING.md)):

```bash
uv run --group dev ruff check .
uv run --group dev ruff format --check .
uv run --group dev mypy src/colab_headless_mcp
uv run --group dev pytest --cov=colab_headless_mcp -q
uv build
```

## Disclaimer & License

Unofficial community project — not affiliated with, endorsed by, or supported by Google. Users are responsible for complying with Google Colab's Terms of Service and monitoring their own compute-unit usage and billing.

Released under the [MIT License](LICENSE).
