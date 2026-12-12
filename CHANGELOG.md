# Changelog

All notable changes to `colab-headless-mcp` are documented in this file.

## [0.6.0] - 2026-12-12

### Added
- **Native Google Drive OAuth 2.0 PKCE (`auth-drive`)**: new CLI command `colab-headless-mcp auth-drive` performs browser PKCE authorization for `https://www.googleapis.com/auth/drive` (automatically reusing `client_id`/`client_secret` from `colab_oauth.json` when `--client-secret` is omitted) and saves credentials locally with mode `0600` at `~/.config/colab-headless-mcp/drive_token.json`.
- **Native Google Drive v3 REST staging (`connect_drive` & `colab_drive`)**: `connect_drive` (CLI `connect-drive`) refreshes short-lived ~1 h access tokens locally via pure-stdlib HTTPS (`https://oauth2.googleapis.com/token`), writes only `/dev/shm/.colab_drive_token.json` (`0600`) on Colab with optional `auto_refresh_minutes` background hot-refresh, verifies quota via `GET /drive/v3/about?fields=storageQuota`, and automatically deploys the lightweight pure-Python `colab_drive` module to Colab's `site-packages`.
- **Production-grade `colab_drive` Python API & CLI**: provides `about()`, `ls()`, `exists()`, `mkdir()`, `download()`, `download_dir()`, and `upload()` plus `python -m colab_drive ...` for `job` `post_command` hooks — featuring gentle `25 MiB/s` single-stream rate limiting by default, `.part` atomic downloads with `Content-Length`/size verification, 16 MiB `uploadType=resumable` chunked uploads (create or overwrite), and automatic `401`/`429`/`5xx` exponential backoff with live token file re-reads.

### Changed / Removed
- **Complete removal of `rclone` runtime dependencies (breaking)**: removed `bootstrap_drive` / `bootstrap-drive`, `RCLONE_CONFIG`, local `rclone.conf` resolution, remote `rclone` binary installation, and `/dev/shm/.colab_rclone_ephemeral.conf` in favor of native Google OAuth 2.0 + Google Drive v3 REST (`auth-drive`, `connect_drive`, `colab_drive`).

## [0.5.0] - 2026-12-10

### Added
- **Granular `delete_runtime_on` policies & safe `kill` (`job`)**: `job(action="start")` now supports `delete_runtime_on="never" | "on_finish" | "on_success" | "always"`. Both `delete_runtime_on_exit=true` and `delete_runtime_on="on_finish"` delete the VM only on natural termination (`succeeded`/`failed`), never when a job is manually `killed`. `job(action="kill")` now defaults to `keep_runtime=true`, cancelling active auto-delete watchers before signaling so rare GPUs and staged `/tmp` caches stay intact for hot restarts. Added `job(action="watch")` to dynamically enable, update, or cancel auto-delete on already-running jobs.
- **Concurrent multi-slot fleet dashboard (`job(action="list", all_slots=true, tail_lines=...)`)**: aggregates slots in parallel via `ThreadPoolExecutor`, enriches each slot with `uptime_minutes`, `kernel_state`, and active lifecycle policies, and optionally attaches the last `N` non-empty log lines (`tail_lines=1..50`) alongside live GPU/RAM/disk telemetry in a single call.
- **Live slot rename & swap (`ensure_runtime(slot=..., rename_to=..., swap=...)`)**: atomically renames or swaps managed slot names in `StateStore` and migrates active keepalive, Drive auto-refresh, and job-exit watchers without restarting VMs.

### Changed
- **Cleaner unprefixed MCP tool names**: published tool names drop the redundant `colab_` prefix (`status`, `ensure_runtime`, `exec`, `job`, `inspect`, `upload`, `download`, `bootstrap_drive`, `inject_secret`, `list`, `delete`) to prevent `colab_colab_*` duplication in MCP hosts, while `McpStdioServer` continues to accept legacy `colab_*` aliases on `tools/call`.
- **Forward non-secret custom `client_id` to ephemeral Drive config (`bootstrap_drive`)**: when local `rclone.conf` specifies a custom OAuth `client_id`, `bootstrap_drive` writes only the non-secret `client_id` alongside the short-lived `access_token` into `/dev/shm/.colab_rclone_ephemeral.conf` (`client_secret` and `refresh_token` remain strictly local), eliminating rclone's shared `client_id` rate-limit notice on Colab.

## [0.4.0] - 2026-12-09

### Added
- **Live non-blocking hardware telemetry (`colab_job`)**: the detached `runner.py` supervisor now embeds live host telemetry (`cpu_load_1m`, `ram_used_gb`/`ram_total_gb`/`ram_pct`, `tmp_free_gb`/`tmp_total_gb`, and `nvidia-smi` GPU utilization/VRAM/temperature when present) into `meta.json` on launch and every 15 s heartbeat, returned automatically by `colab_job(action="status")` and `colab_job(action="list")` without touching the main Jupyter kernel.
- **Native shell command mode, `post_command` hooks & `delete_runtime_on_exit` (`colab_exec`, `colab_job`)**: run shell strings or argv lists directly via `command=` (plus local `.py` files via `path=`/`args=`) without Python `subprocess` boilerplate. `colab_job(action="start")` supports `post_command` (executed even on failure with `COLAB_JOB_ID`, `COLAB_JOB_EXIT_CODE`, `COLAB_JOB_DIR`, `COLAB_JOB_LOG` before marking terminal status) and `delete_runtime_on_exit=true` for zero-waste overnight runs.
- **Multi-slot job aggregation (`colab_job(action="list", all_slots=true)`)**: inspect detached jobs across every active managed slot in a single call.
- **Bounded capacity wait polling & idle keepalive (`colab_ensure_runtime`)**: support `wait_timeout_seconds` / `retry_interval_seconds` to keep polling a caller's minimum-spec priority list until capacity is allocated, and `keepalive_minutes` (with optional `auto_delete_on_expire=true` cost fuse) to prevent idle reclamation while skipping busy kernels.
- **Background Drive token auto-refresh (`colab_bootstrap_drive(auto_refresh_minutes=...)`)**: automatically force-mints fresh ~60 m `access_token`s locally every 15–55 minutes and hot-writes `/dev/shm/.colab_rclone_ephemeral.conf` on Colab so multi-hour detached jobs never hit 401 expiry while keeping `refresh_token` strictly on localhost.
- **Concurrent directory transfers & `.tar.gz` pack sync (`colab_upload`, `colab_download`)**: recursive Jupyter REST uploads/downloads now run with bounded concurrency (`concurrency=4`), and `colab_upload(pack=true)` packs filtered directories into a single `.tar.gz` with safe traversal-guarded extraction on Colab.

### Changed
- **Refactored modular architecture & leaner 11-tool surface**: extracted `schemas.py` and `lifecycle.py` from `tools.py`, folded `colab_run_script` into `colab_exec(path=..., args=...)` for full MCP/CLI symmetry, and added automatic background thread shutdown when `McpStdioServer` exits.

## [0.3.1] - 2026-12-09

### Added
- **Guaranteed fresh Drive tokens (`colab_bootstrap_drive`)**: parses the local `rclone` OAuth `expiry` timestamp (including Go nanosecond RFC3339 offsets) and automatically force-mints a brand-new ~60-minute `access_token` via an isolated `0600` temporary config whenever remaining TTL is below `min_ttl_seconds` (default: `2400` s / 40 min) or `force_refresh=true` — without mutating `~/.config/rclone/rclone.conf` or letting `refresh_token` leave localhost. Responses now include `token_expiry`, `ttl_seconds`, `token_refreshed`, and `verified_remote_quota`.
- **Fast mid-job Drive token hot-refresh (`verify_quota=false`)**: optional `verify_quota=false` (CLI `--no-verify-quota`) skips the redundant remote `rclone about` probe on Colab during live mid-job refreshes and reuses locally captured quota info.
- **Per-slot serialization lock (`ColabService`)**: serializes concurrent lifecycle/kernel-mutating calls targeting the same slot (`ensure_runtime`, `bootstrap_drive`, `inject_secret`, `job start/kill`, `delete`) to prevent duplicate VM creation and kernel races while keeping read-only inspection (`colab_inspect`, `colab_job status/logs/list`) completely non-blocking.
- **Short-lived `connectionInfo` cache**: `ColabUpstreamClient.get_connection_info` caches proxy URLs/JWTs up to 5 minutes (bounded 120 s before `expireTime`) with automatic invalidation on `delete_runtime` or proxy auth/timeout errors, eliminating redundant back-to-back `get_runtime` RPCs.

### Fixed
- **Non-blocking REST read retries (`jupyter.py` & `client.py`)**: `read_remote_bytes`, `tail_remote_file`, and `read_remote_range` (backing `colab_job status/logs/list` and `colab_inspect tail`) now automatically retry transient `TimeoutError` / `URLError` / `502`–`504` errors and refresh stale `connectionInfo` proxy JWTs on `401`/`403` or timeout; `list_kernels` and `list_remote_dir` similarly recover on stale `401`/`403`; idempotent upstream read RPCs (`get_runtime`, `list_runtimes`, `get_subscription`, `list_runtime_specs`) retry once on transient read timeouts.

## [0.3.0] - 2026-12-07

### Added
- **Concurrent MCP stdio dispatch**: `McpStdioServer` now executes `tools/call` requests concurrently on a bounded `ThreadPoolExecutor` with lock-protected stdout writes, backed by thread-safe `ColabUpstreamClient` session initialization (`RLock`), enabling parallel multi-slot operations and live `colab_inspect` checks while another slot executes.
- **Non-blocking kernel rescue (`colab_inspect` `interrupt` & `restart`)**: send `POST /api/kernels/<id>/interrupt` or `/restart` via Jupyter REST without destroying the Colab VM or losing `/tmp` NVMe cache.
- **Supervisor heartbeat & OOM/stall detection (`colab_job`)**: the detached `runner.py` supervisor refreshes `heartbeat_at` every 15 s; `status` and `list` flag jobs with stale heartbeats (>60 s) as `stalled` with a diagnostic `stale_warning`.
- **Incremental log streaming (`offset` cursor)**: `colab_job(action="logs")` and `colab_inspect(action="tail")` support an optional `offset` byte cursor returning `next_offset` and `eof` for clean incremental polling.
- **Recursive upload exclusions & transfer retries**: `colab_upload(recursive=true)` skips `.git`, `__pycache__`, `.venv`, `node_modules`, `*.pyc`, and `.DS_Store` by default (customizable via `exclude` / `--no-default-excludes`), and Jupyter upload/download calls automatically retry transient `429`/`502`/`503`/`504` and network errors with exponential backoff.
- **Stale slot detection & pruning**: `colab_status` and `colab_list` cross-check managed slots against server `active_runtimes`, marking reclaimed slots `stale: true` / `kernel_state: "terminated"` without wasted probes, and `colab_list(prune_stale=true)` (CLI `list --prune-stale`) cleans dead entries.
- **Cross-platform CI**: expanded GitHub Actions matrix to run `ubuntu-latest` (Python 3.10–3.13), `macos-latest`, and `windows-latest`.

### Fixed
- **`colab_job(action="kill")` explicit `runtime=` targeting**: `kill` now resolves or creates a session directly on the targeted `runtime` instead of falling back to `ensure_runtime_and_session` (which could hit the wrong slot or spawn a new VM), and checks for a busy main kernel before executing.

## [0.2.0] - 2026-12-07

### Added
- **Detached background jobs (`colab_job` / `cli job`)**: launch long-running Python scripts or inline code in isolated `start_new_session=True` subprocesses under `/tmp/colab-jobs/<job_id>/` with live unbuffered `output.log` and atomic `meta.json`. Supports `start`, `status`, `logs`, `list`, and `kill` while keeping the main Jupyter kernel idle and immune to HTTP stream drops.
- **Non-blocking runtime introspection (`colab_inspect` / `cli inspect`)**: inspect kernel `idle`/`busy` state (`/api/kernels`), list remote directories (`/api/contents`), and tail remote files/logs via HTTP `Range` requests (`/files`) strictly through Jupyter REST APIs even while a kernel is busy.
- **Smart hardware fallback provisioning (`colab_ensure_runtime`)**: support fallback aliases (`auto`, `gpu_best`, `tpu_best`, `cpu_best`) and comma-separated priority lists (e.g., `gpu_h100,gpu_a100_highmem,gpu_a100,gpu_l4`) that automatically step down on capacity, quota, or precondition rejections in a single call and report `fallback_attempts`.
- **Recursive directory transfer (`colab_upload` / `colab_download`)**: opt-in `recursive=true` (CLI `-r` / `--recursive`) directory upload and download with symlink-escape and path-traversal guards.
- **Slot observability**: `colab_status` and `colab_list` now include `uptime_minutes`, `idle_minutes`, and non-blocking `kernel_state` on managed slots.

### Changed
- **Resilient stream continuation (`colab_exec`)**: shortened per-window stream timeout from `630 s` to `240 s` (with `max_continuations` up to `72`), recovered complete SSE frames on `http.client.IncompleteRead`, and automatically retried `executionId` continuation across `IncompleteRead`, `http.client.HTTPException`, `OSError`, and `502`/`503`/`504` proxy drops.
- **Hot-refreshable RAM-only Drive staging (`colab_bootstrap_drive`)**: atomically writes a mode-`0600` ephemeral config into Linux RAM tmpfs (`/dev/shm/.colab_rclone_ephemeral.conf`, zero `refresh_token`) and removes shadowing `RCLONE_CONFIG_<REMOTE>_*` env vars so already-running `colab_job` subprocesses pick up refreshed 1-hour tokens live without restarting. Fails fast with an actionable message if the main kernel is busy.

### Security
- Redacted runtime proxy JWTs (`connectionInfo.token`) in `colab_status` and `colab_list` responses, and added JWT pattern scrubbing (`eyJ*.*.*`) to `redact_secrets`.

## [0.1.1] - 2026-12-06

### Fixed
- Resolved versioned `rclone` `SHA256SUMS` lookup during remote bootstrap.
- Guarded active named slots against conflicting in-place hardware spec changes.
- Added `uvx` zero-install quickstart documentation.

## [0.1.0] - 2026-12-06

### Added
- Initial open-source release of `colab-headless-mcp`: zero-dependency stdio MCP server and standalone CLI for headless Google Colab GPU/TPU/CPU runtimes, multi-slot state registry, 4 MiB chunked Jupyter file transfer, ephemeral Google Drive staging, and allowlist-only secret injection.
