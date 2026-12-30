# Changelog

All notable changes to `colab-headless-mcp` are documented in this file.

## [0.7.1] - 2026-12-30

### Added
- **Execute rate-limit backoff (contributed by `@SmartManoj`, #1)**: `execute_code` calls refused by Google's per-minute limit (`HTTP 429` / `RESOURCE_EXHAUSTED`) now retry with jittered exponential backoff (5–60 s) using the same `executionId` without consuming continuation windows, emitting MCP progress and honoring cancellation via `CallContext.sleep`.
- **`job(action="start", hold_kernel=true)` / `job start --hold-kernel` (contributed by `@SmartManoj`, #1)**: runs a detached job inside a dedicated `held-*` kernel session that stays busy on Colab until the job finishes, keeping the runtime alive even if the local machine goes offline while leaving the main kernel free for `exec`, Drive refreshes, and `inspect`. Busy checks and `interrupt`/`restart` skip `held-*` kernels; idle `held-*` sessions are cleaned up best-effort on new held starts and `kill`. *Experimental for runs longer than ~90 minutes; does not bypass Colab's hard VM ceilings.*
- **Paid-tier guard (`COLAB_MCP_REQUIRE_PAID_OK=1`, contributed by `@SmartManoj`, #1)**: opt-in guard that blocks creating a new runtime on non-free tiers until `ensure_runtime(paid_ok=true)` / `ensure --paid-ok` is explicitly passed (allows `FREE`/`NONE` tiers and fails closed if tier cannot be read).
- **Custom MCP server instructions (`COLAB_MCP_INSTRUCTIONS_FILE`, contributed by `@SmartManoj`, #1)**: optional text file returned as `initialize.result.instructions` (truncated cleanly at 4,000 characters with a notice, and warns if unreadable).

### Changed
- **CI workflow**: upgraded `astral-sh/setup-uv` to `v10.4.2` (native Node.js 24), added `timeout-minutes: 10`, and removed duplicate `tags: ["v*"]` triggers so releases no longer launch redundant CI runs.

## [0.7.0] - 2026-12-22

### Added
- **Cross-session persistent lifecycle daemon (`daemon.py`, `colab-headless-mcp daemon [run|status|stop]`)**: keepalive, Drive token auto-refresh, and job-exit auto-delete policies now persist inside `colab_runtime_state.json` (visible across every MCP session and CLI call) and execute inside an on-demand detached single-instance daemon guarded by cross-platform OS advisory locks (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows). Survives MCP reconnects, IDE restarts, and one-shot CLI exits, and auto-exits once no active policies remain.
- **Production-grade `colab_drive` sync APIs (`remote_drive.py`)**: added thread-local `requests.Session()` connection pooling, `read_bytes()` / CLI `cat`, `delete(permanent=False, missing_ok=False)` / CLI `rm`, `upload_dir()` / CLI `upload-dir`, recursive `download_dir(..., recursive=True, verify_md5=True)`, `md5Checksum` + `modifiedTime` metadata (`orderBy="modifiedTime desc"`), per-path `mkdir` locking, jittered backoff with extended `401` retry window covering daemon `busy_retry_s`, and resumable upload `308 Range` / `bytes */<size>` offset reconciliation.
- **Symmetric `download(pack=true)` (`--pack`)**: packs remote directories into `.tar.gz` on Colab, downloads with `Content-Length` integrity checking, cleans up the temporary remote archive via REST `DELETE`, and unpacks safely locally with symlink/hardlink/FIFO/traversal guards.
- **Multi-project safety (`COLAB_MCP_REQUIRE_SLOT=1`)**: optionally requires explicit `slot` (or `runtime`) on mutating and single-slot operations to prevent accidentally touching the shared `default_slot`.
- **MCP progress & cancellation (`server.py`)**: emits `notifications/progress` when `_meta.progressToken` is supplied during `ensure_runtime` polling and transfers, and handles `notifications/cancelled` to interrupt polling/transfers cleanly.

### Fixed
- **Idempotent `delete_runtime` & retry-backed auto-delete (`client.py`, `lifecycle.py`, `daemon.py`)**: retries `delete_runtime` on transient `429`/`5xx`/timeout errors and treats `404`/`NOT_FOUND` as already deleted. Auto-delete no longer swallows exceptions — failures retry with backoff, record redacted `last_error`, and persist `pending_delete` across daemon ticks until deletion succeeds.
- **Race-free `job` runner & `kill` (`jobs.py`, `tools.py`)**: captures startup failures (`runner.err` + `startup_error` in `meta.json`) instead of swallowing to `DEVNULL` or returning `ok: true, status: "starting"`; guards active `job_id` against duplicate overwrite; tracks `post_pid`/`post_pgid` so stuck `post_command` hooks can be killed; routes `SIGTERM` to `runner_pid` without external `meta.json` overwrite races (graceful `SIGTERM` exits report `killed` and skip `post_command`); wraps all `meta` mutations under `meta_lock`.
- **Session sync, Jupyter REST `401` recovery & integrity (`tools.py`, `jupyter.py`)**: `new_session=True` updates active keepalive and Drive refresher sessions; `upload*`, `download*`, `interrupt_kernel`, `restart_kernel`, and `delete_remote_file` auto-refresh expired proxy JWTs on `401`/`403` via thread-safe `_ConnBox`; `_download_file_with_conn` rejects truncated `Content-Length` mismatches and retries.
- **Fast `os.walk` pruning & safer default upload excludes (`jupyter.py`)**: replaced full `rglob("*")` scan with in-place `os.walk` pruning; expanded `DEFAULT_UPLOAD_EXCLUDES` with `target`, `dist`, `build`, `*.egg-info`, `.env`, `.env.*`, `client_secret*.json`, `colab_oauth.json`, `drive_token.json`, `*.pem`, `*.key`; changed non-empty `exclude` to append by default (`use_default_excludes=false` or legacy `exclude=[]` disables defaults).
- **Streaming `exec(command=...)`, locking & faster `status` (`tools.py`)**: `_build_command_wrapper` streams stdout/stderr live via `Popen`; `handle_exec` acquires `_slot_lock`; `handle_inject_secret` fast-fails when kernel is busy; `handle_status` runs upstream RPCs and slot kernel probes concurrently.

### Security
- Redacted `structured["result"]` in `execute_in_session`, CLI unhandled errors in `cli.py`, and all `create_session` error paths in `tools.py`.
- Added `GOCSPX-*` and `Authorization: token ...` patterns to `redact_secrets` and created POSIX config directories with mode `0700`.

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

[0.7.1]: https://github.com/hslisten/colab-headless-mcp/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/hslisten/colab-headless-mcp/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/hslisten/colab-headless-mcp/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/hslisten/colab-headless-mcp/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/hslisten/colab-headless-mcp/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/hslisten/colab-headless-mcp/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/hslisten/colab-headless-mcp/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hslisten/colab-headless-mcp/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/hslisten/colab-headless-mcp/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hslisten/colab-headless-mcp/releases/tag/v0.1.0
