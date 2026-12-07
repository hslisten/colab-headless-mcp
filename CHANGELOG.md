# Changelog

All notable changes to `colab-headless-mcp` are documented in this file.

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
