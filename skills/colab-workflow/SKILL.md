---
name: colab-workflow
description: >-
  Best-practice workflow for offloading heavy Python, data-processing, and GPU
  training jobs to headless Google Colab runtimes via colab-headless-mcp and Google Drive.
---

# Headless Google Colab Offloading Workflow

## 1. Right-Sized Hardware & Two-Tier Storage (Drive Cold Lake ↔ Colab Local NVMe)

Headless Colab runtimes provisioned through MCP do not use interactive browser `google.colab.drive.mount()`. Match hardware to workload and always stage data onto local Colab NVMe SSD (`/tmp/...`) before heavy compute:

1. **Separate CPU vs GPU workloads & enforce minimum specs**:
   - Provision `cpu_highmem` (or `cpu_best`) for CPU-bound ETL, builds, and single-threaded data processing — never tie up a paid GPU runtime for CPU-only replay/preprocessing.
   - Provision `gpu_best` or an explicit minimum-spec priority list (e.g. `gpu_h100,gpu_a100_highmem,gpu_a100`) strictly for GPU training/inference. Pass `wait_timeout_seconds` (up to `600` s) + `retry_interval_seconds` to keep polling until an acceptable spec has capacity without downgrading below your floor.
   - For multi-step interactive sessions or idle gaps between phases, set bounded `keepalive_minutes` (up to `720` min; optionally `auto_delete_on_expire=true` to cap spend) on `ensure_runtime` — policies persist in `colab_runtime_state.json` and run inside the cross-session detached `daemon`, surviving MCP reconnects and CLI exits, skipping busy kernels automatically, and cancelling on `delete`. Use `ensure_runtime(slot=..., rename_to=..., swap=true)` to remap or swap slot names cleanly after fallback allocation without restarting VMs. When sharing one config directory across multiple projects, enable `COLAB_MCP_REQUIRE_SLOT=1` so mutating calls must pass an explicit `slot` or `runtime`.
2. **Stage input data (direct transfer vs native Google Drive v3 REST API)**:
   - **Local code & datasets**: use `upload` / `download` (`recursive=true` uses bounded concurrent REST transfers with `concurrency=4`; `upload` uses fast `os.walk` pruning and automatically skips build artifacts like `target/`, `build/`, `dist/` plus secrets like `.env*`, `client_secret*.json`, `*.pem`, `*.key`; pass `pack=true` on either `upload` or `download` for single-shot `.tar.gz` sync when the kernel is idle).
   - **Large Google Drive datasets** *(two-step native workflow — requires one-time local `colab-headless-mcp auth-drive`)*:
     1. Call `connect_drive(slot=..., auto_refresh_minutes=45)` to mint a guaranteed-fresh (~1 h) `access_token` locally, write it atomically into RAM-only `/dev/shm/.colab_drive_token.json` (`0600`, zero `refresh_token` or `client_secret`), and deploy the pure-Python `colab_drive` module into Colab's `site-packages`.
     2. Inside Colab Python scripts (or shell `python -m colab_drive ...`), pull/read/manage datasets via **`import colab_drive`**:
        ```python
        import colab_drive

        manifest = colab_drive.read_bytes("datasets/manifest.json")
        colab_drive.download_dir(
            "datasets/train",
            "/tmp/work/train",
            suffix=".parquet",
            max_mb_s=25.0,
            workers=1,
            skip_existing=True,
            recursive=True,
            verify_md5=True,
        )
        ```
   - **Anti-abuse & reliability best practices**:
     - Keep default gentle single-stream throttling (`max_mb_s=25.0`, `workers=1`) rather than aggressive multi-stream bursts to avoid triggering Colab network throttling or VM reclamation.
     - `colab_drive` reuses thread-local `requests.Session()` pools, writes `.part` temporary files with `Content-Length` + Drive size checks, and supports `verify_md5=True` to catch same-size updated files.
     - For multi-hour Drive jobs (>50 min), keep `auto_refresh_minutes=45` active so the cross-session daemon refreshes `/dev/shm/.colab_drive_token.json` every 45 minutes — `colab_drive` dynamically re-reads the token file on every request and uses extended jittered `401`/`429`/`5xx` backoff covering the daemon's 60 s busy-kernel retry window.
3. **Compute on NVMe `/tmp` & sync outputs**:
   - Run training or ETL strictly against `/tmp/work` on local NVMe.
   - Push output artifacts back to Drive via `colab_drive.upload("/tmp/work/ckpt.pt", "runs/exp01")` or `colab_drive.upload_dir("/tmp/work/bundle", "runs/exp01/bundle", skip_existing=True, verify_md5=True)` (16 MiB `uploadType=resumable` chunked uploads with `308 Range` offset reconciliation), remove obsolete archives via `colab_drive.delete("runs/old/tmp.tar.gz", missing_ok=True)` (`python -m colab_drive rm ...`), or pull files/directories locally with `download(recursive=true)` / `download(pack=true)`.

## 2. Short Interactive Steps vs Autonomous Detached Jobs

- **Short interactive steps (< 4 min)**: use `exec` — accepts inline Python (`code`), a local `.py` file (`path` + `args`), or a shell/argv command (`command` + optional `workdir`) with 240 s auto-continuing stream windows.
- **Long or overnight jobs (> 5–10 min)**: prefer **`job(action="start", ...)`** over a blocking `exec`:
  - Accepts `code`, local `path` (+ `args`), or shell/argv `command` (+ `workdir`).
  - Runs in a detached process group with unbuffered live logs at `/tmp/colab-jobs/<job_id>/output.log`, atomic `meta.json`, and **live non-blocking telemetry** (`cpu_load_1m`, RAM, `/tmp` free disk, and `nvidia-smi` GPU utilization/VRAM/temperature) updated every 15 s.
  - Set `hold_kernel=true` when the local computer may go offline during a long run: it uses a dedicated `held-*` kernel session that stays busy on Colab until the job finishes while keeping the main kernel free (experimental for >90 min runs; does not bypass Colab's hard VM ceilings; idle `held-*` sessions are cleaned up best-effort on new held starts and `kill`).
  - Use `post_command` to sync logs/checkpoints back to Drive via `python -m colab_drive upload ...` even if the main command fails (`COLAB_JOB_ID`, `COLAB_JOB_EXIT_CODE`, `COLAB_JOB_DIR`, `COLAB_JOB_LOG` are injected automatically) before terminal status is recorded.
  - Set `delete_runtime_on="on_finish"` (or `delete_runtime_on_exit=true`) for unattended/overnight GPU jobs so the cross-session daemon destroys the VM automatically (with idempotent retries and `pending_delete` persistence) on natural completion (`succeeded`/`failed`) while staying alive on manual `kill` (`keep_runtime=true` by default; manual `kill` also skips `post_command` and can terminate stuck `post_command` hooks cleanly). Use `job(action="watch", ...)` to adjust the policy mid-run.
  - Use `job(action="list", all_slots=true, tail_lines=3)` to inspect every active slot's GPU/RAM telemetry, kernel state, lifecycle policies, and recent log lines concurrently in one call.

## 3. Non-Blocking Observability & Kernel Rescue

- Never guess if a kernel is stuck or queue another blocking `exec` behind a busy kernel:
  - Call `inspect(action="kernel", slot=...)` (returns `idle`/`busy` in < 1 s via Jupyter REST).
  - Call `inspect(action="ls", remote_path="/tmp/work", slot=...)` or `inspect(action="tail", remote_path="/tmp/...", offset=..., slot=...)` to inspect files and stream logs without touching the Python kernel.
  - If an `exec` cell hangs or infinite-loops, rescue it with `inspect(action="interrupt", slot=...)` (or `action="restart"`) without destroying the VM or losing `/tmp` data.
  - For detached `job` runs, inspect `telemetry` + `log_tail` via `job(action="status")`, stream deltas with `job(action="logs", offset=<prev next_offset>)`, and watch for `status="stalled"` (missing supervisor heartbeat after OOM or runtime reset).

## 4. Secret Isolation & Compute-Unit Hygiene

- Never embed API keys, OAuth `refresh_token`s, `client_secret`s, or `drive_token.json` inside `exec` or `job` payloads.
- Use `connect_drive` for ephemeral RAM-only Drive access and `inject_secret` for operator-allowlisted API keys.
- Check `status` / `list` (`uptime_minutes`, `kernel_state`, `keepalive`, `drive_auto_refresh`) and **always** call `delete` (or `delete_runtime_on="on_finish"` / `auto_delete_on_expire=true`) and confirm `0` active runtimes via `list` as soon as work is done.
