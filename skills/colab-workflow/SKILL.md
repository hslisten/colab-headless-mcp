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
   - For multi-step interactive sessions or idle gaps between phases, set bounded `keepalive_minutes` (up to `720` min; optionally `auto_delete_on_expire=true` to cap spend) on `colab_ensure_runtime` — the background keepalive skips busy kernels automatically and cancels on `colab_delete`.
2. **Stage input data (direct transfer vs optional Drive staging)**:
   - **Local code & datasets** (no `rclone` needed): use `colab_upload` / `colab_download` (`recursive=true` uses bounded concurrent REST transfers with `concurrency=4`; pass `pack=true` on `colab_upload` for single-shot `.tar.gz` repo sync in ~2–3 s when the kernel is idle).
   - **Large Google Drive datasets** *(optional; requires local `rclone` configured with a Drive remote)*: call `colab_bootstrap_drive` to install SHA256-verified `rclone` on Colab and write a guaranteed-fresh (~1 h) `access_token` into RAM-only `/dev/shm/.colab_rclone_ephemeral.conf` (`0600`, zero `refresh_token`), then pull consolidated archives or parallel slices (`rclone copy --transfers 16`) from Drive into `/tmp/work`.
   - For multi-hour Drive jobs (>50 min), pass `auto_refresh_minutes=45` to `colab_bootstrap_drive` so the local MCP server automatically force-mints fresh ~60 m tokens and hot-writes `/dev/shm` every 45 minutes without restarting detached jobs (or re-call `colab_bootstrap_drive(verify_quota=false)` for a ~2 s manual hot-refresh).
3. **Compute on NVMe `/tmp` & sync outputs**:
   - Run training or ETL strictly against `/tmp/work` on local NVMe.
   - Push output artifacts back to Drive via `rclone copy` (or a `colab_job` `post_command` hook), or pull files/directories locally with `colab_download(recursive=true)`.

## 2. Short Interactive Steps vs Autonomous Detached Jobs

- **Short interactive steps (< 4 min)**: use `colab_exec` — accepts inline Python (`code`), a local `.py` file (`path` + `args`), or a shell/argv command (`command` + optional `workdir`) with 240 s auto-continuing stream windows.
- **Long or overnight jobs (> 5–10 min)**: prefer **`colab_job(action="start", ...)`** over a blocking `colab_exec`:
  - Accepts `code`, local `path` (+ `args`), or shell/argv `command` (+ `workdir`).
  - Runs in a detached process group with unbuffered live logs at `/tmp/colab-jobs/<job_id>/output.log`, atomic `meta.json`, and **live non-blocking telemetry** (`cpu_load_1m`, RAM, `/tmp` free disk, and `nvidia-smi` GPU utilization/VRAM/temperature) updated every 15 s.
  - Use `post_command` to sync logs/checkpoints back to Drive even if the main command fails (`COLAB_JOB_ID`, `COLAB_JOB_EXIT_CODE`, `COLAB_JOB_DIR`, `COLAB_JOB_LOG` are injected automatically) before terminal status is recorded.
  - Set `delete_runtime_on_exit=true` for unattended/overnight GPU jobs so the VM is destroyed automatically once the job and its `post_command` finish.
  - Use `colab_job(action="list", all_slots=true)` to inspect all detached jobs across every active slot in one call.

## 3. Non-Blocking Observability & Kernel Rescue

- Never guess if a kernel is stuck or queue another blocking `colab_exec` behind a busy kernel:
  - Call `colab_inspect(action="kernel", slot=...)` (returns `idle`/`busy` in < 1 s via Jupyter REST).
  - Call `colab_inspect(action="ls", remote_path="/tmp/work", slot=...)` or `colab_inspect(action="tail", remote_path="/tmp/...", offset=..., slot=...)` to inspect files and stream logs without touching the Python kernel.
  - If a `colab_exec` cell hangs or infinite-loops, rescue it with `colab_inspect(action="interrupt", slot=...)` (or `action="restart"`) without destroying the VM or losing `/tmp` data.
  - For detached `colab_job` runs, inspect `telemetry` + `log_tail` via `colab_job(action="status")`, stream deltas with `colab_job(action="logs", offset=<prev next_offset>)`, and watch for `status="stalled"` (missing supervisor heartbeat after OOM or runtime reset).

## 4. Secret Isolation & Compute-Unit Hygiene

- Never embed API keys, OAuth refresh tokens, or `rclone.conf` inside `colab_exec` or `colab_job` payloads.
- Use `colab_bootstrap_drive` for Drive access and `colab_inject_secret` for operator-allowlisted API keys.
- Check `colab_status` / `colab_list` (`uptime_minutes`, `kernel_state`, `keepalive`, `drive_auto_refresh`) and **always** call `colab_delete` (or `delete_runtime_on_exit=true` / `auto_delete_on_expire=true`) and confirm `0` active runtimes via `colab_list` as soon as work is done.
