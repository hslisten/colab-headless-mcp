---
name: colab-workflow
description: >-
  Best-practice workflow for offloading heavy Python, data-processing, and GPU
  training jobs to headless Google Colab runtimes via colab-headless-mcp and Google Drive.
---

# Headless Google Colab Offloading Workflow

## 1. Right-Sized Hardware & Two-Tier Storage (Drive Cold Lake ↔ Colab Local NVMe)

Headless Colab runtimes provisioned through MCP do not use interactive browser `google.colab.drive.mount()`. Match hardware to workload and always stage data onto local Colab NVMe SSD (`/tmp/...`) before heavy compute:

1. **Separate CPU vs GPU workloads**:
   - Provision `cpu_highmem` (or `cpu_best`) for CPU-bound ETL, builds, and single-threaded data processing — never tie up a paid GPU runtime for CPU-only replay/preprocessing.
   - Provision `gpu_best` (or an explicit fallback list like `gpu_h100,gpu_a100_highmem,gpu_a100,gpu_l4`) strictly for GPU training/inference. `colab_ensure_runtime` automatically steps down on capacity/precondition rejections in a single call.
2. **Stage input data (direct upload vs optional Drive staging)**:
   - **Small/medium local files & code** (no `rclone` needed): transfer directly with `colab_upload` / `colab_download` (`recursive=true` for directories).
   - **Large Google Drive datasets** *(optional; requires local `rclone` configured with a Drive remote)*: call `colab_bootstrap_drive` to install SHA256-verified `rclone` on Colab and write a short-lived (~1 h) `access_token` into RAM-only `/dev/shm/.colab_rclone_ephemeral.conf` (`0600`, zero `refresh_token`), then pull consolidated `.tar` archives or parallel slices (`rclone copy --transfers 16`) from Drive into `/tmp/work`.
   - Re-call `colab_bootstrap_drive` every ~45–50 minutes during multi-hour Drive jobs; detached `colab_job` subprocesses pick up the refreshed token live without restarting.
3. **Compute on NVMe `/tmp` & sync outputs**:
   - Run training or ETL strictly against `/tmp/work` on local NVMe.
   - Push output artifacts back to Drive via `rclone copy` (if using Drive), or pull files/directories locally with `colab_download` (`recursive=true` for directories).

## 2. Short Interactive Steps vs Long Background Jobs

- **Short interactive cells (< 4 min)**: use `colab_exec` (240 s stream windows with automatic `executionId` continuation across transient proxy drops). Keep in-memory state warm across quick steps.
- **Long jobs (> 5–10 min)**: prefer **`colab_job(action="start", ...)`** over a single blocking `colab_exec`:
  - Runs in a detached subprocess with unbuffered live logs at `/tmp/colab-jobs/<job_id>/output.log` and atomic status in `meta.json`.
  - Cannot be killed by HTTP proxy stream drops (`IncompleteRead` / `502`).
  - Keeps the main Jupyter kernel **idle** so you can monitor progress (`colab_job(action="status")` / `action="logs"`), inspect files (`colab_inspect(action="ls")` / `"tail"`), check GPU/RAM, and hot-refresh the Drive token via `colab_bootstrap_drive` at any time.
  - Note on Colab idle reclamation: during multi-hour detached jobs, send a brief heartbeat (`colab_exec("print('keepalive')")`) every ~15–20 minutes so Colab recognizes the runtime as active.

## 3. Non-Blocking Observability & Kernel Rescue

- Never guess if a kernel is stuck or queue another blocking `colab_exec` behind a busy kernel:
  - Call `colab_inspect(action="kernel", slot=...)` (returns `idle`/`busy` in < 1 s via Jupyter REST).
  - Call `colab_inspect(action="ls", remote_path="/tmp/work", slot=...)` or `colab_inspect(action="tail", remote_path="/tmp/...", offset=..., slot=...)` to check disk outputs and stream incremental logs without touching the Python kernel.
  - If a `colab_exec` cell hangs or infinite-loops, rescue it with `colab_inspect(action="interrupt", slot=...)` (or `action="restart"`) without destroying the VM or losing staged `/tmp` data.
  - For detached `colab_job` runs, pass `offset=<prev next_offset>` to `colab_job(action="logs")` for incremental log polling, and watch for `status="stalled"` (missing supervisor heartbeat after OOM or runtime reset).

## 4. Secret Isolation & Compute-Unit Hygiene

- Never embed API keys, OAuth refresh tokens, or `rclone.conf` inside `colab_exec` or `colab_job` code strings.
- Use `colab_bootstrap_drive` for Drive access and `colab_inject_secret` for operator-allowlisted API keys.
- Check `colab_status` / `colab_list` (`uptime_minutes`, `kernel_state`) and **always** call `colab_delete` (and confirm with `colab_list`) as soon as outputs are safely synced.
