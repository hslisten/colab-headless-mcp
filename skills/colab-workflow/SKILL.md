---
name: colab-workflow
description: >-
  Best-practice workflow for offloading heavy Python, data-processing, and GPU
  training jobs to headless Google Colab runtimes via colab-headless-mcp and Google Drive.
---

# Headless Google Colab Offloading Workflow

## 1. Two-Tier Storage Rule (Drive Cold Lake ↔ Colab Local NVMe)

Headless Colab runtimes provisioned through MCP do not use interactive browser `google.colab.drive.mount()`. Always stage data onto local Colab NVMe SSD (`/tmp/...`) before heavy compute:

1. Provision a named slot with `colab_ensure_runtime` (choose `cpu_highmem` for CPU-bound ETL/builds, or `gpu_l4` / `gpu_a100` / `gpu_t4_highmem` for GPU training).
2. Call `colab_bootstrap_drive` to inject a short-lived (~1 h) `rclone` access token into Colab kernel RAM. Re-call `colab_bootstrap_drive` before transfers if a session runs longer than 50 minutes.
3. Pull consolidated `.tar` archives or parallel slices (`rclone copy --transfers 16`) from your Drive remote into `/tmp/work`.
4. Run training or data pipelines strictly against `/tmp/work` on local NVMe.
5. Push output artifacts back to Google Drive via `rclone copy`, or download small results locally with `colab_download`.

## 2. Secret Isolation

- Never embed API keys, OAuth refresh tokens, or `rclone.conf` inside `colab_exec` code strings.
- Use `colab_bootstrap_drive` for Google Drive access and `colab_inject_secret` for operator-allowlisted API keys.

## 3. Compute-Unit Hygiene

- Keep long jobs in the foreground of `colab_exec` (which auto-continues across 600 s windows) rather than leaving the kernel idle behind detached background processes, which can trigger Colab idle reclamation.
- Reuse persistent sessions (`keep=true`) while iterating so large datasets remain warm in RAM.
- Always call `colab_delete` (and confirm with `colab_list`) as soon as outputs are safely synced.
