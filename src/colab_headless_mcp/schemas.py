"""MCP tool schema definitions and registry builder for `ColabService`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from colab_headless_mcp import jobs, jupyter
from colab_headless_mcp.config import MAX_CONTINUATIONS_LIMIT, valid_specs_summary
from colab_headless_mcp.lifecycle import (
    JOB_DELETE_POLICIES,
    MAX_DRIVE_AUTO_REFRESH_MINUTES,
    MAX_KEEPALIVE_MINUTES,
    MIN_DRIVE_AUTO_REFRESH_MINUTES,
)

if TYPE_CHECKING:
    from colab_headless_mcp.tools import ColabService

MAX_WAIT_TIMEOUT_S = 600


def build_tool_registry(service: ColabService) -> dict[str, dict[str, Any]]:
    """Build the complete MCP tool metadata + bound handler dispatch map."""
    specs_text = valid_specs_summary()
    return {
        "status": {
            "title": "Check Colab subscription, eligible hardware specs, and active runtimes",
            "description": (
                "Query Google Colab subscription tier, eligible hardware accelerators "
                "(GPU/TPU/CPU), sanitized active runtimes (proxy JWTs redacted), and local "
                "slot uptime, kernel state, active keepalive, and Drive auto-refresh diagnostics."
            ),
            "inputSchema": {"type": "object", "properties": {}},
            "handler": service.handle_status,
        },
        "ensure_runtime": {
            "title": "Create, reuse, wait-poll, keepalive, or rename/swap a Colab runtime slot",
            "description": (
                "Provision or reuse an active Colab runtime and persistent Python kernel "
                "session. Supports smart fallback aliases (auto, gpu_best, tpu_best, cpu_best) "
                "or comma-separated minimum-spec priority lists (e.g. "
                "'gpu_h100,gpu_a100_highmem,gpu_a100'). Set wait_timeout_seconds to poll until "
                "an acceptable spec becomes available, keepalive_minutes (with optional "
                "auto_delete_on_expire) to prevent idle reclamation for a bounded duration, or "
                "rename_to (with optional swap=true) to remap/swap active slot names without "
                "restarting VMs. Keepalive policies persist in state.json and are supervised by "
                "an on-demand cross-session daemon. "
                f"Valid specs: {specs_text}."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {
                        "type": "string",
                        "description": (
                            "Hardware spec, alias (auto/gpu_best/tpu_best/cpu_best), or "
                            "comma-separated fallback priority list (default: auto)"
                        ),
                    },
                    "slot": {
                        "type": "string",
                        "description": "Named slot for parallel multi-runtime orchestration",
                    },
                    "rename_to": {
                        "type": "string",
                        "description": (
                            "Rename an existing managed slot (and migrate its keepalive/Drive/"
                            "job-watch controllers) without restarting the VM"
                        ),
                    },
                    "swap": {
                        "type": "boolean",
                        "description": (
                            "When rename_to already exists as an active slot, atomically swap "
                            "the two slots and their controllers (default: false)"
                        ),
                    },
                    "new_session": {
                        "type": "boolean",
                        "description": "Start a fresh Python kernel session on the runtime",
                    },
                    "wait_timeout_seconds": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_WAIT_TIMEOUT_S,
                        "description": (
                            "Max seconds to poll when no candidate spec has capacity "
                            f"(0..{MAX_WAIT_TIMEOUT_S}, default: 0)"
                        ),
                    },
                    "retry_interval_seconds": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 120,
                        "description": (
                            "Seconds between capacity poll retries when wait_timeout_seconds > 0 "
                            "(default: 20)"
                        ),
                    },
                    "keepalive_minutes": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_KEEPALIVE_MINUTES,
                        "description": (
                            "Optional bounded idle-keepalive duration in minutes "
                            f"(1..{MAX_KEEPALIVE_MINUTES}; 0 disables active keepalive)"
                        ),
                    },
                    "auto_delete_on_expire": {
                        "type": "boolean",
                        "description": (
                            "Automatically delete the runtime when keepalive_minutes expires "
                            "to cap compute-unit spend (default: false)"
                        ),
                    },
                    "paid_ok": {
                        "type": "boolean",
                        "description": (
                            "Confirm that the user agreed to create a new runtime on a paid "
                            "tier (only required when COLAB_MCP_REQUIRE_PAID_OK is enabled; "
                            "default: false)"
                        ),
                    },
                },
            },
            "handler": service.handle_ensure_runtime,
        },
        "exec": {
            "title": "Execute Python code, a local script, or a shell command on Colab",
            "description": (
                "Execute inline Python (`code`), a local `.py` file (`path` + `args`), or a "
                "shell/argv command (`command`) inside a persistent Colab session. Uses 240 s "
                "stream windows with automatic executionId continuation across transient proxy "
                "drops. For long jobs (>10 min), prefer `job` so the kernel stays responsive."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Inline Python source code to execute",
                    },
                    "path": {
                        "type": "string",
                        "description": "Local .py script path to run as __main__ on Colab",
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "CLI arguments for sys.argv when using 'path'",
                    },
                    "command": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ],
                        "description": "Shell command string or argv list to execute on Colab",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional remote working directory (for 'command')",
                    },
                    "spec": {
                        "type": "string",
                        "description": f"Hardware spec if creating a runtime ({specs_text})",
                    },
                    "slot": {
                        "type": "string",
                        "description": "Optional named machine slot",
                    },
                    "keep": {
                        "type": "boolean",
                        "description": "Keep runtime alive after execution (default: true)",
                    },
                    "max_continuations": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_CONTINUATIONS_LIMIT,
                        "description": "Max 4-minute continuation windows (default: 6)",
                    },
                },
            },
            "handler": service.handle_exec,
        },
        "job": {
            "title": "Run and monitor detached background jobs with live telemetry on Colab",
            "description": (
                "Manage detached background Python or shell jobs under /tmp/colab-jobs/<job_id>/ "
                "without blocking the main Jupyter kernel or risking HTTP proxy drops. "
                "Auto-delete watchers persist across sessions via the on-demand daemon. "
                "Actions: 'start' (launch inline `code`, local `.py` `path`, or shell `command`, "
                "with optional `post_command` artifact hook and `delete_runtime_on` / "
                "`delete_runtime_on_exit` policy), 'status' (non-blocking meta.json + live "
                "GPU/RAM/disk telemetry + log tail), 'logs' (non-blocking Range tail or "
                "incremental `offset` stream), 'list' (single slot or concurrent `all_slots=true` "
                "fleet dashboard with optional `tail_lines`), 'kill' (terminate process group; "
                "preserves runtime by default via `keep_runtime=true` so `/tmp` cache stays "
                "intact), 'watch' (enable/update/disable runtime auto-delete on a running job)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["start", "status", "logs", "list", "kill", "watch"],
                        "description": "Job lifecycle action",
                    },
                    "job_id": {
                        "type": "string",
                        "description": "Job identifier (auto-generated on start if omitted)",
                    },
                    "code": {
                        "type": "string",
                        "description": "Inline Python source code (for action='start')",
                    },
                    "path": {
                        "type": "string",
                        "description": "Local .py script path (for action='start')",
                    },
                    "command": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ],
                        "description": "Shell command string or argv list (for action='start')",
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "CLI arguments for sys.argv (for Python code/path start)",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Remote working directory (for action='start')",
                    },
                    "post_command": {
                        "type": "string",
                        "description": (
                            "Optional shell command run after main process exits (even on "
                            "failure) before terminal status; receives COLAB_JOB_ID, "
                            "COLAB_JOB_EXIT_CODE, COLAB_JOB_DIR, COLAB_JOB_LOG"
                        ),
                    },
                    "hold_kernel": {
                        "type": "boolean",
                        "description": (
                            "For action='start': run the job in a dedicated kernel session "
                            "(`held-*`) that stays busy until the job ends so Colab sees "
                            "activity even if the local machine goes offline (leaves the main "
                            "kernel free). Experimental for >90 min runs and does not bypass "
                            "Colab's hard runtime ceilings (default: false)"
                        ),
                    },
                    "delete_runtime_on": {
                        "type": "string",
                        "enum": list(JOB_DELETE_POLICIES),
                        "description": (
                            "Runtime auto-delete policy for action='start' or 'watch': "
                            "'never' (default), 'on_finish' (delete on succeeded/failed, keep VM "
                            "if manually killed), 'on_success' (delete only on succeeded), "
                            "'always' (delete on succeeded/failed/killed)"
                        ),
                    },
                    "delete_runtime_on_exit": {
                        "type": "boolean",
                        "description": (
                            "Shorthand for delete_runtime_on='on_finish' (automatically deletes "
                            "the runtime when the job finishes naturally, while preserving the "
                            "VM if manually killed; default: false)"
                        ),
                    },
                    "keep_runtime": {
                        "type": "boolean",
                        "description": (
                            "For action='kill': cancel any active auto-delete watcher before "
                            "killing so the VM and /tmp data stay alive for restarts "
                            "(default: true)"
                        ),
                    },
                    "all_slots": {
                        "type": "boolean",
                        "description": (
                            "Aggregate detached jobs, telemetry, and slot diagnostics "
                            "concurrently across every active managed slot "
                            "(for action='list', default: false)"
                        ),
                    },
                    "tail_lines": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": jobs.MAX_LIST_TAIL_LINES,
                        "description": (
                            "For action='list': attach last N non-empty log lines per job "
                            f"(0..{jobs.MAX_LIST_TAIL_LINES}, default: 0)"
                        ),
                    },
                    "tail_bytes": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": jupyter.MAX_TAIL_BYTES,
                        "description": "Trailing or chunk log bytes to return on status/logs/list",
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "Byte offset for incremental forward reading on action='logs' "
                            "(pass previous next_offset to stream new output)"
                        ),
                    },
                    "force": {
                        "type": "boolean",
                        "description": "Send SIGKILL instead of SIGTERM (for action='kill')",
                    },
                    "spec": {
                        "type": "string",
                        "description": "Hardware spec if creating a runtime on start",
                    },
                    "slot": {"type": "string", "description": "Optional named machine slot"},
                    "runtime": {"type": "string", "description": "Optional runtime name"},
                },
                "required": ["action"],
            },
            "handler": service.handle_job,
        },
        "inspect": {
            "title": "Non-blocking inspection and kernel control on Colab",
            "description": (
                "Inspect or rescue a running Colab runtime strictly via Jupyter REST APIs "
                "without blocking on Python kernel execution (works even when the kernel is "
                "busy). Actions: 'kernel' (idle/busy state), 'ls' (list remote directory), "
                "'tail' (HTTP Range read from end or from byte 'offset'), 'interrupt' "
                "(send KeyboardInterrupt to a busy kernel), 'restart' (restart kernel "
                "without destroying the VM or /tmp)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["kernel", "ls", "tail", "interrupt", "restart"],
                        "description": "Inspection or kernel control action (default: kernel)",
                    },
                    "remote_path": {
                        "type": "string",
                        "description": "Remote file or directory path (for ls/tail)",
                    },
                    "tail_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": jupyter.MAX_TAIL_BYTES,
                        "description": "Max bytes to read for action='tail' (default: 8192)",
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "Optional byte offset for forward incremental reading on action='tail'"
                        ),
                    },
                    "kernel_id": {
                        "type": "string",
                        "description": (
                            "Optional Jupyter kernel ID for action='interrupt' or 'restart' "
                            "(when omitted, hold_kernel job kernels are skipped)"
                        ),
                    },
                    "slot": {"type": "string", "description": "Optional named machine slot"},
                    "runtime": {"type": "string", "description": "Optional runtime name"},
                },
            },
            "handler": service.handle_inspect,
        },
        "upload": {
            "title": "Upload a local file or directory to Colab",
            "description": (
                "Upload binary/archive files (or directories with recursive=true) directly to "
                "Colab via Jupyter connectionInfo (4 MiB chunked transfer, bounded concurrent "
                "directory uploads). Optionally set pack=true on directory uploads for single-shot "
                "`.tar.gz` compression and remote extraction."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "local_path": {
                        "type": "string",
                        "description": "Local source file or directory path",
                    },
                    "remote_path": {
                        "type": "string",
                        "description": "Remote destination (relative paths anchor at /content)",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Upload a local directory recursively (default: false)",
                    },
                    "pack": {
                        "type": "boolean",
                        "description": (
                            "Pack directory into a single `.tar.gz` archive and extract on Colab "
                            "(faster for many small files; requires idle kernel, default: false)"
                        ),
                    },
                    "concurrency": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "description": (
                            "Parallel file uploads for recursive REST transfers (default: 4)"
                        ),
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Extra glob/name patterns to append to default excludes "
                            "(.git, __pycache__, .venv, node_modules, target, dist, build, "
                            "*.egg-info, *.pyc, .env*, client_secret*.json, colab_oauth.json, "
                            "drive_token.json, *.pem, *.key). Set use_default_excludes=false "
                            "(or pass []) to disable defaults."
                        ),
                    },
                    "use_default_excludes": {
                        "type": "boolean",
                        "description": (
                            "Include built-in artifact and secret exclusions (default: true). "
                            "When true, 'exclude' appends to the default list."
                        ),
                    },
                    "runtime": {"type": "string", "description": "Optional runtime name"},
                    "slot": {"type": "string", "description": "Optional named machine slot"},
                },
                "required": ["local_path", "remote_path"],
            },
            "handler": service.handle_upload,
        },
        "download": {
            "title": "Download a file or directory from Colab to local disk",
            "description": (
                "Stream-download files (or directories with recursive=true) from Colab via "
                "Jupyter connectionInfo with atomic staging, Content-Length verification, and "
                "bounded concurrency (non-blocking). Optionally set pack=true on directory "
                "downloads to pack `.tar.gz` on Colab and unpack safely locally."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "remote_path": {
                        "type": "string",
                        "description": "Remote source path (relative paths anchor at /content)",
                    },
                    "local_path": {
                        "type": "string",
                        "description": "Local destination file or directory path",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Download a remote directory recursively (default: false)",
                    },
                    "pack": {
                        "type": "boolean",
                        "description": (
                            "Pack remote directory into a single `.tar.gz` archive on Colab and "
                            "safely unpack locally (faster for many small files; requires idle "
                            "kernel, default: false)"
                        ),
                    },
                    "concurrency": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "description": (
                            "Parallel file downloads for recursive REST transfers (default: 4)"
                        ),
                    },
                    "runtime": {"type": "string", "description": "Optional runtime name"},
                    "slot": {"type": "string", "description": "Optional named machine slot"},
                },
                "required": ["remote_path", "local_path"],
            },
            "handler": service.handle_download,
        },
        "connect_drive": {
            "title": "Stage ephemeral Google Drive token and deploy colab_drive REST helper",
            "description": (
                "Mint a short-lived (~1 h) Google Drive OAuth access_token locally via native "
                "OAuth 2.0 (refresh_token and client_secret never leave localhost), write it "
                "atomically to RAM-only /dev/shm/.colab_drive_token.json (mode 0600), and "
                "deploy the zero-extra-dependency `colab_drive` Google Drive v3 REST module "
                "into Colab site-packages (with gentle 25 MiB/s throttling, .part atomic "
                "downloads, 16 MiB resumable uploads, and automatic 401 token re-reads). "
                "Automatically refreshes locally when remaining TTL is below min_ttl_seconds "
                "(default: 2400 s). Set auto_refresh_minutes (e.g. 45) to keep multi-hour "
                "detached jobs authenticated continuously via the cross-session daemon."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "min_ttl_seconds": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "Minimum remaining token lifetime in seconds before refreshing "
                            "via OAuth locally (default: 2400)"
                        ),
                    },
                    "force_refresh": {
                        "type": "boolean",
                        "description": (
                            "Always mint a fresh ~60m access_token locally even if the cached "
                            "token is still valid (default: false)"
                        ),
                    },
                    "verify_quota": {
                        "type": "boolean",
                        "description": (
                            "Call GET /drive/v3/about?fields=storageQuota on Colab to verify "
                            "Drive access (default: true; set false for fast mid-job hot-refresh)"
                        ),
                    },
                    "auto_refresh_minutes": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_DRIVE_AUTO_REFRESH_MINUTES,
                        "description": (
                            "Optional background auto-refresh cadence in minutes "
                            f"({MIN_DRIVE_AUTO_REFRESH_MINUTES}..{MAX_DRIVE_AUTO_REFRESH_MINUTES}"
                            ", or 0 to disable) for multi-hour detached jobs"
                        ),
                    },
                    "spec": {
                        "type": "string",
                        "description": "Hardware spec if creating a runtime (default: auto)",
                    },
                    "slot": {"type": "string", "description": "Optional named machine slot"},
                },
            },
            "handler": service.handle_connect_drive,
        },
        "inject_secret": {
            "title": "Inject an operator-allowlisted secret into Colab session RAM",
            "description": (
                "Resolve an explicitly allowlisted secret (via COLAB_MCP_SECRET_MAP or "
                "COLAB_MCP_ALLOWED_ENV) locally and set it as an environment variable in the "
                "Colab kernel RAM without exposing its value in prompts, logs, or remote disk."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Allowlisted environment variable name to inject",
                    },
                    "spec": {
                        "type": "string",
                        "description": "Hardware spec if creating a runtime (default: auto)",
                    },
                    "slot": {"type": "string", "description": "Optional named machine slot"},
                },
                "required": ["name"],
            },
            "handler": service.handle_inject_secret,
        },
        "list": {
            "title": "List active Colab runtimes and managed slots",
            "description": (
                "List sanitized active Colab runtimes (proxy JWTs redacted) alongside "
                "managed local slots with uptime, idle duration, stale status, kernel state, "
                "active keepalive, and Drive auto-refresh diagnostics."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prune_stale": {
                        "type": "boolean",
                        "description": (
                            "Remove dead/reclaimed local slots not present in active "
                            "runtimes (default: false)"
                        ),
                    },
                },
            },
            "handler": service.handle_list,
        },
        "delete": {
            "title": "Delete a Colab runtime and stop billing compute units",
            "description": (
                "Destroy the specified (or currently managed) Colab runtime immediately and "
                "stop any active keepalive, Drive auto-refresh, or job-exit watchers for it "
                "(including persisted policies supervised by the cross-session daemon)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "runtime": {
                        "type": "string",
                        "description": "Optional runtime name; defaults to managed slot",
                    },
                    "slot": {
                        "type": "string",
                        "description": "Optional named machine slot to delete",
                    },
                },
            },
            "handler": service.handle_delete,
        },
    }
