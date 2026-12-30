"""Unified CLI entrypoint: stdio MCP server (`serve`), OAuth setup (`auth`), and runtime ops."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from colab_headless_mcp import __version__, auth, daemon
from colab_headless_mcp.config import Settings, redact_secrets, valid_specs_summary
from colab_headless_mcp.server import McpStdioServer
from colab_headless_mcp.tools import ColabService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-headless-mcp",
        description="Zero-dependency stdio MCP bridge and CLI for Google Colab runtimes",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help=(
            "Override config directory (default: COLAB_MCP_CONFIG_DIR or "
            "~/.config/colab-headless-mcp)"
        ),
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("serve", help="Run the JSON-RPC 2.0 stdio MCP server (default when no args)")

    p_auth = sub.add_parser("auth", help="Configure Google Colab OAuth 2.0 PKCE credentials")
    p_auth.add_argument("--client-secret", type=Path, help="Path to Desktop OAuth client JSON")
    p_auth.add_argument("--project", type=str, help="Google Cloud quota project ID")
    p_auth.add_argument(
        "--set-project",
        type=str,
        help="Update quota_project_id on existing OAuth/ADC credentials",
    )
    p_auth.add_argument(
        "--manual",
        action="store_true",
        help="Paste localhost redirect URL manually instead of waiting on a local callback",
    )

    p_auth_drv = sub.add_parser(
        "auth-drive",
        help="Authorize Google Drive OAuth 2.0 PKCE credentials locally (0600)",
    )
    p_auth_drv.add_argument(
        "--client-secret",
        type=Path,
        default=None,
        help=(
            "Path to Desktop OAuth client JSON "
            "(optional if colab_oauth.json already stores client_id/client_secret)"
        ),
    )
    p_auth_drv.add_argument(
        "--manual",
        action="store_true",
        help="Paste localhost redirect URL manually instead of waiting on a local callback",
    )

    sub.add_parser("status", help="Show Colab subscription tier, eligible specs, and runtimes")
    p_list = sub.add_parser("list", help="List active Colab runtimes and local managed slots")
    p_list.add_argument(
        "--prune-stale",
        action="store_true",
        help="Remove dead/reclaimed local slots missing from active runtimes",
    )

    p_daemon = sub.add_parser(
        "daemon",
        help="Manage the cross-session detached lifecycle daemon (keepalive/refresh/auto-delete)",
    )
    p_daemon.add_argument(
        "action",
        choices=("run", "status", "stop"),
        default="run",
        nargs="?",
        help="Daemon action: run (foreground), status, or stop",
    )

    p_ens = sub.add_parser(
        "ensure", help="Provision, reuse, keepalive, or rename/swap a Colab runtime slot"
    )
    p_ens.add_argument("--slot", default=None, help="Named slot for multi-runtime orchestration")
    p_ens.add_argument(
        "--spec",
        default="auto",
        help=f"Hardware spec, alias, or comma-separated priority list ({valid_specs_summary()})",
    )
    p_ens.add_argument(
        "--rename-to",
        default=None,
        help="Rename an existing managed slot without restarting the VM",
    )
    p_ens.add_argument(
        "--swap",
        action="store_true",
        help="Atomically swap slots when --rename-to already exists",
    )
    p_ens.add_argument("--new-session", action="store_true")
    p_ens.add_argument(
        "--wait-timeout",
        type=int,
        default=0,
        help="Max seconds to poll when no candidate spec has capacity (0..600)",
    )
    p_ens.add_argument(
        "--retry-interval",
        type=int,
        default=20,
        help="Seconds between capacity poll retries (default: 20)",
    )
    p_ens.add_argument(
        "--keepalive",
        type=int,
        default=None,
        help="Bounded idle keepalive in minutes (0 disables)",
    )
    p_ens.add_argument(
        "--auto-delete-on-expire",
        action="store_true",
        help="Delete runtime automatically when keepalive expires",
    )
    p_ens.add_argument(
        "--paid-ok",
        action="store_true",
        help="Confirm creating a new runtime on a paid tier (see COLAB_MCP_REQUIRE_PAID_OK)",
    )

    p_exec = sub.add_parser(
        "exec", help="Execute Python code, a .py file, or a shell command inside a Colab session"
    )
    p_exec.add_argument("--slot", default=None)
    p_exec.add_argument("--spec", default="auto")
    p_exec.add_argument("--code", default="")
    p_exec.add_argument("--file", type=Path, default=None)
    p_exec.add_argument(
        "--command",
        dest="shell_command",
        default=None,
        help="Shell command to run on Colab",
    )
    p_exec.add_argument("--workdir", default=None, help="Working directory for --command")
    p_exec.add_argument("--no-keep", action="store_true", help="Delete runtime after execution")
    p_exec.add_argument("--max-continuations", type=int, default=6)
    p_exec.add_argument("script_args", nargs="*")

    p_up = sub.add_parser("upload", help="Upload a local file or directory to Colab")
    p_up.add_argument("--slot", default=None, help="Named slot holding the target runtime")
    p_up.add_argument("--runtime", default=None, help="Explicit runtime name (runtimes/...)")
    p_up.add_argument("--local", required=True, help="Local source file or directory path")
    p_up.add_argument("--remote", required=True, help="Remote destination path on Colab")
    p_up.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively upload a local directory",
    )
    p_up.add_argument(
        "--pack",
        action="store_true",
        help="Pack directory as .tar.gz and extract on Colab (faster for many small files)",
    )
    p_up.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Parallel file transfers for recursive REST upload (1..8, default: 4)",
    )
    p_up.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Extra glob/name pattern to append to default excludes (repeatable)",
    )
    p_up.add_argument(
        "--no-default-excludes",
        action="store_true",
        help="Disable default recursive upload excludes (.git, target, .env*, secrets, ...)",
    )

    p_dl = sub.add_parser("download", help="Stream-download a file or directory from Colab")
    p_dl.add_argument("--slot", default=None, help="Named slot holding the target runtime")
    p_dl.add_argument("--runtime", default=None, help="Explicit runtime name (runtimes/...)")
    p_dl.add_argument("--remote", required=True, help="Remote source path on Colab")
    p_dl.add_argument("--local", required=True, help="Local destination file or directory path")
    p_dl.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively download a remote directory",
    )
    p_dl.add_argument(
        "--pack",
        action="store_true",
        help="Pack remote directory as .tar.gz on Colab and safely unpack locally",
    )
    p_dl.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Parallel file transfers for recursive REST download (1..8, default: 4)",
    )

    p_ins = sub.add_parser("inspect", help="Non-blocking inspection and kernel control")
    p_ins.add_argument(
        "action",
        choices=("kernel", "ls", "tail", "interrupt", "restart"),
        default="kernel",
        nargs="?",
    )
    p_ins.add_argument("--slot", default=None)
    p_ins.add_argument("--runtime", default=None)
    p_ins.add_argument("--remote", default="/content")
    p_ins.add_argument("--tail-bytes", type=int, default=8192)
    p_ins.add_argument("--offset", type=int, default=None)
    p_ins.add_argument("--kernel-id", default=None)

    p_job = sub.add_parser("job", help="Manage detached background jobs on Colab")
    p_job.add_argument("action", choices=("start", "status", "logs", "list", "kill", "watch"))
    p_job.add_argument("--job-id", default=None)
    p_job.add_argument("--slot", default=None)
    p_job.add_argument("--runtime", default=None)
    p_job.add_argument("--spec", default="auto")
    p_job.add_argument("--code", default="")
    p_job.add_argument("--file", type=Path, default=None)
    p_job.add_argument(
        "--command",
        dest="shell_command",
        default=None,
        help="Shell command to run detached",
    )
    p_job.add_argument("--workdir", default=None)
    p_job.add_argument(
        "--post-command",
        default=None,
        help="Shell command run after job exit (even on failure) before terminal status",
    )
    p_job.add_argument(
        "--hold-kernel",
        action="store_true",
        help=(
            "Keep a dedicated kernel session busy until the job ends so no local keepalive "
            "is needed (experimental for >90 min runs)"
        ),
    )
    p_job.add_argument(
        "--delete-runtime-on",
        choices=("never", "on_finish", "on_success", "always"),
        default=None,
        help=(
            "Runtime auto-delete policy for start/watch "
            "(default: never; on_finish preserves VM on manual kill)"
        ),
    )
    p_job.add_argument(
        "--delete-runtime-on-exit",
        action="store_true",
        help="Shorthand for --delete-runtime-on on_finish",
    )
    p_job.add_argument(
        "--no-keep-runtime",
        action="store_true",
        help="For action='kill': do not cancel active auto-delete watchers",
    )
    p_job.add_argument(
        "--all-slots",
        action="store_true",
        help="Aggregate detached jobs across all active managed slots (for action='list')",
    )
    p_job.add_argument(
        "--tail-lines",
        type=int,
        default=0,
        help="For action='list': include last N non-empty log lines per job (0..50)",
    )
    p_job.add_argument("--tail-bytes", type=int, default=None)
    p_job.add_argument("--offset", type=int, default=None)
    p_job.add_argument("--force", action="store_true")
    p_job.add_argument("script_args", nargs="*")

    p_drv = sub.add_parser(
        "connect-drive",
        help="Stage ephemeral Drive OAuth token in Colab RAM and deploy colab_drive helper",
    )
    p_drv.add_argument("--slot", default=None)
    p_drv.add_argument("--spec", default="auto")
    p_drv.add_argument(
        "--min-ttl",
        type=int,
        default=None,
        help="Minimum remaining token TTL in seconds before refreshing locally (default: 2400)",
    )
    p_drv.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force-mint a fresh ~60m access token locally even if cached token is still valid",
    )
    p_drv.add_argument(
        "--no-verify-quota",
        action="store_true",
        help="Skip remote Drive v3 /about quota verification on Colab for fast hot-refresh",
    )
    p_drv.add_argument(
        "--auto-refresh",
        type=int,
        default=None,
        help="Background hot-refresh cadence in minutes (15..55, or 0 to disable)",
    )

    p_sec = sub.add_parser("inject-secret", help="Inject an allowlisted secret into Colab RAM")
    p_sec.add_argument("--name", required=True, help="Allowlisted environment variable name")
    p_sec.add_argument("--slot", default=None, help="Named slot holding the target runtime")
    p_sec.add_argument("--spec", default="auto", help="Hardware spec if creating a runtime")

    p_del = sub.add_parser("delete", help="Delete an active Colab runtime")
    p_del.add_argument("--slot", default=None, help="Named slot to delete")
    p_del.add_argument("--runtime", default=None, help="Explicit runtime name (runtimes/...)")

    return parser


def main(argv: list[str] | None = None, *, service: ColabService | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env(config_dir=args.config_dir)

    if args.command in (None, "serve"):
        McpStdioServer(service=service or ColabService(settings)).serve_forever()
        return 0

    try:
        return _dispatch_command(args, parser, settings, service=service)
    except Exception as exc:
        safe = redact_secrets(f"{type(exc).__name__}: {exc}")
        print(safe, file=sys.stderr)
        return 1


def _dispatch_command(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    settings: Settings,
    *,
    service: ColabService | None = None,
) -> int:
    if args.command == "daemon":
        if args.action == "status":
            print(json.dumps(daemon.get_daemon_status(settings), indent=2, ensure_ascii=False))
            return 0
        if args.action == "stop":
            print(json.dumps(daemon.stop_daemon(settings), indent=2, ensure_ascii=False))
            return 0
        reason = daemon.LifecycleDaemon(settings, service=service).serve_forever()
        print(json.dumps({"ok": True, "exit_reason": reason}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "auth":
        if args.set_project:
            out_path = auth.set_project_only(args.set_project, settings=settings)
            print(f"Updated quota_project_id={args.set_project} in {out_path}")
            return 0
        if not args.client_secret:
            parser.error("auth requires --client-secret <path> or --set-project <GCP_PROJECT_ID>")
        auth.run_pkce_login(
            args.client_secret.expanduser(),
            args.project,
            manual=bool(args.manual),
            settings=settings,
        )
        return 0

    if args.command == "auth-drive":
        auth.run_drive_pkce_login(
            args.client_secret.expanduser() if args.client_secret else None,
            manual=bool(args.manual),
            settings=settings,
        )
        return 0

    svc = ColabService(settings) if service is None else service
    if args.command == "status":
        out = svc.handle_status({})
    elif args.command == "list":
        out = svc.handle_list({"prune_stale": bool(args.prune_stale)})
    elif args.command == "ensure":
        ens_args: dict[str, object] = {
            "slot": args.slot,
            "spec": args.spec,
            "new_session": args.new_session,
            "wait_timeout_seconds": args.wait_timeout,
            "retry_interval_seconds": args.retry_interval,
            "auto_delete_on_expire": bool(args.auto_delete_on_expire),
            "paid_ok": bool(args.paid_ok),
        }
        if args.rename_to:
            ens_args["rename_to"] = args.rename_to
            ens_args["swap"] = bool(args.swap)
        if args.keepalive is not None:
            ens_args["keepalive_minutes"] = args.keepalive
        out = svc.handle_ensure_runtime(ens_args)
    elif args.command == "exec":
        exec_args: dict[str, object] = {
            "slot": args.slot,
            "spec": args.spec,
            "keep": not args.no_keep,
            "max_continuations": args.max_continuations,
        }
        if args.file:
            exec_args["path"] = str(args.file)
            exec_args["args"] = list(args.script_args)
        elif args.shell_command:
            exec_args["command"] = args.shell_command
            if args.workdir:
                exec_args["workdir"] = args.workdir
        else:
            exec_args["code"] = args.code
        out = svc.handle_exec(exec_args)
    elif args.command == "upload":
        upload_args: dict[str, object] = {
            "slot": args.slot,
            "runtime": args.runtime,
            "local_path": args.local,
            "remote_path": args.remote,
            "recursive": bool(args.recursive),
            "pack": bool(args.pack),
            "concurrency": args.concurrency,
        }
        if args.no_default_excludes:
            upload_args["use_default_excludes"] = False
            upload_args["exclude"] = list(args.exclude or [])
        elif args.exclude is not None:
            upload_args["exclude"] = list(args.exclude)
        out = svc.handle_upload(upload_args)
    elif args.command == "download":
        out = svc.handle_download(
            {
                "slot": args.slot,
                "runtime": args.runtime,
                "remote_path": args.remote,
                "local_path": args.local,
                "recursive": bool(args.recursive),
                "pack": bool(args.pack),
                "concurrency": args.concurrency,
            }
        )
    elif args.command == "inspect":
        inspect_args: dict[str, object] = {
            "action": args.action,
            "slot": args.slot,
            "runtime": args.runtime,
            "remote_path": args.remote,
            "tail_bytes": args.tail_bytes,
            "kernel_id": args.kernel_id,
        }
        if args.offset is not None:
            inspect_args["offset"] = args.offset
        out = svc.handle_inspect(inspect_args)
    elif args.command == "job":
        job_args: dict[str, object] = {
            "action": args.action,
            "slot": args.slot,
            "runtime": args.runtime,
            "spec": args.spec,
            "job_id": args.job_id,
            "code": args.code,
            "path": str(args.file) if args.file else None,
            "command": args.shell_command,
            "args": list(args.script_args),
            "workdir": args.workdir,
            "post_command": args.post_command,
            "hold_kernel": bool(args.hold_kernel),
            "delete_runtime_on_exit": bool(args.delete_runtime_on_exit),
            "keep_runtime": not bool(args.no_keep_runtime),
            "all_slots": bool(args.all_slots),
            "tail_lines": int(args.tail_lines or 0),
            "force": bool(args.force),
        }
        if args.delete_runtime_on is not None:
            job_args["delete_runtime_on"] = args.delete_runtime_on
        if args.tail_bytes is not None:
            job_args["tail_bytes"] = args.tail_bytes
        if args.offset is not None:
            job_args["offset"] = args.offset
        out = svc.handle_job(job_args)
    elif args.command == "connect-drive":
        drv_args: dict[str, object] = {
            "slot": args.slot,
            "spec": args.spec,
            "force_refresh": bool(args.force_refresh),
            "verify_quota": not bool(args.no_verify_quota),
        }
        if args.min_ttl is not None:
            drv_args["min_ttl_seconds"] = args.min_ttl
        if args.auto_refresh is not None:
            drv_args["auto_refresh_minutes"] = args.auto_refresh
        out = svc.handle_connect_drive(drv_args)
    elif args.command == "inject-secret":
        out = svc.handle_inject_secret({"name": args.name, "slot": args.slot, "spec": args.spec})
    elif args.command == "delete":
        out = svc.handle_delete({"slot": args.slot, "runtime": args.runtime})
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
