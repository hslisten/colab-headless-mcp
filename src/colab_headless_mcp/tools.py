"""MCP tool implementations and schemas backed by `ColabService`."""

from __future__ import annotations

import base64
import time
import urllib.error
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from colab_headless_mcp import drive, jupyter, secrets
from colab_headless_mcp.auth import TokenManager
from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import (
    AUTO_GPU_ORDER,
    MAX_CONTINUATIONS_LIMIT,
    RUNTIME_RE,
    SESSION_RE,
    SPECS,
    Settings,
    redact_secrets,
    valid_specs_summary,
)
from colab_headless_mcp.state import StateStore, resolve_runtime_name, resolve_slot_key


def _extract_runtime(res: dict[str, Any]) -> str | None:
    structured = res.get("structured")
    if isinstance(structured, dict):
        name = structured.get("name") or (structured.get("runtime") or {}).get("name")
        if isinstance(name, str) and name.startswith("runtimes/"):
            return name
    match = RUNTIME_RE.search(res.get("text", ""))
    return match.group(0) if match else None


def _extract_session(res: dict[str, Any]) -> str | None:
    structured = res.get("structured")
    if isinstance(structured, dict):
        name = structured.get("name") or (structured.get("session") or {}).get("name")
        if isinstance(name, str) and "/sessions/" in name:
            return name
    match = SESSION_RE.search(res.get("text", ""))
    return match.group(0) if match else None


def _validate_continuations(raw: Any) -> int:
    value = int(raw)
    if value < 1 or value > MAX_CONTINUATIONS_LIMIT:
        raise ValueError(
            f"max_continuations must be between 1 and {MAX_CONTINUATIONS_LIMIT}, got {value}"
        )
    return value


class ColabService:
    """Stateful orchestrator implementing every MCP tool and CLI operation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tokens: TokenManager | None = None,
        client: ColabUpstreamClient | None = None,
        state: StateStore | None = None,
    ) -> None:
        self.settings = Settings.from_env() if settings is None else settings
        self.tokens = TokenManager(self.settings) if tokens is None else tokens
        self.client = (
            ColabUpstreamClient(self.tokens, endpoint=self.settings.endpoint)
            if client is None
            else client
        )
        self.state = (
            StateStore(self.settings.state_file, self.settings.state_lock_file)
            if state is None
            else state
        )

    def _pick_auto_spec(self) -> str:
        res = self.client.call_tool("list_runtime_specs", {}, timeout_s=60)
        obj = res.get("structured")
        if not isinstance(obj, dict):
            return "gpu_t4"
        raw_list = (
            obj.get("runtimeSpecs") or obj.get("eligibleRuntimeSpecs") or obj.get("specs") or []
        )
        if not isinstance(raw_list, list):
            return "gpu_t4"
        for key in AUTO_GPU_ORDER:
            target = SPECS[key]
            for item in raw_list:
                if not isinstance(item, dict) or item.get("eligible") is not True:
                    continue
                spec_obj = item.get("runtimeSpec") or item.get("key") or item
                if (
                    str(spec_obj.get("accelerator", "")).upper() == target["accelerator"]
                    and str(spec_obj.get("shape", "")).upper() == target["shape"]
                    and str(spec_obj.get("variant", "")).upper() == target["variant"]
                ):
                    return key
        return "gpu_t4"

    def _runtime_alive(self, runtime_name: str) -> bool:
        try:
            res = self.client.call_tool("get_runtime", {"name": runtime_name}, timeout_s=30)
            return not res["is_error"]
        except Exception:
            return False

    def ensure_runtime_and_session(
        self,
        *,
        spec: str = "auto",
        new_session: bool = False,
        slot: str | None = None,
    ) -> dict[str, Any]:
        reg = self.state.load()
        slots = reg.get("slots") or {}
        slot_key = resolve_slot_key(reg, slot, spec)
        entry = dict(slots.get(slot_key) or {})
        cached_rt = entry.get("runtime")
        cached_session = entry.get("session")
        cached_spec = entry.get("spec")

        if cached_rt and self._runtime_alive(cached_rt):
            if spec not in ("auto", cached_spec):
                raise ValueError(
                    f"Slot {slot_key!r} already holds active runtime {cached_rt} "
                    f"(spec={cached_spec!r}), cannot switch to {spec!r} in place without "
                    "orphaning the running VM. Pass spec='auto', delete the slot first, "
                    "or choose a different slot."
                )
            if cached_session and not new_session:
                def _touch(current: dict[str, Any]) -> None:
                    cur_slots = current.setdefault("slots", {})
                    updated = dict(cur_slots.get(slot_key) or entry)
                    updated["updated_at"] = time.time()
                    cur_slots[slot_key] = updated
                    if not current.get("default_slot"):
                        current["default_slot"] = slot_key

                self.state.update(_touch)
                return {
                    "ok": True,
                    "slot": slot_key,
                    "runtime": cached_rt,
                    "session": cached_session,
                    "spec": cached_spec,
                    "reused_runtime": True,
                    "reused_session": True,
                }

            ses_res = self.client.call_tool("create_session", {"parent": cached_rt}, timeout_s=120)
            session_name = _extract_session(ses_res)
            if not session_name:
                raise RuntimeError(
                    f"Failed to create session on {cached_rt}: {ses_res['text'][:300]}"
                )

            def _set_session(current: dict[str, Any]) -> None:
                cur_slots = current.setdefault("slots", {})
                updated = dict(cur_slots.get(slot_key) or entry)
                updated["session"] = session_name
                updated["updated_at"] = time.time()
                cur_slots[slot_key] = updated
                if not current.get("default_slot"):
                    current["default_slot"] = slot_key

            self.state.update(_set_session)
            return {
                "ok": True,
                "slot": slot_key,
                "runtime": cached_rt,
                "session": session_name,
                "spec": cached_spec,
                "reused_runtime": True,
                "reused_session": False,
            }

        chosen_spec = self._pick_auto_spec() if spec == "auto" else spec
        if chosen_spec not in SPECS:
            raise ValueError(
                f"Unknown spec {chosen_spec!r}. Valid specs: {valid_specs_summary()}"
            )

        rt_res = self.client.call_tool(
            "create_runtime",
            {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": SPECS[chosen_spec]}},
            timeout_s=300,
        )
        runtime_name = _extract_runtime(rt_res)
        if not runtime_name:
            raise RuntimeError(f"create_runtime ({chosen_spec}) failed: {rt_res['text'][:400]}")

        ses_res = self.client.call_tool("create_session", {"parent": runtime_name}, timeout_s=120)
        session_name = _extract_session(ses_res)
        if not session_name:
            raise RuntimeError(f"create_session on {runtime_name} failed: {ses_res['text'][:400]}")

        now = time.time()

        def _register(current: dict[str, Any]) -> None:
            cur_slots = current.setdefault("slots", {})
            cur_slots[slot_key] = {
                "runtime": runtime_name,
                "session": session_name,
                "spec": chosen_spec,
                "created_at": now,
                "updated_at": now,
            }
            if not current.get("default_slot") or current["default_slot"] not in cur_slots:
                current["default_slot"] = slot_key

        self.state.update(_register)
        return {
            "ok": True,
            "slot": slot_key,
            "runtime": runtime_name,
            "session": session_name,
            "spec": chosen_spec,
            "reused_runtime": False,
            "reused_session": False,
        }

    def execute_in_session(
        self,
        session_name: str,
        code: str,
        *,
        max_continuations: int = 6,
        redact_values: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        continuations = _validate_continuations(max_continuations)
        execution_id = str(uuid.uuid4())
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        for attempt in range(continuations):
            try:
                res = self.client.call_tool(
                    "execute_code",
                    {"session": session_name, "executionId": execution_id, "code": code},
                    timeout_s=630,
                )
            except (TimeoutError, urllib.error.URLError, RuntimeError) as exc:
                message = str(exc)
                is_timeout = any(
                    marker in message.lower()
                    for marker in ("timed out", "timeout", "504", "deadline", "reset")
                )
                if is_timeout and attempt + 1 < continuations:
                    continue
                raise RuntimeError(redact_secrets(message, redact_values)) from exc

            structured = res.get("structured") or {}
            if res["is_error"] and not structured:
                err_text = res.get("text", "")
                if any(
                    marker in err_text.lower()
                    for marker in ("timed out", "timeout", "504", "deadline", "reset")
                ) and attempt + 1 < continuations:
                    continue
            if structured.get("stdout"):
                stdout_parts.append(redact_secrets(str(structured["stdout"]), redact_values))
            elif res.get("text") and not structured:
                stdout_parts.append(redact_secrets(res["text"], redact_values))
            if structured.get("stderr"):
                stderr_parts.append(redact_secrets(str(structured["stderr"]), redact_values))

            exec_error = structured.get("executionError")
            if isinstance(exec_error, str):
                exec_error = redact_secrets(exec_error, redact_values)
            elif isinstance(exec_error, dict):
                exec_error = {
                    k: redact_secrets(str(v), redact_values) if isinstance(v, str) else v
                    for k, v in exec_error.items()
                }

            return {
                "ok": not bool(exec_error) and not res["is_error"],
                "stdout": "".join(stdout_parts),
                "stderr": "".join(stderr_parts),
                "result": structured.get("result"),
                "error": exec_error,
                "truncated": bool(structured.get("outputTruncated")),
                "continuations": attempt,
            }

        raise RuntimeError(f"execute_code exceeded {continuations} continuation windows")

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def handle_status(self, _args: dict[str, Any]) -> dict[str, Any]:
        sub = self.client.call_tool("get_subscription", {}, timeout_s=60)
        specs = self.client.call_tool("list_runtime_specs", {}, timeout_s=60)
        runtimes = self.client.call_tool("list_runtimes", {}, timeout_s=60)
        return {
            "subscription": sub["structured"] or sub["text"],
            "specs": specs["structured"] or specs["text"],
            "active_runtimes": runtimes["structured"] or runtimes["text"],
            "managed_state": self.state.load(),
        }

    def handle_ensure_runtime(self, args: dict[str, Any]) -> dict[str, Any]:
        spec = str(args.get("spec", "auto")).strip() or "auto"
        new_session = bool(args.get("new_session", False))
        slot = args.get("slot")
        return self.ensure_runtime_and_session(
            spec=spec,
            new_session=new_session,
            slot=str(slot) if slot else None,
        )

    def handle_exec(self, args: dict[str, Any]) -> dict[str, Any]:
        code = str(args.get("code", ""))
        if not code.strip():
            raise ValueError("'code' must be non-empty")
        spec = str(args.get("spec", "auto")).strip() or "auto"
        slot = args.get("slot")
        keep = bool(args.get("keep", True))
        max_continuations = _validate_continuations(args.get("max_continuations", 6))

        ensured = self.ensure_runtime_and_session(
            spec=spec,
            new_session=False,
            slot=str(slot) if slot else None,
        )
        runtime_name = ensured["runtime"]
        session_name = ensured["session"]
        slot_key = ensured["slot"]

        exec_res = self.execute_in_session(
            session_name,
            code,
            max_continuations=max_continuations,
        )
        exec_res.update(
            {
                "slot": slot_key,
                "runtime": runtime_name,
                "session": session_name,
                "spec": ensured["spec"],
                "kept": keep,
            }
        )
        if not keep:
            try:
                self.client.call_tool("delete_runtime", {"name": runtime_name}, timeout_s=60)
            finally:
                self.state.update(lambda reg: (reg.get("slots") or {}).pop(slot_key, None))
        return exec_res

    def handle_run_script(self, args: dict[str, Any]) -> dict[str, Any]:
        script_path = Path(str(args.get("path", ""))).expanduser().resolve()
        if not script_path.is_file():
            raise FileNotFoundError(f"Script not found: {script_path}")
        script_args = [str(x) for x in (args.get("args") or [])]
        source = script_path.read_text(encoding="utf-8")
        b64_source = base64.b64encode(source.encode("utf-8")).decode("ascii")
        wrapper = (
            "import base64, os, runpy, sys, tempfile\n"
            f"_src = base64.b64decode({b64_source!r}).decode('utf-8')\n"
            "with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, "
            "encoding='utf-8') as _f:\n"
            "    _f.write(_src)\n"
            "    _path = _f.name\n"
            "try:\n"
            f"    sys.argv = [_path, *{script_args!r}]\n"
            "    runpy.run_path(_path, run_name='__main__')\n"
            "finally:\n"
            "    try:\n"
            "        os.unlink(_path)\n"
            "    except OSError:\n"
            "        pass\n"
        )
        return self.handle_exec(
            {
                "code": wrapper,
                "spec": args.get("spec", "auto"),
                "slot": args.get("slot"),
                "keep": args.get("keep", True),
                "max_continuations": args.get("max_continuations", 6),
            }
        )

    def handle_upload(self, args: dict[str, Any]) -> dict[str, Any]:
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        return jupyter.upload_file(
            self.client,
            runtime_name,
            str(args["local_path"]),
            str(args["remote_path"]),
        )

    def handle_download(self, args: dict[str, Any]) -> dict[str, Any]:
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        return jupyter.download_file(
            self.client,
            runtime_name,
            str(args["remote_path"]),
            str(args["local_path"]),
        )

    def handle_bootstrap_drive(self, args: dict[str, Any]) -> dict[str, Any]:
        remote = drive.validate_remote_name(str(args.get("remote", "gdrive")) or "gdrive")
        cfg = drive.mint_ephemeral_rclone_token(remote, self.settings.rclone_conf_file)
        slot = args.get("slot")
        ensured = self.ensure_runtime_and_session(
            spec=str(args.get("spec", "auto")),
            new_session=False,
            slot=str(slot) if slot else None,
        )
        bootstrap_code = drive.build_drive_bootstrap_code(
            cfg.remote,
            cfg.sanitized_token,
            cfg.scope,
            team_drive=cfg.team_drive,
            root_folder_id=cfg.root_folder_id,
        )
        exec_res = self.execute_in_session(
            ensured["session"],
            bootstrap_code,
            max_continuations=1,
            redact_values=(cfg.raw_access_token, cfg.sanitized_token),
        )
        if not exec_res["ok"]:
            detail = redact_secrets(
                str(exec_res["stderr"] or exec_res["error"] or "unknown error"),
                (cfg.raw_access_token, cfg.sanitized_token),
            )
            raise RuntimeError(f"Drive bootstrap failed in Colab: {detail}")
        return {
            "ok": True,
            "slot": ensured["slot"],
            "runtime": ensured["runtime"],
            "session": ensured["session"],
            "remote": cfg.remote,
            "mode": "ephemeral_access_token_in_ram_only",
            "drive_quota": exec_res["stdout"].strip(),
        }

    def handle_inject_secret(self, args: dict[str, Any]) -> dict[str, Any]:
        env_name, secret_value = secrets.resolve_allowlisted_secret(str(args.get("name", "")))
        slot = args.get("slot")
        ensured = self.ensure_runtime_and_session(
            spec=str(args.get("spec", "auto")),
            new_session=False,
            slot=str(slot) if slot else None,
        )
        inject_code = secrets.build_secret_inject_code(env_name, secret_value)
        exec_res = self.execute_in_session(
            ensured["session"],
            inject_code,
            max_continuations=1,
            redact_values=(secret_value,),
        )
        if not exec_res["ok"]:
            raise RuntimeError(f"Failed to inject secret {env_name!r} into Colab session")
        return {
            "ok": True,
            "slot": ensured["slot"],
            "runtime": ensured["runtime"],
            "session": ensured["session"],
            "injected": f"{env_name} (in-memory only)",
        }

    def handle_list(self, _args: dict[str, Any]) -> dict[str, Any]:
        res = self.client.call_tool("list_runtimes", {}, timeout_s=60)
        return {
            "active_runtimes": res["structured"] or res["text"],
            "managed_state": self.state.load(),
        }

    def handle_delete(self, args: dict[str, Any]) -> dict[str, Any]:
        target = args.get("runtime")
        slot = args.get("slot")
        runtime_name = resolve_runtime_name(
            self.state,
            str(target) if target else None,
            str(slot) if slot else None,
        )
        res = self.client.call_tool("delete_runtime", {"name": runtime_name}, timeout_s=60)

        def _remove(current: dict[str, Any]) -> list[str]:
            cur_slots = current.get("slots") or {}
            removed = [k for k, v in list(cur_slots.items()) if v.get("runtime") == runtime_name]
            for key in removed:
                cur_slots.pop(key, None)
            return removed

        removed_slots = self.state.update(_remove)
        return {
            "ok": not res["is_error"],
            "deleted": runtime_name,
            "removed_slots": removed_slots,
            "detail": res["text"] or "deleted",
        }

    def tool_registry(self) -> dict[str, dict[str, Any]]:
        """Return complete MCP tool metadata + bound handler dispatch map."""
        specs_text = valid_specs_summary()
        return {
            "colab_status": {
                "title": "Check Colab subscription, eligible hardware specs, and active runtimes",
                "description": (
                    "Query Google Colab subscription tier, eligible hardware accelerators "
                    "(GPU/TPU/CPU), and currently running Colab runtimes."
                ),
                "inputSchema": {"type": "object", "properties": {}},
                "handler": self.handle_status,
            },
            "colab_ensure_runtime": {
                "title": "Create or reuse a stateful Colab runtime and Jupyter session",
                "description": (
                    "Provision or reuse an active Colab runtime and persistent Python kernel "
                    f"session. Valid specs: {specs_text}."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "spec": {"type": "string", "description": "Hardware spec (default: auto)"},
                        "slot": {
                            "type": "string",
                            "description": "Named slot for parallel multi-runtime orchestration",
                        },
                        "new_session": {
                            "type": "boolean",
                            "description": "Start a fresh Python kernel session on the runtime",
                        },
                    },
                },
                "handler": self.handle_ensure_runtime,
            },
            "colab_exec": {
                "title": "Execute Python code in a stateful Colab session",
                "description": (
                    "Execute Python code inside an active Colab session, preserving in-memory "
                    "variables across calls when keep=true (default). Automatically continues "
                    "long executions past the 600s stream window using the same executionId."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Python source code to execute"},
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
                            "description": "Max 10-minute continuation windows (default: 6)",
                        },
                    },
                    "required": ["code"],
                },
                "handler": self.handle_exec,
            },
            "colab_run_script": {
                "title": "Run a local Python script on Colab",
                "description": (
                    "Read a local .py file, execute it as __main__ inside the Colab runtime, "
                    "and remove the temporary script on exit."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Local path to .py script"},
                        "args": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "CLI arguments for sys.argv",
                        },
                        "spec": {"type": "string", "description": "Hardware spec (default: auto)"},
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                        "keep": {
                            "type": "boolean",
                            "description": "Keep runtime alive afterwards (default: true)",
                        },
                        "max_continuations": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_CONTINUATIONS_LIMIT,
                            "description": "Max 10-minute continuation windows (default: 6)",
                        },
                    },
                    "required": ["path"],
                },
                "handler": self.handle_run_script,
            },
            "colab_upload": {
                "title": "Upload a local file to Colab",
                "description": (
                    "Upload binary or archive files directly to Colab via Jupyter connectionInfo "
                    "(4 MiB chunked transfer)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "local_path": {"type": "string", "description": "Local source file path"},
                        "remote_path": {
                            "type": "string",
                            "description": "Remote destination (relative paths anchor at /content)",
                        },
                        "runtime": {"type": "string", "description": "Optional runtime name"},
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                    "required": ["local_path", "remote_path"],
                },
                "handler": self.handle_upload,
            },
            "colab_download": {
                "title": "Download a file from Colab to local disk",
                "description": (
                    "Stream-download files from Colab via Jupyter connectionInfo with atomic "
                    "staging."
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
                            "description": "Local destination file path",
                        },
                        "runtime": {"type": "string", "description": "Optional runtime name"},
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                    "required": ["remote_path", "local_path"],
                },
                "handler": self.handle_download,
            },
            "colab_bootstrap_drive": {
                "title": "Install SHA256-verified rclone on Colab with ephemeral Drive access",
                "description": (
                    "Install rclone inside the Colab runtime and inject ONLY a short-lived (~1h) "
                    "OAuth access_token minted from local rclone into Colab RAM. No refresh_token "
                    "is ever sent to Colab or exposed to logs."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "remote": {
                            "type": "string",
                            "description": "Local rclone remote name (default: gdrive)",
                        },
                        "spec": {
                            "type": "string",
                            "description": "Hardware spec if creating a runtime (default: auto)",
                        },
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                },
                "handler": self.handle_bootstrap_drive,
            },
            "colab_inject_secret": {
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
                "handler": self.handle_inject_secret,
            },
            "colab_list": {
                "title": "List active Colab runtimes",
                "description": (
                    "List all running Colab runtimes on this account alongside managed local slots."
                ),
                "inputSchema": {"type": "object", "properties": {}},
                "handler": self.handle_list,
            },
            "colab_delete": {
                "title": "Delete a Colab runtime and stop billing compute units",
                "description": (
                    "Destroy the specified (or currently managed) Colab runtime immediately."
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
                "handler": self.handle_delete,
            },
        }


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]
