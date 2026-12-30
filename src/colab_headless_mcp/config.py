"""Configuration paths, hardware specs, and secret redaction for colab-headless-mcp."""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class RequestCancelledError(RuntimeError):
    """Raised when an in-flight MCP tool call is cancelled via `notifications/cancelled`."""


@dataclass(frozen=True)
class CallContext:
    """Thread-local progress and cancellation callbacks bound during an MCP tool call."""

    progress_cb: Callable[[float, float | None, str], None] | None = None
    cancel_event: threading.Event | None = None

    def sleep(self, seconds: float, what: str) -> None:
        """Sleep, raising immediately if the client cancels the call (`what` names the wait)."""
        if self.cancel_event is None:
            time.sleep(seconds)
        elif self.cancel_event.wait(seconds):
            raise RequestCancelledError(f"{what} cancelled by client")


_CALL_CONTEXT_LOCAL = threading.local()


def current_call_context() -> CallContext:
    """Return the active thread-local `CallContext` (or an empty default)."""
    ctx = getattr(_CALL_CONTEXT_LOCAL, "current", None)
    return ctx if isinstance(ctx, CallContext) else CallContext()


@contextlib.contextmanager
def bind_call_context(
    *,
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Iterator[CallContext]:
    """Bind optional progress/cancel callbacks for the duration of a tool invocation."""
    prev = getattr(_CALL_CONTEXT_LOCAL, "current", None)
    ctx = CallContext(progress_cb=progress_cb, cancel_event=cancel_event)
    _CALL_CONTEXT_LOCAL.current = ctx
    try:
        yield ctx
    finally:
        _CALL_CONTEXT_LOCAL.current = prev


DEFAULT_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "colab-headless-mcp"

# Claude Code reads only the first 4,096 characters of MCP server instructions.
INSTRUCTIONS_MAX_CHARS = 4000

CHUNK_BYTES = 4 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 1 * 1024 * 1024
EXEC_STREAM_TIMEOUT_S = 240
MAX_CONTINUATIONS_LIMIT = 72

# Single source of truth for hardware runtime specs supported by Colab MCP.
SPECS: dict[str, dict[str, str]] = {
    "gpu_h100": {"accelerator": "H100", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"},
    "gpu_a100_highmem": {"accelerator": "A100", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_GPU"},
    "gpu_a100": {"accelerator": "A100", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"},
    "gpu_g4": {"accelerator": "G4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"},
    "gpu_l4": {"accelerator": "L4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"},
    "gpu_t4_highmem": {"accelerator": "T4", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_GPU"},
    "gpu_t4": {"accelerator": "T4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"},
    "tpu_v6e1": {"accelerator": "V6E1", "shape": "SHAPE_STANDARD", "variant": "VARIANT_TPU"},
    "tpu_v5e1": {"accelerator": "V5E1", "shape": "SHAPE_STANDARD", "variant": "VARIANT_TPU"},
    "cpu_highmem": {"accelerator": "NONE", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_CPU"},
    "cpu": {"accelerator": "NONE", "shape": "SHAPE_STANDARD", "variant": "VARIANT_CPU"},
}

AUTO_GPU_ORDER: tuple[str, ...] = (
    "gpu_h100",
    "gpu_a100_highmem",
    "gpu_a100",
    "gpu_g4",
    "gpu_l4",
    "gpu_t4_highmem",
    "gpu_t4",
)

SPEC_ALIASES: dict[str, tuple[str, ...]] = {
    "auto": AUTO_GPU_ORDER,
    "gpu_best": AUTO_GPU_ORDER,
    "tpu_best": ("tpu_v6e1", "tpu_v5e1"),
    "cpu_best": ("cpu_highmem", "cpu"),
}

RUNTIME_RE = re.compile(r"runtimes/[A-Za-z0-9._-]+")
SESSION_RE = re.compile(r"runtimes/[A-Za-z0-9._-]+/sessions/[A-Za-z0-9._-]+")

_GOOGLE_ACCESS_TOKEN_RE = re.compile(r"ya29\.[A-Za-z0-9._~+/-]{10,}")
_GOOGLE_REFRESH_TOKEN_RE = re.compile(r"1//[A-Za-z0-9._~+/-]{10,}")
_GOOGLE_CLIENT_SECRET_RE = re.compile(r"GOCSPX-[A-Za-z0-9_-]{10,}")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_AUTH_TOKEN_RE = re.compile(r"(Authorization\s*:\s*token\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
_JSON_TOKEN_FIELD_RE = re.compile(
    r'("(?:access_token|refresh_token|client_secret|token)"\s*:\s*")([^"]+)(")',
    re.IGNORECASE,
)
_FRAC_SECONDS_RE = re.compile(r"(\.\d{6})\d+")


def parse_rfc3339_utc(timestamp: str) -> dt.datetime | None:
    """Parse an RFC3339/ISO-8601 timestamp (including 9-digit nanoseconds) into UTC datetime."""
    cleaned = timestamp.strip()
    if not cleaned:
        return None
    normalized = _FRAC_SECONDS_RE.sub(r"\1", cleaned)
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def default_config_dir() -> Path:
    """Resolve configuration directory: COLAB_MCP_CONFIG_DIR > XDG_CONFIG_HOME > ~/.config."""
    override = os.environ.get("COLAB_MCP_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "colab-headless-mcp"
    return Path.home() / ".config" / "colab-headless-mcp"


def default_gcloud_adc() -> Path:
    override = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "gcloud" / "application_default_credentials.json"


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    """Runtime configuration resolved from environment variables and XDG defaults."""

    endpoint: str
    config_dir: Path
    oauth_file: Path
    drive_token_file: Path
    state_file: Path
    state_lock_file: Path
    gcloud_adc_file: Path
    daemon_lock_file: Path | None = None
    daemon_state_file: Path | None = None
    daemon_log_file: Path | None = None
    require_slot: bool = False
    require_paid_ok: bool = False
    instructions_file: Path | None = None

    def __post_init__(self) -> None:
        if self.daemon_lock_file is None:
            object.__setattr__(self, "daemon_lock_file", self.config_dir / "colab_daemon.lock")
        if self.daemon_state_file is None:
            object.__setattr__(self, "daemon_state_file", self.config_dir / "colab_daemon.json")
        if self.daemon_log_file is None:
            object.__setattr__(self, "daemon_log_file", self.config_dir / "colab_daemon.log")

    @classmethod
    def from_env(cls, *, config_dir: Path | None = None) -> Settings:
        base = default_config_dir() if config_dir is None else Path(config_dir).expanduser()
        endpoint = os.environ.get("COLAB_MCP_URL", "").strip() or DEFAULT_ENDPOINT
        instructions = os.environ.get("COLAB_MCP_INSTRUCTIONS_FILE", "").strip()
        return cls(
            endpoint=endpoint,
            config_dir=base,
            oauth_file=base / "colab_oauth.json",
            drive_token_file=base / "drive_token.json",
            state_file=base / "colab_runtime_state.json",
            state_lock_file=base / "colab_runtime_state.lock",
            gcloud_adc_file=default_gcloud_adc(),
            daemon_lock_file=base / "colab_daemon.lock",
            daemon_state_file=base / "colab_daemon.json",
            daemon_log_file=base / "colab_daemon.log",
            require_slot=_parse_bool_env("COLAB_MCP_REQUIRE_SLOT", False),
            require_paid_ok=_parse_bool_env("COLAB_MCP_REQUIRE_PAID_OK", False),
            instructions_file=Path(instructions).expanduser() if instructions else None,
        )


def load_instructions(path: Path | None) -> str | None:
    """Read custom MCP server instructions; warn on unreadable files and truncate long text."""
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as exc:
        return (
            f"[The rules file {path} cannot be read ({type(exc).__name__}). "
            "Ask the user before creating a runtime.]"
        )
    if not text:
        return None
    if len(text) <= INSTRUCTIONS_MAX_CHARS:
        return text
    note = f"\n[This is only the start of the rules. Read the whole file first: {path}]"
    return text[: INSTRUCTIONS_MAX_CHARS - len(note)] + note


def valid_specs_summary() -> str:
    """Human-readable hardware spec list derived directly from `SPECS` and `SPEC_ALIASES`."""
    return ", ".join((*SPEC_ALIASES, *SPECS))


def parse_spec_candidates(spec: str) -> tuple[tuple[str, ...], bool]:
    """Parse a spec string (single spec, alias, or comma-separated fallback priority list).

    Returns `(candidates, filter_by_eligible)` where `filter_by_eligible` is True only when
    the caller passed a pure alias (`auto`, `gpu_best`, `tpu_best`, `cpu_best`).
    """
    cleaned = spec.strip() or "auto"
    if cleaned in SPEC_ALIASES:
        return SPEC_ALIASES[cleaned], True

    raw_parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if not raw_parts:
        return SPEC_ALIASES["auto"], True

    candidates: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        expanded = SPEC_ALIASES.get(part, (part,))
        for item in expanded:
            if item not in SPECS:
                raise ValueError(f"Unknown spec {item!r}. Valid specs: {valid_specs_summary()}")
            if item not in seen:
                seen.add(item)
                candidates.append(item)
    return tuple(candidates), False


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub OAuth tokens, JWTs, Bearer headers, and caller-supplied secrets from error/log text."""
    redacted = text
    for secret in extra_secrets:
        cleaned = secret.strip()
        if cleaned:
            redacted = redacted.replace(cleaned, "[REDACTED]")
    redacted = _GOOGLE_ACCESS_TOKEN_RE.sub("[REDACTED_ACCESS_TOKEN]", redacted)
    redacted = _GOOGLE_REFRESH_TOKEN_RE.sub("[REDACTED_REFRESH_TOKEN]", redacted)
    redacted = _GOOGLE_CLIENT_SECRET_RE.sub("[REDACTED_CLIENT_SECRET]", redacted)
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _AUTH_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _JWT_RE.sub("[REDACTED_JWT]", redacted)
    redacted = _JSON_TOKEN_FIELD_RE.sub(r"\1[REDACTED]\3", redacted)
    return redacted


def redact_value(value: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively scrub secrets from strings, lists, and dicts."""
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets)
    if isinstance(value, list):
        return [redact_value(item, extra_secrets) for item in value]
    if isinstance(value, dict):
        return {k: redact_value(v, extra_secrets) for k, v in value.items()}
    return value


def setup_guide(oauth_file: Path | None = None) -> str:
    target = oauth_file or (default_config_dir() / "colab_oauth.json")
    return (
        "Colab OAuth is not configured yet. Complete one-time setup:\n"
        "1. In Google Cloud Console, select a project and enable 'Colaboratory API' "
        "(colaboratory.googleapis.com).\n"
        "2. Create an OAuth 2.0 Client ID (Desktop app) and download client_secret.json.\n"
        "3. Run:\n"
        "   colab-headless-mcp auth --client-secret <path_to_client_secret.json> "
        "--project <GCP_PROJECT_ID>\n"
        f"Credentials are stored with mode 0600 at {target}.\n"
        "(Alternatively, if gcloud ADC already has colaboratory scope, run:\n"
        "   colab-headless-mcp auth --set-project <GCP_PROJECT_ID>)"
    )


def drive_setup_guide(drive_token_file: Path | None = None) -> str:
    target = drive_token_file or (default_config_dir() / "drive_token.json")
    return (
        "Google Drive OAuth is not configured yet. Complete one-time setup:\n"
        "1. In Google Cloud Console, enable 'Google Drive API' (drive.googleapis.com) "
        "in your OAuth project.\n"
        "2. Run:\n"
        "   colab-headless-mcp auth-drive\n"
        "   (Reuses client_id/client_secret from colab_oauth.json, or pass "
        "--client-secret <path_to_client_secret.json>.)\n"
        f"Credentials are stored locally with mode 0600 at {target}; "
        "refresh_token and client_secret never leave your machine."
    )
