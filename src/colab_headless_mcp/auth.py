"""Google OAuth 2.0 PKCE setup and in-memory access-token lifecycle manager."""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import hashlib
import http.server
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from colab_headless_mcp.config import Settings, drive_setup_guide, redact_secrets, setup_guide

OAUTH_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/colaboratory",
    "https://www.googleapis.com/auth/cloud-platform",
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
)
DRIVE_OAUTH_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/drive",)
TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


class ColabSetupError(RuntimeError):
    """Raised when local OAuth credentials are missing or incomplete."""


def write_private_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON file with 0600 permissions (POSIX)."""
    if os.name == "posix":
        existed = path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not existed or path.parent.name == "colab-headless-mcp":
            with contextlib.suppress(OSError):
                os.chmod(path.parent, 0o700)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        if os.name == "posix":
            fd = os.open(str(staging), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            os.chmod(staging, 0o600)
        else:
            staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def load_client_config(secret_path: Path) -> tuple[str, str, str]:
    """Extract `(client_id, client_secret, project_id)` from Google OAuth client JSON."""
    raw = json.loads(secret_path.read_text(encoding="utf-8"))
    block = raw.get("installed") or raw.get("web")
    if not isinstance(block, dict):
        raise ValueError(
            f"Invalid OAuth client file {secret_path}: expected 'installed' or 'web' object"
        )
    client_id = str(block.get("client_id", "")).strip()
    client_secret = str(block.get("client_secret", "")).strip()
    project_id = str(block.get("project_id", "")).strip()
    if not client_id or not client_secret:
        raise ValueError(
            f"Invalid OAuth client file {secret_path}: missing client_id or client_secret"
        )
    return client_id, client_secret, project_id


def load_saved_client_pair(cred_path: Path) -> tuple[str, str] | None:
    """Return `(client_id, client_secret)` from an existing authorized_user JSON file, or None."""
    if not cred_path.is_file():
        return None
    try:
        raw = json.loads(cred_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    client_id = str(raw.get("client_id", "")).strip()
    client_secret = str(raw.get("client_secret", "")).strip()
    if client_id and client_secret:
        return client_id, client_secret
    return None


def pkce_pair() -> tuple[str, str]:
    """Generate an RFC 7636 S256 `(code_verifier, code_challenge)` pair."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def exchange_authorization_code(
    code: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    verifier: str,
) -> dict[str, Any]:
    """Exchange an OAuth authorization code + PKCE verifier for tokens."""
    form = urllib.parse.urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": verifier,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        TOKEN_URL,
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = redact_secrets(
            exc.read().decode("utf-8", errors="replace")[:300],
            extra_secrets=(client_secret,),
        )
        raise RuntimeError(f"OAuth code exchange failed (HTTP {exc.code}): {detail}") from exc


def refresh_oauth_access_token(
    client_id: str,
    client_secret: str,
    refresh_token: str,
    *,
    timeout_s: float = 30.0,
) -> tuple[str, int]:
    """Exchange a local `refresh_token` for a fresh short-lived `(access_token, expires_in)`."""
    form = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        TOKEN_URL,
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            token_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = redact_secrets(
            exc.read().decode("utf-8", errors="replace")[:240],
            extra_secrets=(client_secret, refresh_token),
        )
        raise RuntimeError(f"OAuth token refresh failed (HTTP {exc.code}): {detail}") from exc

    token = str(token_data.get("access_token", "")).strip()
    expires_in = int(token_data.get("expires_in", 3600))
    if not token:
        raise RuntimeError("OAuth token refresh returned empty access_token")
    return token, expires_in


class TokenManager:
    """Refreshes Google OAuth2 `authorized_user` tokens in memory without external CLIs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = Settings.from_env() if settings is None else settings
        self._lock = threading.Lock()
        self._access_token: str | None = None
        self._expires_at: float = 0.0
        self._quota_project: str = ""

    def invalidate(self) -> None:
        """Clear cached access token so the next request triggers a fresh OAuth refresh."""
        with self._lock:
            self._access_token = None
            self._expires_at = 0.0

    def _find_cred_file(self) -> Path | None:
        for candidate in (self._settings.oauth_file, self._settings.gcloud_adc_file):
            if candidate.is_file():
                return candidate
        return None

    def get_auth(self) -> tuple[str, str]:
        """Return `(access_token, quota_project_id)`, refreshing from disk if needed."""
        manual = os.environ.get("COLAB_ACCESS_TOKEN", "").strip()
        env_project = os.environ.get("COLAB_PROJECT", "").strip()
        if manual:
            return manual, env_project

        with self._lock:
            now = time.time()
            if self._access_token and now < self._expires_at:
                return self._access_token, env_project or self._quota_project

            cred_file = self._find_cred_file()
            if cred_file is None:
                raise ColabSetupError(setup_guide(self._settings.oauth_file))

            raw = json.loads(cred_file.read_text(encoding="utf-8"))
            client_id = str(raw.get("client_id", "")).strip()
            client_secret = str(raw.get("client_secret", "")).strip()
            refresh_token = str(raw.get("refresh_token", "")).strip()
            quota_project = env_project or str(raw.get("quota_project_id", "")).strip()

            if not (client_id and client_secret and refresh_token):
                raise ColabSetupError(
                    f"Incomplete credentials in {cred_file}.\n\n"
                    f"{setup_guide(self._settings.oauth_file)}"
                )
            if not quota_project:
                raise ColabSetupError(
                    f"Missing quota_project_id in {cred_file}. Run:\n"
                    "  colab-headless-mcp auth --set-project <GCP_PROJECT_ID>"
                )

            token, expires_in = refresh_oauth_access_token(client_id, client_secret, refresh_token)
            self._access_token = token
            self._expires_at = now + max(60, expires_in - 300)
            self._quota_project = quota_project
            return token, quota_project


def capture_oauth_callback(
    *,
    timeout_s: float = 300.0,
) -> tuple[http.server.HTTPServer, threading.Event, dict[str, str]]:
    """Create a localhost callback server that ignores browser noise like `/favicon.ico`."""
    captured: dict[str, str] = {}
    ready_event = threading.Event()

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format_str: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            if parsed.path != "/" or ("code" not in params and "error" not in params):
                self.send_response(204)
                self.end_headers()
                return

            if "error" in params:
                captured["error"] = params["error"][0]
            if "code" in params:
                captured["code"] = params["code"][0]
            if "state" in params:
                captured["state"] = params["state"][0]

            body = (
                b"<html><body style='font-family:sans-serif;padding:2rem'>"
                b"<h2>colab-headless-mcp OAuth complete</h2>"
                b"<p>You may close this tab and return to your terminal.</p>"
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            ready_event.set()

    server = http.server.HTTPServer(("127.0.0.1", 0), CallbackHandler)
    server.timeout = min(1.0, max(0.05, timeout_s))
    return server, ready_event, captured


def wait_for_oauth_callback(
    server: http.server.HTTPServer,
    ready_event: threading.Event,
    *,
    timeout_s: float = 300.0,
) -> bool:
    """Serve requests until the real OAuth callback arrives or `timeout_s` elapses."""
    deadline = time.monotonic() + timeout_s
    while not ready_event.is_set() and time.monotonic() < deadline:
        server.handle_request()
    return ready_event.is_set()


def _run_pkce_oauth_flow(
    client_id: str,
    client_secret: str,
    scopes: tuple[str, ...],
    *,
    manual: bool = False,
    timeout_s: float = 300.0,
    label: str = "Google Colab MCP",
) -> dict[str, Any]:
    """Run an interactive Google OAuth 2.0 PKCE browser consent flow and return token JSON."""
    verifier, challenge = pkce_pair()
    state_nonce = secrets.token_urlsafe(24)
    server, ready_event, captured = capture_oauth_callback(timeout_s=timeout_s)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/"

    auth_query = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(scopes),
            "access_type": "offline",
            "prompt": "consent",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state_nonce,
        }
    )
    auth_url = f"{AUTH_URL}?{auth_query}"

    print(f"\nOpen this URL in your browser to authorize {label}:\n")
    print(f"  {auth_url}\n", flush=True)

    try:
        if manual:
            server.server_close()
            pasted = input(
                "Paste the full http://127.0.0.1:... redirect URL after consenting: "
            ).strip()
            parsed = urllib.parse.urlparse(pasted)
            params = urllib.parse.parse_qs(parsed.query)
            if "error" in params:
                raise RuntimeError(f"OAuth failed: {params['error'][0]}")
            if params.get("state", [""])[0] != state_nonce:
                raise RuntimeError("OAuth state mismatch")
            code = params.get("code", [""])[0]
        else:
            with contextlib.suppress(Exception):
                webbrowser.open(auth_url)
            print(
                f"Waiting for browser callback on {redirect_uri} "
                "(Ctrl+C or use --manual if headless)...",
                flush=True,
            )
            received = wait_for_oauth_callback(server, ready_event, timeout_s=timeout_s)
            if not received:
                raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for OAuth callback")
            if "error" in captured:
                raise RuntimeError(f"OAuth failed: {captured['error']}")
            if captured.get("state") != state_nonce:
                raise RuntimeError("OAuth state mismatch")
            code = captured.get("code", "")
    finally:
        server.server_close()

    if not code:
        raise RuntimeError("No authorization code received")

    return exchange_authorization_code(code, client_id, client_secret, redirect_uri, verifier)


def run_pkce_login(
    secret_path: Path,
    project_id: str | None = None,
    *,
    manual: bool = False,
    settings: Settings | None = None,
    timeout_s: float = 300.0,
) -> Path:
    """Run interactive OAuth 2.0 PKCE consent flow for Colab and save 0600 credentials."""
    resolved = Settings.from_env() if settings is None else settings
    client_id, client_secret, detected_project = load_client_config(secret_path)
    quota_project = (project_id or detected_project).strip()
    if not quota_project:
        raise ValueError("Quota project ID is required: pass --project <GCP_PROJECT_ID>")

    token_resp = _run_pkce_oauth_flow(
        client_id,
        client_secret,
        OAUTH_SCOPES,
        manual=manual,
        timeout_s=timeout_s,
        label="Google Colab MCP",
    )
    refresh_token = str(token_resp.get("refresh_token", "")).strip()
    if not refresh_token:
        raise RuntimeError(
            "OAuth response did not include a refresh_token; re-run and approve consent"
        )

    saved = {
        "type": "authorized_user",
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "quota_project_id": quota_project,
    }
    write_private_json(resolved.oauth_file, saved)
    print(
        f"Saved Colab OAuth credentials to {resolved.oauth_file} "
        f"(mode 0600, project={quota_project}).",
        file=sys.stderr,
    )
    return resolved.oauth_file


def run_drive_pkce_login(
    secret_path: Path | None = None,
    *,
    manual: bool = False,
    settings: Settings | None = None,
    timeout_s: float = 300.0,
    now: dt.datetime | None = None,
) -> Path:
    """Run interactive OAuth 2.0 PKCE consent flow for Google Drive and save 0600 credentials.

    When `secret_path` is omitted, automatically reuses `client_id` and `client_secret` from
    `colab_oauth.json` (or an existing `drive_token.json`).
    """
    resolved = Settings.from_env() if settings is None else settings
    if secret_path is not None:
        client_id, client_secret, _ = load_client_config(secret_path)
    else:
        pair = load_saved_client_pair(resolved.oauth_file) or load_saved_client_pair(
            resolved.drive_token_file
        )
        if pair is None:
            raise ColabSetupError(
                "No OAuth client_id/client_secret found. Pass --client-secret <path> or run "
                "`colab-headless-mcp auth` first.\n\n"
                f"{drive_setup_guide(resolved.drive_token_file)}"
            )
        client_id, client_secret = pair

    token_resp = _run_pkce_oauth_flow(
        client_id,
        client_secret,
        DRIVE_OAUTH_SCOPES,
        manual=manual,
        timeout_s=timeout_s,
        label="Google Drive (colab-headless-mcp)",
    )
    refresh_token = str(token_resp.get("refresh_token", "")).strip()
    if not refresh_token:
        raise RuntimeError(
            "OAuth response did not include a refresh_token; re-run and approve consent"
        )

    access_token = str(token_resp.get("access_token", "")).strip()
    expires_in = int(token_resp.get("expires_in", 3600))
    ref_now = dt.datetime.now(dt.timezone.utc) if now is None else now.astimezone(dt.timezone.utc)
    expiry = (
        (ref_now + dt.timedelta(seconds=max(0, expires_in)))
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )

    saved: dict[str, Any] = {
        "type": "authorized_user",
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "scope": " ".join(DRIVE_OAUTH_SCOPES),
    }
    if access_token:
        saved["access_token"] = access_token
        saved["expiry"] = expiry
    write_private_json(resolved.drive_token_file, saved)
    print(
        f"Saved Google Drive OAuth credentials to {resolved.drive_token_file} (mode 0600).",
        file=sys.stderr,
    )
    return resolved.drive_token_file


def set_project_only(project_id: str, *, settings: Settings | None = None) -> Path:
    """Copy or update `quota_project_id` into `colab_oauth.json` with mode 0600."""
    resolved = Settings.from_env() if settings is None else settings
    target = resolved.oauth_file if resolved.oauth_file.exists() else resolved.gcloud_adc_file
    if not target.exists():
        raise FileNotFoundError(
            f"No existing credential file at {resolved.oauth_file} or {resolved.gcloud_adc_file}"
        )
    data = json.loads(target.read_text(encoding="utf-8"))
    data["quota_project_id"] = project_id.strip()
    write_private_json(resolved.oauth_file, data)
    return resolved.oauth_file
