"""Native Google OAuth Drive token minting and Colab RAM-only Drive bootstrap code generation."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colab_headless_mcp import auth
from colab_headless_mcp.config import drive_setup_guide, parse_rfc3339_utc

EPHEMERAL_SHM_DRIVE_TOKEN = "/dev/shm/.colab_drive_token.json"
REMOTE_MODULE_NAME = "colab_drive"
DEFAULT_MIN_TOKEN_TTL_S = 2400


class DriveSetupError(RuntimeError):
    """Raised when local Google Drive OAuth credentials are missing or incomplete."""


@dataclass(frozen=True)
class EphemeralDriveToken:
    """Short-lived, refresh-token-free Google Drive access token staged into Colab RAM."""

    access_token: str
    expiry: str
    ttl_seconds: int | None = None
    refreshed: bool = False
    root_folder_id: str = ""
    team_drive: str = ""

    @property
    def ram_payload_json(self) -> str:
        """Minimal JSON written to Colab `/dev/shm` (zero refresh_token / client_secret)."""
        payload: dict[str, str] = {
            "access_token": self.access_token,
            "expiry": self.expiry,
        }
        if self.root_folder_id:
            payload["root_folder_id"] = self.root_folder_id
        if self.team_drive:
            payload["team_drive"] = self.team_drive
        return json.dumps(payload, separators=(",", ":"))


def token_ttl_seconds(expiry: str, *, now: dt.datetime | None = None) -> int | None:
    """Return remaining lifetime in seconds for an RFC3339 expiry string, or None."""
    exp = parse_rfc3339_utc(expiry)
    if exp is None:
        return None
    ref = dt.datetime.now(dt.timezone.utc) if now is None else now.astimezone(dt.timezone.utc)
    return int((exp - ref).total_seconds())


def _format_utc_rfc3339(moment: dt.datetime) -> str:
    return (
        moment.astimezone(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )


def mint_ephemeral_drive_token(
    drive_token_file: Path,
    *,
    min_ttl_seconds: int = DEFAULT_MIN_TOKEN_TTL_S,
    force_refresh: bool = False,
    now: dt.datetime | None = None,
) -> EphemeralDriveToken:
    """Load local Drive OAuth credentials and return ONLY a short-lived `access_token`.

    When the cached `access_token` has fewer than `min_ttl_seconds` remaining (or
    `force_refresh=True`), exchanges the local `refresh_token` directly with
    ``https://oauth2.googleapis.com/token`` via pure stdlib HTTPS and atomically updates the
    local 0600 cache. Neither `refresh_token` nor `client_secret` ever leaves localhost.
    """
    if not drive_token_file.is_file():
        raise DriveSetupError(drive_setup_guide(drive_token_file))

    try:
        raw: Any = json.loads(drive_token_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DriveSetupError(
            f"Malformed Drive OAuth file at {drive_token_file}.\n\n"
            f"{drive_setup_guide(drive_token_file)}"
        ) from exc

    if not isinstance(raw, dict):
        raise DriveSetupError(drive_setup_guide(drive_token_file))

    client_id = str(raw.get("client_id", "")).strip()
    client_secret = str(raw.get("client_secret", "")).strip()
    refresh_token = str(raw.get("refresh_token", "")).strip()
    if not (client_id and client_secret and refresh_token):
        raise DriveSetupError(
            f"Incomplete Drive OAuth credentials in {drive_token_file}.\n\n"
            f"{drive_setup_guide(drive_token_file)}"
        )

    root_folder_id = str(raw.get("root_folder_id", "")).strip()
    team_drive = str(raw.get("team_drive", "")).strip()
    cached_token = str(raw.get("access_token", "")).strip()
    cached_expiry = str(raw.get("expiry", "")).strip()

    ref_now = dt.datetime.now(dt.timezone.utc) if now is None else now.astimezone(dt.timezone.utc)
    current_ttl = token_ttl_seconds(cached_expiry, now=ref_now)
    min_ttl = max(0, int(min_ttl_seconds))
    needs_refresh = (
        force_refresh or not cached_token or current_ttl is None or current_ttl < min_ttl
    )

    if needs_refresh:
        access_token, expires_in = auth.refresh_oauth_access_token(
            client_id,
            client_secret,
            refresh_token,
        )
        final_expiry = _format_utc_rfc3339(ref_now + dt.timedelta(seconds=max(0, expires_in)))
        final_ttl = token_ttl_seconds(final_expiry, now=ref_now)

        updated = dict(raw)
        updated["access_token"] = access_token
        updated["expiry"] = final_expiry
        auth.write_private_json(drive_token_file, updated)
    else:
        access_token = cached_token
        final_expiry = cached_expiry
        final_ttl = current_ttl

    return EphemeralDriveToken(
        access_token=access_token,
        expiry=final_expiry,
        ttl_seconds=final_ttl,
        refreshed=needs_refresh,
        root_folder_id=root_folder_id,
        team_drive=team_drive,
    )


def _remote_drive_module_source() -> str:
    return Path(__file__).with_name("remote_drive.py").read_text(encoding="utf-8")


def build_drive_connect_code(
    token: EphemeralDriveToken,
    *,
    deploy_client: bool = True,
    verify_quota: bool = True,
) -> str:
    """Generate Colab kernel code to stage `/dev/shm/.colab_drive_token.json` and `colab_drive`.

    Writes ONLY the short-lived `access_token` + `expiry` (mode `0600` in RAM tmpfs `/dev/shm`,
    falling back to `COLAB_DRIVE_TOKEN_JSON` if `/dev/shm` is unavailable). When `deploy_client`
    is True, atomically installs the pure-Python `colab_drive` module into Colab's `site-packages`
    (skipped when the SHA256 already matches). When `verify_quota` is True, verifies live Drive
    connectivity via `GET https://www.googleapis.com/drive/v3/about?fields=storageQuota`.
    """
    payload_json = token.ram_payload_json
    lines = [
        "import base64, hashlib, importlib, os, secrets as _sec, site, sys, sysconfig",
        "",
        "def _write_ram_drive_token(_payload):",
        f"    _path = {EPHEMERAL_SHM_DRIVE_TOKEN!r}",
        "    if not os.path.isdir('/dev/shm'):",
        "        os.environ['COLAB_DRIVE_TOKEN_JSON'] = _payload",
        "        return False",
        "    _tmp = f'{_path}.{os.getpid()}.{_sec.token_hex(4)}.tmp'",
        "    _fd = os.open(_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)",
        "    try:",
        "        with os.fdopen(_fd, 'w', encoding='utf-8') as _fh:",
        "            _fh.write(_payload)",
        "            _fh.write('\\n')",
        "        os.replace(_tmp, _path)",
        "        os.chmod(_path, 0o600)",
        "        os.environ['COLAB_DRIVE_TOKEN_PATH'] = _path",
        "        os.environ.pop('COLAB_DRIVE_TOKEN_JSON', None)",
        "        return True",
        "    except Exception:",
        "        try:",
        "            os.unlink(_tmp)",
        "        except OSError:",
        "            pass",
        "        raise",
        "",
        f"_write_ram_drive_token({payload_json!r})",
    ]

    if deploy_client:
        source_bytes = _remote_drive_module_source().encode("utf-8")
        source_b64 = base64.b64encode(source_bytes).decode("ascii")
        source_sha = hashlib.sha256(source_bytes).hexdigest()
        lines.extend(
            [
                "",
                "def _deploy_colab_drive(_b64, _sha):",
                "    _purelib = sysconfig.get_paths().get('purelib') or ''",
                "    if not _purelib or not os.path.isdir(_purelib):",
                "        _sites = [p for p in site.getsitepackages() if os.path.isdir(p)]",
                "        _fallback = '/usr/local/lib/python3/dist-packages'",
                "        _purelib = _sites[0] if _sites else _fallback",
                "    os.makedirs(_purelib, exist_ok=True)",
                f"    _dst = os.path.join(_purelib, '{REMOTE_MODULE_NAME}.py')",
                "    if os.path.isfile(_dst):",
                "        try:",
                "            with open(_dst, 'rb') as _cur:",
                "                if hashlib.sha256(_cur.read()).hexdigest() == _sha:",
                "                    return _dst",
                "        except OSError:",
                "            pass",
                "    _raw = base64.b64decode(_b64)",
                "    _tmp = f'{_dst}.{os.getpid()}.{_sec.token_hex(4)}.tmp'",
                "    try:",
                "        with open(_tmp, 'wb') as _out:",
                "            _out.write(_raw)",
                "        os.chmod(_tmp, 0o644)",
                "        os.replace(_tmp, _dst)",
                "    except Exception:",
                "        try:",
                "            os.unlink(_tmp)",
                "        except OSError:",
                "            pass",
                "        raise",
                "    if _purelib not in sys.path:",
                "        sys.path.insert(0, _purelib)",
                "    importlib.invalidate_caches()",
                "    return _dst",
                "",
                f"_deploy_colab_drive({source_b64!r}, {source_sha!r})",
            ]
        )

    if verify_quota:
        lines.extend(
            [
                "",
                f"import {REMOTE_MODULE_NAME} as _colab_drive",
                "importlib.reload(_colab_drive)",
                "print(_colab_drive.format_quota(_colab_drive.about()))",
            ]
        )
    else:
        lines.append("print('OK')")

    return "\n".join(lines) + "\n"
