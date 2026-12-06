"""Ephemeral Google Drive (`rclone`) token minting and Colab bootstrap code generation."""

from __future__ import annotations

import configparser
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from colab_headless_mcp.config import redact_secrets

REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class EphemeralDriveConfig:
    """Short-lived, refresh-token-free Google Drive configuration for Colab RAM."""

    remote: str
    sanitized_token: str
    scope: str
    raw_access_token: str
    team_drive: str = ""
    root_folder_id: str = ""


def validate_remote_name(remote: str) -> str:
    """Validate an rclone remote name against a strict character allowlist."""
    cleaned = remote.strip()
    if not REMOTE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid rclone remote name {remote!r}: must match {REMOTE_NAME_RE.pattern}"
        )
    return cleaned


def resolve_rclone_conf(preferred: Path) -> Path:
    """Return `preferred` if present, otherwise ask local `rclone config file`."""
    if preferred.is_file():
        return preferred
    try:
        proc = subprocess.run(
            ["rclone", "config", "file"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.CalledProcessError):
        return preferred
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if lines:
        discovered = Path(lines[-1]).expanduser()
        if discovered.is_file():
            return discovered
    return preferred


def mint_ephemeral_rclone_token(
    remote: str,
    rclone_conf_file: Path,
) -> EphemeralDriveConfig:
    """Refresh local rclone credentials and extract ONLY the short-lived `access_token`.

    The `refresh_token` and `client_secret` never leave the local machine.
    """
    safe_remote = validate_remote_name(remote)
    conf_path = resolve_rclone_conf(rclone_conf_file)
    if not conf_path.is_file():
        raise FileNotFoundError(f"Local rclone config not found at {conf_path}")

    try:
        subprocess.run(
            ["rclone", "about", f"{safe_remote}:"],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,
        )
    except subprocess.CalledProcessError as exc:
        detail = redact_secrets((exc.stderr or exc.stdout or "").strip()[:240])
        raise RuntimeError(f"Local rclone refresh failed for '{safe_remote}:': {detail}") from exc

    parser = configparser.ConfigParser(interpolation=None)
    parser.read(conf_path, encoding="utf-8")
    if safe_remote not in parser:
        raise KeyError(f"Remote [{safe_remote}] not found in {conf_path}")

    section = parser[safe_remote]
    raw_token = json.loads(section.get("token", "{}"))
    access_token = str(raw_token.get("access_token", "")).strip()
    if not access_token:
        raise RuntimeError(f"No access_token available for rclone remote [{safe_remote}]")

    sanitized_token = json.dumps(
        {
            "access_token": access_token,
            "token_type": raw_token.get("token_type", "Bearer"),
            "expiry": raw_token.get("expiry", ""),
        }
    )
    scope = section.get("scope", "drive").strip() or "drive"
    team_drive = section.get("team_drive", "").strip()
    root_folder_id = section.get("root_folder_id", "").strip()
    return EphemeralDriveConfig(
        remote=safe_remote,
        sanitized_token=sanitized_token,
        scope=scope,
        raw_access_token=access_token,
        team_drive=team_drive,
        root_folder_id=root_folder_id,
    )


def build_drive_bootstrap_code(
    remote: str,
    sanitized_token: str,
    scope: str,
    *,
    team_drive: str = "",
    root_folder_id: str = "",
) -> str:
    """Generate safe Colab kernel code to install SHA256-verified rclone and set RAM env vars."""
    safe_remote = validate_remote_name(remote)
    env_prefix = safe_remote.upper().replace("-", "_")
    type_key = f"RCLONE_CONFIG_{env_prefix}_TYPE"
    scope_key = f"RCLONE_CONFIG_{env_prefix}_SCOPE"
    token_key = f"RCLONE_CONFIG_{env_prefix}_TOKEN"
    team_drive_key = f"RCLONE_CONFIG_{env_prefix}_TEAM_DRIVE"
    root_folder_key = f"RCLONE_CONFIG_{env_prefix}_ROOT_FOLDER_ID"
    remote_target = f"{safe_remote}:"

    extra_env_lines = ""
    if team_drive:
        extra_env_lines += f"os.environ[{team_drive_key!r}] = {team_drive!r}\n"
    if root_folder_id:
        extra_env_lines += f"os.environ[{root_folder_key!r}] = {root_folder_id!r}\n"

    return (
        "import hashlib, io, os, shutil, subprocess, urllib.request, zipfile\n"
        "\n"
        "def _install_rclone():\n"
        "    if shutil.which('rclone') is not None:\n"
        "        return\n"
        "    _hdr = {'User-Agent': 'colab-headless-mcp/0.1'}\n"
        "    try:\n"
        "        _ver_req = urllib.request.Request(\n"
        "            'https://downloads.rclone.org/version.txt', headers=_hdr\n"
        "        )\n"
        "        _ver = urllib.request.urlopen(_ver_req, timeout=20).read().decode('utf-8')\n"
        "        _ver = _ver.strip().split()[-1]\n"
        "        _zip_name = f'rclone-{_ver}-linux-amd64.zip'\n"
        "        _sums_req = urllib.request.Request(\n"
        "            f'https://downloads.rclone.org/{_ver}/SHA256SUMS', headers=_hdr\n"
        "        )\n"
        "        _sums_raw = urllib.request.urlopen(_sums_req, timeout=30).read()\n"
        "        _sums_text = _sums_raw.decode('utf-8')\n"
        "        _expected = ''\n"
        "        for _line in _sums_text.splitlines():\n"
        "            _parts = _line.split()\n"
        "            if len(_parts) >= 2 and _parts[1].lstrip('*') == _zip_name:\n"
        "                _expected = _parts[0].lower()\n"
        "                break\n"
        "        if not _expected:\n"
        "            raise ValueError('rclone SHA256SUMS entry not found')\n"
        "        _zip_req = urllib.request.Request(\n"
        "            f'https://downloads.rclone.org/{_ver}/{_zip_name}', headers=_hdr\n"
        "        )\n"
        "        _raw = urllib.request.urlopen(_zip_req, timeout=60).read()\n"
        "        _actual = hashlib.sha256(_raw).hexdigest().lower()\n"
        "        if _actual != _expected:\n"
        "            raise ValueError('rclone zip SHA256 mismatch')\n"
        "        with zipfile.ZipFile(io.BytesIO(_raw)) as _zf:\n"
        "            _member = [n for n in _zf.namelist() if n.endswith('/rclone')][0]\n"
        "            with open('/usr/local/bin/rclone', 'wb') as _out:\n"
        "                _out.write(_zf.read(_member))\n"
        "        os.chmod('/usr/local/bin/rclone', 0o755)\n"
        "    except Exception:\n"
        "        subprocess.run(['apt-get', 'update', '-qq'], check=True, timeout=120)\n"
        "        subprocess.run(\n"
        "            ['apt-get', 'install', '-y', '-qq', 'rclone'], check=True, timeout=120\n"
        "        )\n"
        "\n"
        "_install_rclone()\n"
        f"os.environ[{type_key!r}] = 'drive'\n"
        f"os.environ[{scope_key!r}] = {scope!r}\n"
        f"os.environ[{token_key!r}] = {sanitized_token!r}\n"
        f"{extra_env_lines}"
        f"_check = subprocess.run(['rclone', 'about', {remote_target!r}], "
        "capture_output=True, text=True, check=True, timeout=30)\n"
        "print(_check.stdout.strip())\n"
    )
