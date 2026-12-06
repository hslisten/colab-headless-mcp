"""Ephemeral Google Drive (`rclone`) token minting and Colab bootstrap code generation."""

from __future__ import annotations

import configparser
import json
import re
import subprocess
from pathlib import Path

from colab_headless_mcp.config import redact_secrets

REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_remote_name(remote: str) -> str:
    """Validate an rclone remote name against a strict character allowlist."""
    cleaned = remote.strip()
    if not REMOTE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid rclone remote name {remote!r}: must match {REMOTE_NAME_RE.pattern}"
        )
    return cleaned


def mint_ephemeral_rclone_token(
    remote: str,
    rclone_conf_file: Path,
) -> tuple[str, str, str]:
    """Refresh local rclone credentials and extract ONLY the short-lived `access_token`.

    Returns `(sanitized_token_json, scope, raw_access_token)`. The `refresh_token` and
    `client_secret` never leave the local machine.
    """
    safe_remote = validate_remote_name(remote)
    if not rclone_conf_file.is_file():
        raise FileNotFoundError(f"Local rclone config not found at {rclone_conf_file}")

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
    parser.read(rclone_conf_file, encoding="utf-8")
    if safe_remote not in parser:
        raise KeyError(f"Remote [{safe_remote}] not found in {rclone_conf_file}")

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
    return sanitized_token, scope, access_token


def build_drive_bootstrap_code(remote: str, sanitized_token: str, scope: str) -> str:
    """Generate safe Colab kernel code to install SHA256-verified rclone and set RAM env vars."""
    safe_remote = validate_remote_name(remote)
    env_prefix = safe_remote.upper().replace("-", "_")
    type_key = f"RCLONE_CONFIG_{env_prefix}_TYPE"
    scope_key = f"RCLONE_CONFIG_{env_prefix}_SCOPE"
    token_key = f"RCLONE_CONFIG_{env_prefix}_TOKEN"
    remote_target = f"{safe_remote}:"

    return (
        "import hashlib, io, os, shutil, subprocess, urllib.request, zipfile\n"
        "\n"
        "def _install_rclone():\n"
        "    if shutil.which('rclone') is not None:\n"
        "        return\n"
        "    _hdr = {'User-Agent': 'colab-headless-mcp/0.1'}\n"
        "    _zip_name = 'rclone-current-linux-amd64.zip'\n"
        "    try:\n"
        "        _sums_req = urllib.request.Request(\n"
        "            'https://downloads.rclone.org/SHA256SUMS', headers=_hdr\n"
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
        "            f'https://downloads.rclone.org/{_zip_name}', headers=_hdr\n"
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
        f"_check = subprocess.run(['rclone', 'about', {remote_target!r}], "
        "capture_output=True, text=True, check=True, timeout=30)\n"
        "print(_check.stdout.strip())\n"
    )
