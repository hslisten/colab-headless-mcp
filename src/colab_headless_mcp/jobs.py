"""Detached background job lifecycle and non-blocking log/status inspection on Colab."""

from __future__ import annotations

import base64
import json
import re
import secrets
import time
from collections.abc import Sequence
from typing import Any

from colab_headless_mcp import jupyter
from colab_headless_mcp.client import ColabUpstreamClient

JOBS_ROOT = "/tmp/colab-jobs"
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
HEARTBEAT_INTERVAL_S = 15.0
STALE_HEARTBEAT_THRESHOLD_S = 60.0


def validate_job_id(job_id: str) -> str:
    cleaned = job_id.strip()
    if not JOB_ID_RE.match(cleaned):
        raise ValueError(f"Invalid job_id {job_id!r}: must match {JOB_ID_RE.pattern}")
    return cleaned


def generate_job_id(prefix: str = "job") -> str:
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "", prefix)[:24] or "job"
    if not safe_prefix[0].isalnum():
        safe_prefix = "job"
    return f"{safe_prefix}-{int(time.time())}-{secrets.token_hex(3)}"


def build_job_start_code(
    job_id: str,
    source_code: str,
    *,
    script_args: Sequence[str] = (),
    workdir: str | None = None,
) -> str:
    """Generate Colab kernel code that launches `source_code` in a detached background process.

    The launched process runs under a lightweight supervisor (`runner.py`) inside a fresh
    session (`start_new_session=True`), streaming unbuffered stdout/stderr to
    `/tmp/colab-jobs/<job_id>/output.log` and writing atomic lifecycle metadata to
    `/tmp/colab-jobs/<job_id>/meta.json`. The main Jupyter kernel returns immediately.
    """
    safe_id = validate_job_id(job_id)
    b64_source = base64.b64encode(source_code.encode("utf-8")).decode("ascii")
    args_list = [str(a) for a in script_args]
    cwd_val = str(workdir).strip() if workdir else ""

    runner_source = (
        "import json, os, signal, subprocess, sys, threading, time\n"
        "job_dir = sys.argv[1]\n"
        "script_path = sys.argv[2]\n"
        "meta_path = os.path.join(job_dir, 'meta.json')\n"
        "log_path = os.path.join(job_dir, 'output.log')\n"
        "job_id = os.path.basename(job_dir)\n"
        "cwd = sys.argv[3] or None\n"
        "child_args = json.loads(sys.argv[4])\n"
        "meta_lock = threading.Lock()\n"
        "\n"
        "def write_meta(payload):\n"
        "    with meta_lock:\n"
        "        tmp = meta_path + '.tmp'\n"
        "        with open(tmp, 'w', encoding='utf-8') as fh:\n"
        "            json.dump(payload, fh, indent=2)\n"
        "        os.replace(tmp, meta_path)\n"
        "\n"
        "started_at = time.time()\n"
        "env = os.environ.copy()\n"
        "env['PYTHONUNBUFFERED'] = '1'\n"
        "killed = {'flag': False}\n"
        "stop_hb = threading.Event()\n"
        "with open(log_path, 'ab', buffering=0) as log_fh:\n"
        "    proc = subprocess.Popen(\n"
        "        [sys.executable, '-u', script_path, *child_args],\n"
        "        stdout=log_fh,\n"
        "        stderr=subprocess.STDOUT,\n"
        "        stdin=subprocess.DEVNULL,\n"
        "        cwd=cwd,\n"
        "        env=env,\n"
        "        start_new_session=True,\n"
        "    )\n"
        "    pgid = os.getpgid(proc.pid)\n"
        "    meta = {\n"
        "        'job_id': job_id,\n"
        "        'status': 'running',\n"
        "        'pid': proc.pid,\n"
        "        'pgid': pgid,\n"
        "        'runner_pid': os.getpid(),\n"
        "        'started_at': started_at,\n"
        "        'heartbeat_at': started_at,\n"
        "        'finished_at': None,\n"
        "        'duration_s': None,\n"
        "        'exit_code': None,\n"
        "        'log_path': log_path,\n"
        "        'meta_path': meta_path,\n"
        "        'script_path': script_path,\n"
        "    }\n"
        "    write_meta(meta)\n"
        "\n"
        "    def _heartbeat():\n"
        f"        while not stop_hb.wait({HEARTBEAT_INTERVAL_S!r}):\n"
        "            meta['heartbeat_at'] = time.time()\n"
        "            write_meta(meta)\n"
        "\n"
        "    hb_thread = threading.Thread(target=_heartbeat, daemon=True)\n"
        "    hb_thread.start()\n"
        "\n"
        "    def _forward(signum, _frame):\n"
        "        killed['flag'] = True\n"
        "        try:\n"
        "            os.killpg(pgid, signum)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "\n"
        "    signal.signal(signal.SIGTERM, _forward)\n"
        "    rc = proc.wait()\n"
        "    stop_hb.set()\n"
        "    hb_thread.join(timeout=1.0)\n"
        "\n"
        "finished_at = time.time()\n"
        "meta['exit_code'] = rc\n"
        "meta['finished_at'] = finished_at\n"
        "meta['heartbeat_at'] = finished_at\n"
        "meta['duration_s'] = round(finished_at - started_at, 2)\n"
        "if killed['flag'] or rc < 0:\n"
        "    meta['status'] = 'killed'\n"
        "elif rc == 0:\n"
        "    meta['status'] = 'succeeded'\n"
        "else:\n"
        "    meta['status'] = 'failed'\n"
        "write_meta(meta)\n"
    )
    b64_runner = base64.b64encode(runner_source.encode("utf-8")).decode("ascii")

    return (
        "import base64, json, os, subprocess, sys, time\n"
        f"_root = {JOBS_ROOT!r}\n"
        f"_job_id = {safe_id!r}\n"
        "_job_dir = os.path.join(_root, _job_id)\n"
        "os.makedirs(_job_dir, exist_ok=True)\n"
        "_script = os.path.join(_job_dir, 'script.py')\n"
        "_runner = os.path.join(_job_dir, 'runner.py')\n"
        "_meta = os.path.join(_job_dir, 'meta.json')\n"
        f"open(_script, 'wb').write(base64.b64decode({b64_source!r}))\n"
        f"open(_runner, 'wb').write(base64.b64decode({b64_runner!r}))\n"
        "_p = subprocess.Popen(\n"
        f"    [sys.executable, '-u', _runner, _job_dir, _script, {cwd_val!r}, "
        f"{json.dumps(args_list)!r}],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        "    close_fds=True,\n"
        ")\n"
        "_deadline = time.time() + 10.0\n"
        "while not os.path.isfile(_meta) and time.time() < _deadline:\n"
        "    time.sleep(0.05)\n"
        "if os.path.isfile(_meta):\n"
        "    print(open(_meta, 'r', encoding='utf-8').read().strip())\n"
        "else:\n"
        "    print(json.dumps({'job_id': _job_id, 'status': 'starting', "
        "'runner_pid': _p.pid, 'log_path': os.path.join(_job_dir, 'output.log'), "
        "'meta_path': _meta}))\n"
    )


def build_job_kill_code(job_id: str, *, force: bool = False) -> str:
    """Generate Colab kernel code to terminate a detached job's process group cleanly."""
    safe_id = validate_job_id(job_id)
    sig_name = "SIGKILL" if force else "SIGTERM"
    return (
        "import json, os, signal, time\n"
        f"_meta_path = os.path.join({JOBS_ROOT!r}, {safe_id!r}, 'meta.json')\n"
        "if not os.path.isfile(_meta_path):\n"
        f"    raise FileNotFoundError('Job metadata not found: ' + {safe_id!r})\n"
        "_meta = json.load(open(_meta_path, 'r', encoding='utf-8'))\n"
        "_pgid = _meta.get('pgid') or _meta.get('pid')\n"
        "_signaled = False\n"
        "if _pgid and _pgid != os.getpgrp():\n"
        "    try:\n"
        f"        os.killpg(int(_pgid), signal.{sig_name})\n"
        "        _signaled = True\n"
        "    except ProcessLookupError:\n"
        "        pass\n"
        "time.sleep(0.3)\n"
        "if os.path.isfile(_meta_path):\n"
        "    _meta = json.load(open(_meta_path, 'r', encoding='utf-8'))\n"
        "if _signaled and _meta.get('status') == 'running':\n"
        "    _meta['status'] = 'killed'\n"
        "    _meta['finished_at'] = time.time()\n"
        "    _tmp = _meta_path + '.tmp'\n"
        "    open(_tmp, 'w', encoding='utf-8').write(json.dumps(_meta, indent=2))\n"
        "    os.replace(_tmp, _meta_path)\n"
        f"print(json.dumps({{'ok': True, 'job_id': {safe_id!r}, 'signaled': _signaled, "
        f"'signal': {sig_name!r}, 'status': _meta.get('status')}}))\n"
    )


def annotate_job_meta(
    meta: dict[str, Any],
    *,
    now: float | None = None,
    stale_threshold_s: float = STALE_HEARTBEAT_THRESHOLD_S,
) -> dict[str, Any]:
    """Attach live elapsed/heartbeat diagnostics and flag OOM/stalled jobs."""
    ts = time.time() if now is None else float(now)
    if meta.get("status") == "running":
        started_at = meta.get("started_at")
        if isinstance(started_at, (int, float)):
            meta["elapsed_s"] = round(max(0.0, ts - float(started_at)), 1)
        heartbeat_at = meta.get("heartbeat_at")
        if isinstance(heartbeat_at, (int, float)):
            age_s = round(max(0.0, ts - float(heartbeat_at)), 1)
            meta["heartbeat_age_s"] = age_s
            if age_s > stale_threshold_s:
                meta["status"] = "stalled"
                meta["stale_warning"] = (
                    f"No supervisor heartbeat for {age_s}s; job or supervisor may have been "
                    "OOM-killed or the runtime restarted."
                )
    return meta


def get_job_status(
    client: ColabUpstreamClient,
    runtime_name: str,
    job_id: str,
    *,
    tail_bytes: int = 4096,
    stale_threshold_s: float = STALE_HEARTBEAT_THRESHOLD_S,
) -> dict[str, Any]:
    """Read detached job status and optional log tail strictly via Jupyter REST (non-blocking)."""
    safe_id = validate_job_id(job_id)
    conn = client.get_connection_info(runtime_name)
    meta_path = f"{JOBS_ROOT}/{safe_id}/meta.json"
    raw = jupyter.read_remote_bytes(client, runtime_name, meta_path, conn=conn)
    meta = annotate_job_meta(
        json.loads(raw.decode("utf-8")),
        stale_threshold_s=stale_threshold_s,
    )
    if tail_bytes > 0:
        log_path = f"{JOBS_ROOT}/{safe_id}/output.log"
        try:
            tail = jupyter.tail_remote_file(
                client, runtime_name, log_path, tail_bytes=tail_bytes, conn=conn
            )
            meta["log_bytes"] = tail["total_bytes"]
            meta["log_tail"] = tail["text"]
            meta["log_truncated"] = tail["truncated"]
            meta["log_next_offset"] = tail.get("next_offset", tail["total_bytes"])
        except FileNotFoundError:
            meta["log_bytes"] = 0
            meta["log_tail"] = ""
            meta["log_truncated"] = False
            meta["log_next_offset"] = 0
    meta["ok"] = True
    return meta


def get_job_logs(
    client: ColabUpstreamClient,
    runtime_name: str,
    job_id: str,
    *,
    tail_bytes: int = 16384,
    offset: int | None = None,
) -> dict[str, Any]:
    """Read tail or incremental byte range of a detached job's log (non-blocking)."""
    safe_id = validate_job_id(job_id)
    log_path = f"{JOBS_ROOT}/{safe_id}/output.log"
    if offset is not None:
        res = jupyter.read_remote_range(
            client,
            runtime_name,
            log_path,
            offset=offset,
            max_bytes=tail_bytes,
        )
    else:
        res = jupyter.tail_remote_file(client, runtime_name, log_path, tail_bytes=tail_bytes)
    res["job_id"] = safe_id
    return res


def list_jobs(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    stale_threshold_s: float = STALE_HEARTBEAT_THRESHOLD_S,
) -> dict[str, Any]:
    """List all detached jobs on a runtime via Jupyter Contents + Files APIs (non-blocking)."""
    conn = client.get_connection_info(runtime_name)
    try:
        listing = jupyter.list_remote_dir(client, runtime_name, JOBS_ROOT)
    except FileNotFoundError:
        return {"ok": True, "jobs": []}

    jobs_out: list[dict[str, Any]] = []
    for entry in listing.get("entries") or []:
        if entry.get("type") != "directory":
            continue
        name = str(entry.get("name", ""))
        if not JOB_ID_RE.match(name):
            continue
        try:
            raw = jupyter.read_remote_bytes(
                client, runtime_name, f"{JOBS_ROOT}/{name}/meta.json", conn=conn
            )
            meta = annotate_job_meta(
                json.loads(raw.decode("utf-8")),
                stale_threshold_s=stale_threshold_s,
            )
            jobs_out.append(meta)
        except Exception:
            jobs_out.append({"job_id": name, "status": "unknown"})

    jobs_out.sort(key=lambda item: float(item.get("started_at") or 0.0), reverse=True)
    return {"ok": True, "jobs": jobs_out}
