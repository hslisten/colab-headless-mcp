"""Detached background job lifecycle, telemetry, post hooks, and non-blocking REST inspection."""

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
    source_code: str | None = None,
    *,
    command: str | Sequence[str] | None = None,
    script_args: Sequence[str] = (),
    workdir: str | None = None,
    post_command: str | None = None,
) -> str:
    """Generate Colab kernel code that launches a Python script or shell command detached.

    The launched process runs under a lightweight supervisor (`runner.py`) inside a fresh
    session (`start_new_session=True`), streaming unbuffered stdout/stderr to
    `/tmp/colab-jobs/<job_id>/output.log`, collecting live GPU/RAM/disk telemetry every
    heartbeat, optionally running `post_command` before marking terminal status, and
    writing atomic metadata to `/tmp/colab-jobs/<job_id>/meta.json`.
    """
    safe_id = validate_job_id(job_id)
    has_code = bool(source_code and source_code.strip())
    has_cmd = bool(command) if isinstance(command, str) else bool(command and len(command) > 0)
    if has_code == has_cmd:
        raise ValueError("Provide exactly one of non-empty 'source_code' or 'command'")

    if has_code:
        assert source_code is not None
        mode = "python"
        cmd_payload: str | list[str] = ""
        b64_source = base64.b64encode(source_code.encode("utf-8")).decode("ascii")
    elif isinstance(command, str):
        cleaned_cmd = command.strip()
        if not cleaned_cmd:
            raise ValueError("'command' must be non-empty")
        mode = "shell"
        cmd_payload = cleaned_cmd
        b64_source = ""
    else:
        assert command is not None
        argv_list = [str(part) for part in command]
        if not argv_list or not argv_list[0].strip():
            raise ValueError("'command' argv list must be non-empty")
        mode = "argv"
        cmd_payload = argv_list
        b64_source = ""

    cleaned_post = str(post_command).strip() if post_command and post_command.strip() else None
    spec_obj: dict[str, Any] = {
        "mode": mode,
        "command": cmd_payload,
        "args": [str(a) for a in script_args],
        "workdir": str(workdir).strip() if workdir else None,
        "post_command": cleaned_post,
    }
    b64_spec = base64.b64encode(json.dumps(spec_obj).encode("utf-8")).decode("ascii")

    runner_source = (
        "import json, os, shutil, signal, subprocess, sys, threading, time\n"
        "job_dir = sys.argv[1]\n"
        "spec_path = os.path.join(job_dir, 'job_spec.json')\n"
        "script_path = os.path.join(job_dir, 'script.py')\n"
        "meta_path = os.path.join(job_dir, 'meta.json')\n"
        "log_path = os.path.join(job_dir, 'output.log')\n"
        "job_id = os.path.basename(job_dir)\n"
        "spec = json.load(open(spec_path, 'r', encoding='utf-8'))\n"
        "mode = spec.get('mode', 'python')\n"
        "cwd = spec.get('workdir') or None\n"
        "child_args = spec.get('args') or []\n"
        "command = spec.get('command')\n"
        "post_command = spec.get('post_command')\n"
        "meta_lock = threading.Lock()\n"
        "\n"
        "def _shell_argv(cmd_str):\n"
        "    if os.path.exists('/bin/bash'):\n"
        "        return ['/bin/bash', '-lc', cmd_str]\n"
        "    return ['/bin/sh', '-c', cmd_str]\n"
        "\n"
        "def collect_telemetry():\n"
        "    info = {}\n"
        "    try:\n"
        "        if hasattr(os, 'getloadavg'):\n"
        "            info['cpu_load_1m'] = round(os.getloadavg()[0], 2)\n"
        "    except OSError:\n"
        "        pass\n"
        "    try:\n"
        "        if os.path.isfile('/proc/meminfo'):\n"
        "            mem = {}\n"
        "            with open('/proc/meminfo', 'r', encoding='utf-8') as fh:\n"
        "                for line in fh:\n"
        "                    parts = line.split()\n"
        "                    if len(parts) >= 2:\n"
        "                        mem[parts[0].rstrip(':')] = int(parts[1])\n"
        "            total_kb = mem.get('MemTotal', 0)\n"
        "            avail_kb = mem.get('MemAvailable', mem.get('MemFree', 0))\n"
        "            if total_kb > 0:\n"
        "                used_kb = max(0, total_kb - avail_kb)\n"
        "                info['ram_total_gb'] = round(total_kb / (1024 * 1024), 2)\n"
        "                info['ram_used_gb'] = round(used_kb / (1024 * 1024), 2)\n"
        "                info['ram_pct'] = round((used_kb / total_kb) * 100.0, 1)\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        du_root = '/tmp' if os.path.isdir('/tmp') else job_dir\n"
        "        du = shutil.disk_usage(du_root)\n"
        "        info['tmp_free_gb'] = round(du.free / 1e9, 2)\n"
        "        info['tmp_total_gb'] = round(du.total / 1e9, 2)\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        if shutil.which('nvidia-smi') is not None:\n"
        "            out = subprocess.check_output(\n"
        "                [\n"
        "                    'nvidia-smi',\n"
        "                    '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu',\n"
        "                    '--format=csv,noheader,nounits',\n"
        "                ],\n"
        "                stderr=subprocess.DEVNULL,\n"
        "                text=True,\n"
        "                timeout=2,\n"
        "            )\n"
        "            gpus = []\n"
        "            for line in out.splitlines():\n"
        "                cols = [c.strip() for c in line.split(',')]\n"
        "                if len(cols) >= 6:\n"
        "                    gpus.append({\n"
        "                        'index': int(cols[0]),\n"
        "                        'name': cols[1],\n"
        "                        'util_pct': int(float(cols[2])),\n"
        "                        'mem_used_mb': int(float(cols[3])),\n"
        "                        'mem_total_mb': int(float(cols[4])),\n"
        "                        'temp_c': int(float(cols[5])),\n"
        "                    })\n"
        "            if gpus:\n"
        "                info['gpus'] = gpus\n"
        "    except Exception:\n"
        "        pass\n"
        "    return info\n"
        "\n"
        "def write_meta(payload):\n"
        "    with meta_lock:\n"
        "        tmp = meta_path + '.tmp'\n"
        "        with open(tmp, 'w', encoding='utf-8') as fh:\n"
        "            json.dump(payload, fh, indent=2)\n"
        "        os.replace(tmp, meta_path)\n"
        "\n"
        "if mode == 'python':\n"
        "    launch_argv = [sys.executable, '-u', script_path, *child_args]\n"
        "elif mode == 'shell':\n"
        "    launch_argv = _shell_argv(str(command))\n"
        "else:\n"
        "    launch_argv = [str(x) for x in command]\n"
        "\n"
        "started_at = time.time()\n"
        "env = os.environ.copy()\n"
        "env['PYTHONUNBUFFERED'] = '1'\n"
        "killed = {'flag': False}\n"
        "stop_hb = threading.Event()\n"
        "with open(log_path, 'ab', buffering=0) as log_fh:\n"
        "    proc = subprocess.Popen(\n"
        "        launch_argv,\n"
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
        "        'mode': mode,\n"
        "        'status': 'running',\n"
        "        'pid': proc.pid,\n"
        "        'pgid': pgid,\n"
        "        'runner_pid': os.getpid(),\n"
        "        'started_at': started_at,\n"
        "        'heartbeat_at': started_at,\n"
        "        'finished_at': None,\n"
        "        'duration_s': None,\n"
        "        'exit_code': None,\n"
        "        'post_exit_code': None,\n"
        "        'log_path': log_path,\n"
        "        'meta_path': meta_path,\n"
        "        'script_path': script_path if mode == 'python' else None,\n"
        "        'telemetry': collect_telemetry(),\n"
        "    }\n"
        "    write_meta(meta)\n"
        "\n"
        "    def _heartbeat():\n"
        f"        while not stop_hb.wait({HEARTBEAT_INTERVAL_S!r}):\n"
        "            meta['heartbeat_at'] = time.time()\n"
        "            meta['telemetry'] = collect_telemetry()\n"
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
        "    post_rc = None\n"
        "    if post_command:\n"
        "        meta['status'] = 'running_post'\n"
        "        meta['exit_code'] = rc\n"
        "        meta['heartbeat_at'] = time.time()\n"
        "        write_meta(meta)\n"
        "        log_fh.write(b'\\n--- [colab-job post_command] ---\\n')\n"
        "        post_env = os.environ.copy()\n"
        "        post_env['PYTHONUNBUFFERED'] = '1'\n"
        "        post_env['COLAB_JOB_ID'] = job_id\n"
        "        post_env['COLAB_JOB_EXIT_CODE'] = str(rc)\n"
        "        post_env['COLAB_JOB_DIR'] = job_dir\n"
        "        post_env['COLAB_JOB_LOG'] = log_path\n"
        "        post_proc = subprocess.Popen(\n"
        "            _shell_argv(str(post_command)),\n"
        "            stdout=log_fh,\n"
        "            stderr=subprocess.STDOUT,\n"
        "            stdin=subprocess.DEVNULL,\n"
        "            cwd=cwd,\n"
        "            env=post_env,\n"
        "            start_new_session=True,\n"
        "        )\n"
        "        post_rc = post_proc.wait()\n"
        "    stop_hb.set()\n"
        "    hb_thread.join(timeout=1.0)\n"
        "\n"
        "finished_at = time.time()\n"
        "meta['exit_code'] = rc\n"
        "meta['post_exit_code'] = post_rc\n"
        "meta['finished_at'] = finished_at\n"
        "meta['heartbeat_at'] = finished_at\n"
        "meta['duration_s'] = round(finished_at - started_at, 2)\n"
        "meta['telemetry'] = collect_telemetry()\n"
        "if killed['flag'] or rc < 0:\n"
        "    meta['status'] = 'killed'\n"
        "elif rc == 0:\n"
        "    meta['status'] = 'succeeded'\n"
        "else:\n"
        "    meta['status'] = 'failed'\n"
        "write_meta(meta)\n"
    )
    b64_runner = base64.b64encode(runner_source.encode("utf-8")).decode("ascii")

    script_write = (
        f"open(_script, 'wb').write(base64.b64decode({b64_source!r}))\n" if has_code else ""
    )
    return (
        "import base64, json, os, subprocess, sys, time\n"
        f"_root = {JOBS_ROOT!r}\n"
        f"_job_id = {safe_id!r}\n"
        "_job_dir = os.path.join(_root, _job_id)\n"
        "os.makedirs(_job_dir, exist_ok=True)\n"
        "_script = os.path.join(_job_dir, 'script.py')\n"
        "_spec = os.path.join(_job_dir, 'job_spec.json')\n"
        "_runner = os.path.join(_job_dir, 'runner.py')\n"
        "_meta = os.path.join(_job_dir, 'meta.json')\n"
        f"{script_write}"
        f"open(_spec, 'wb').write(base64.b64decode({b64_spec!r}))\n"
        f"open(_runner, 'wb').write(base64.b64decode({b64_runner!r}))\n"
        "_p = subprocess.Popen(\n"
        "    [sys.executable, '-u', _runner, _job_dir],\n"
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
    if meta.get("status") in ("running", "running_post"):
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
    """Read detached job status, live telemetry, and optional log tail via Jupyter REST."""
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


MAX_LIST_TAIL_LINES = 50


def list_jobs(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    stale_threshold_s: float = STALE_HEARTBEAT_THRESHOLD_S,
    tail_lines: int = 0,
    tail_bytes: int = 4096,
) -> dict[str, Any]:
    """List all detached jobs on a runtime via Jupyter Contents + Files APIs (non-blocking)."""
    conn = client.get_connection_info(runtime_name)
    try:
        listing = jupyter.list_remote_dir(client, runtime_name, JOBS_ROOT)
    except FileNotFoundError:
        return {"ok": True, "jobs": []}

    clamped_lines = max(0, min(MAX_LIST_TAIL_LINES, int(tail_lines)))
    clamped_bytes = max(256, min(jupyter.MAX_TAIL_BYTES, int(tail_bytes))) if clamped_lines else 0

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
            if clamped_lines > 0:
                log_path = f"{JOBS_ROOT}/{name}/output.log"
                try:
                    tail = jupyter.tail_remote_file(
                        client,
                        runtime_name,
                        log_path,
                        tail_bytes=clamped_bytes,
                        conn=conn,
                    )
                    raw_lines = [ln for ln in tail["text"].splitlines() if ln.strip()]
                    meta["log_bytes"] = tail["total_bytes"]
                    meta["log_tail_lines"] = raw_lines[-clamped_lines:]
                except FileNotFoundError:
                    meta["log_bytes"] = 0
                    meta["log_tail_lines"] = []
            jobs_out.append(meta)
        except Exception:
            jobs_out.append({"job_id": name, "status": "unknown"})

    jobs_out.sort(key=lambda item: float(item.get("started_at") or 0.0), reverse=True)
    return {"ok": True, "jobs": jobs_out}
