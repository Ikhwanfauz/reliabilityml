import json
import ctypes
import os
from pathlib import Path
import sys

import pytest

from reliabilityml.evaluation_supervisor import (
    THREAD_ENV, bounded_environment, supervise,
)


ROOT = Path(__file__).resolve().parents[1]
windows_only = pytest.mark.skipif(os.name != "nt", reason="Verified Windows Job Object implementation")


@pytest.mark.parametrize("timeout", [0, -1, 601, float("nan"), float("inf")])
def test_invalid_timeout_fails_before_spawn(tmp_path, timeout):
    with pytest.raises(ValueError):
        supervise([sys.executable], cwd=tmp_path, environment={}, timeout=timeout)


@pytest.mark.parametrize("threads", [0, 5, -1, True, 1.5])
def test_invalid_thread_limit_fails_before_spawn(tmp_path, threads):
    with pytest.raises(ValueError):
        bounded_environment(ROOT, tmp_path, threads)
    with pytest.raises(ValueError):
        supervise([sys.executable], cwd=tmp_path, environment={}, threads=threads)


@windows_only
def test_real_job_affinity_thread_limits_and_peak_memory(tmp_path):
    code = """
import json, os
from pathlib import Path
from reliabilityml.evaluation_supervisor import THREAD_ENV, process_affinity
allocation = bytearray(16 * 1024 * 1024)
Path('result.json').write_text(json.dumps({'affinity': process_affinity(), 'env': {key: os.environ[key] for key in THREAD_ENV}}))
"""
    result = supervise([sys.executable, "-B", "-c", code], cwd=tmp_path,
                       environment=bounded_environment(ROOT, tmp_path), timeout=15)
    observed = json.loads((tmp_path / "result.json").read_text())
    assert result["exit_code"] == 0 and not result["timed_out"]
    assert 1 <= observed["affinity"].bit_count() <= 4
    assert observed["affinity"] == result["affinity_mask"]
    assert set(observed["env"]) == set(THREAD_ENV)
    assert set(observed["env"].values()) == {"4"}
    assert result["peak_job_commit_bytes"] >= 16 * 1024 * 1024
    assert result["memory_enforcement"] == "monitoring-only"
    assert result["active_processes_after_cleanup"] == 0


@windows_only
@pytest.mark.parametrize("parent_exits", [False, True])
def test_real_descendant_cleanup_on_timeout_and_parent_exit(tmp_path, parent_exits):
    # The descendant writes a readiness marker before its parent can exit.
    # Parent and child otherwise sleep; no allocation pressure or expensive work.
    child = "import os,time; from pathlib import Path; Path('child.pid').write_text(str(os.getpid())); time.sleep(60)"
    code = f"""
import subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, '-B', '-c', {child!r}])
while not Path('child.pid').exists(): time.sleep(0.01)
if not {parent_exits!r}: time.sleep(60)
"""
    result = supervise([sys.executable, "-B", "-c", code], cwd=tmp_path,
                       environment=bounded_environment(ROOT, tmp_path), timeout=2)
    assert (tmp_path / "child.pid").exists()
    assert result["timed_out"] is (not parent_exits)
    # Windows may also create a console host helper inside the job.
    assert result["total_job_processes"] >= 2
    assert result["active_processes_after_cleanup"] == 0
    assert result["wall_seconds"] < 7


@windows_only
def test_worker_failure_is_reported_and_job_cleaned(tmp_path):
    result = supervise([sys.executable, "-B", "-c", "raise SystemExit(7)"],
                       cwd=tmp_path, environment=bounded_environment(ROOT, tmp_path), timeout=10)
    assert result["exit_code"] == 7
    assert not result["timed_out"]
    assert result["active_processes_after_cleanup"] == 0


@windows_only
def test_failed_job_assignment_never_executes_worker(tmp_path, monkeypatch):
    from reliabilityml import evaluation_supervisor as module
    original = module.windows_api()
    class RejectedJob:
        def __getattr__(self, name):
            return getattr(original, name)
        def AssignProcessToJobObject(self, *args):
            ctypes.set_last_error(5)
            return False
    monkeypatch.setattr(module, "windows_api", lambda: RejectedJob())
    code = "from pathlib import Path; Path('escaped.txt').write_text('must not execute')"
    with pytest.raises(OSError):
        supervise([sys.executable, "-B", "-c", code], cwd=tmp_path,
                  environment=bounded_environment(ROOT, tmp_path), timeout=10)
    assert not (tmp_path / "escaped.txt").exists()
