"""Windows-only process-tree containment for trusted local evaluation.

This is resource/process isolation, not a security sandbox. No unsafe fallback
is allowed when Job Object assignment or affinity configuration fails.
"""

import ctypes
from ctypes import wintypes as w
import math
import os
from pathlib import Path
import subprocess
import time


MAX_SECONDS = 600
MAX_THREADS = 4
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def bounded_environment(workspace: Path, scratch: Path, threads=4):
    if type(threads) is not int or not 1 <= threads <= MAX_THREADS:
        raise ValueError("Thread limit must be 1..4")
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("RELIABILITYML_", "MLFLOW_"))
    }
    environment.update({name: str(threads) for name in THREAD_ENV})
    environment.update({
        "PYTHONPATH": str(workspace / "src"), "PYTHONDONTWRITEBYTECODE": "1",
        "TEMP": str(scratch), "TMP": str(scratch), "TMPDIR": str(scratch),
        "XDG_CACHE_HOME": str(scratch / "cache"),
        "MPLCONFIGDIR": str(scratch / "cache/mpl"),
        "JOBLIB_TEMP_FOLDER": str(scratch), "MLFLOW_DISABLE_AGENT_HINT": "1",
    })
    return environment


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
        ("flags", w.DWORD), ("min_ws", ctypes.c_size_t),
        ("max_ws", ctypes.c_size_t), ("active_limit", w.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io", ctypes.c_uint64 * 6),
        ("process_memory_limit", ctypes.c_size_t), ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
    ]


class Accounting(ctypes.Structure):
    _fields_ = [
        ("user_time", ctypes.c_int64), ("kernel_time", ctypes.c_int64),
        ("period_user", ctypes.c_int64), ("period_kernel", ctypes.c_int64),
        ("faults", w.DWORD), ("total_processes", w.DWORD),
        ("active_processes", w.DWORD), ("terminated", w.DWORD),
    ]


class Startup(ctypes.Structure):
    _fields_ = [
        ("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR),
        ("title", w.LPWSTR), ("x", w.DWORD), ("y", w.DWORD),
        ("x_size", w.DWORD), ("y_size", w.DWORD), ("x_chars", w.DWORD),
        ("y_chars", w.DWORD), ("fill", w.DWORD), ("flags", w.DWORD),
        ("show", w.WORD), ("reserved_size", w.WORD), ("reserved_bytes", ctypes.c_void_p),
        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE),
    ]


class Process(ctypes.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


def windows_api():
    if os.name != "nt":
        raise RuntimeError("Verified Windows Job Object isolation is required")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": ([ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
        "SetInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
        "QueryInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p], w.BOOL),
        "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
        "TerminateJobObject": ([w.HANDLE, w.UINT], w.BOOL),
        "GetCurrentProcess": ([], w.HANDLE),
        "GetProcessAffinityMask": ([w.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)], w.BOOL),
        "CreateProcessW": ([w.LPCWSTR, w.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, w.BOOL, w.DWORD, ctypes.c_void_p, w.LPCWSTR, ctypes.POINTER(Startup), ctypes.POINTER(Process)], w.BOOL),
        "ResumeThread": ([w.HANDLE], w.DWORD),
        "WaitForSingleObject": ([w.HANDLE, w.DWORD], w.DWORD),
        "GetExitCodeProcess": ([w.HANDLE, ctypes.POINTER(w.DWORD)], w.BOOL),
        "TerminateProcess": ([w.HANDLE, w.UINT], w.BOOL),
        "CloseHandle": ([w.HANDLE], w.BOOL),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(api, name)
        function.argtypes, function.restype = arguments, result
    return api


def checked(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def process_affinity():
    api = windows_api()
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    checked(api.GetProcessAffinityMask(api.GetCurrentProcess(), ctypes.byref(process_mask), ctypes.byref(system_mask)))
    return process_mask.value


def supervise(command, *, cwd, environment, timeout=MAX_SECONDS, threads=MAX_THREADS):
    """Return accounting after forcibly cleaning ALL remaining job members.

    The child starts suspended, is assigned before executing Python, and has
    no inherited handles or visible console. Parent death closes the job and
    kills its children. Cleanup has a separate bounded five-second deadline.
    Peak memory is Windows job committed bytes, not sampled RSS or a cap.
    """
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_SECONDS:
        raise ValueError("Timeout must be positive and at most 600 seconds")
    if type(threads) is not int or not 1 <= threads <= MAX_THREADS:
        raise ValueError("Thread limit must be 1..4")
    api = windows_api()
    job, child = None, Process()
    start = time.monotonic()
    peak = 0
    assigned = False
    try:
        available = process_affinity()
        mask = 0
        for bit in range(ctypes.sizeof(ctypes.c_size_t) * 8):
            if available & (1 << bit) and mask.bit_count() < threads:
                mask |= 1 << bit
        if not mask:
            raise RuntimeError("No usable CPU affinity")
        job = checked(api.CreateJobObjectW(None, None))
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000 | 0x10  # KILL_ON_JOB_CLOSE | AFFINITY
        limits.basic.affinity = mask
        checked(api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        startup = Startup()
        startup.cb = ctypes.sizeof(startup)
        block = ctypes.create_unicode_buffer("\0".join(f"{key}={value}" for key, value in sorted(environment.items(), key=lambda item: item[0].upper())) + "\0\0")
        line = ctypes.create_unicode_buffer(subprocess.list2cmdline([str(part) for part in command]))
        checked(api.CreateProcessW(str(command[0]), line, None, None, False,
                                  0x4 | 0x400 | 0x08000000, block, str(cwd),
                                  ctypes.byref(startup), ctypes.byref(child)))
        checked(api.AssignProcessToJobObject(job, child.process))
        assigned = True
        if api.ResumeThread(child.thread) == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())
        timed_out = False
        while True:
            checked(api.QueryInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None))
            peak = max(peak, limits.peak_job_memory)
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                timed_out = True
                break
            wait = api.WaitForSingleObject(child.process, min(50, max(1, int(remaining * 1000))))
            if wait == 0:
                break
            if wait != 258:
                raise RuntimeError("Worker wait failed")
        exit_code = w.DWORD()
        checked(api.GetExitCodeProcess(child.process, ctypes.byref(exit_code)))
        checked(api.TerminateJobObject(job, 124 if timed_out else 0))
        cleanup_deadline = time.monotonic() + 5
        accounting = Accounting()
        while True:
            checked(api.QueryInformationJobObject(job, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None))
            if accounting.active_processes == 0:
                break
            if time.monotonic() > cleanup_deadline:
                raise RuntimeError("Process-tree cleanup could not be verified")
            time.sleep(0.01)
        checked(api.QueryInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None))
        peak = max(peak, limits.peak_job_memory)
        return {
            "timed_out": timed_out, "exit_code": int(exit_code.value),
            "wall_seconds": time.monotonic() - start, "timeout_seconds": timeout,
            "cpu_thread_limit": threads, "affinity_mask": mask,
            "allowed_logical_cpus": mask.bit_count(),
            "peak_job_commit_bytes": peak, "memory_enforcement": "monitoring-only",
            "total_job_processes": int(accounting.total_processes),
            "active_processes_after_cleanup": int(accounting.active_processes),
            "job_cpu_seconds": (accounting.user_time + accounting.kernel_time) / 10_000_000,
            "isolation": "Windows Job Object; suspended assignment; kill-on-close; no breakaway",
        }
    finally:
        if child.process and not assigned:
            api.TerminateProcess(child.process, 125)
            api.WaitForSingleObject(child.process, 5000)
        if job:
            api.TerminateJobObject(job, 125)
            api.CloseHandle(job)
        if child.thread:
            api.CloseHandle(child.thread)
        if child.process:
            api.CloseHandle(child.process)
