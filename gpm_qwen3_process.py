"""Windows process containment for the experimental isolated VLM server."""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from ctypes import wintypes


class _BasicLimit(ctypes.Structure):
    _fields_ = [("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
                ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
                ("max_working_set", ctypes.c_size_t), ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "read_count", "write_count", "other_count", "read_bytes", "write_bytes", "other_bytes")]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("basic", _BasicLimit), ("io", _IoCounters),
                ("process_memory_limit", ctypes.c_size_t), ("job_memory_limit", ctypes.c_size_t),
                ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]


_job_lock = threading.Lock()
_worker_job = None


def _contain_current_process(kernel):
    """Put the dedicated worker in the job *before* it can start children."""
    global _worker_job
    with _job_lock:
        if _worker_job:
            return
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = _ExtendedLimit()
            limits.basic.flags = 0x00002000  # KILL_ON_JOB_CLOSE
            if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            kernel.CloseHandle(job)
            raise
        # The worker is in this job. Closing the handle while it runs would
        # kill the worker itself. Windows closes it automatically at exit.
        _worker_job = job


class ContainedProcess:
    """Own a child that Windows kills when this process loses its job handle.

    Failure to create or assign a job aborts startup. This is intentionally
    Windows-only until equivalent parent-death containment is implemented.
    """

    def __init__(self, args: list[str], **kwargs):
        if os.name != "nt":
            raise RuntimeError("Experimental Qwen3 process containment requires Windows")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self.process = None
        flags = kwargs.get("creationflags", 0)
        if flags & 0x01000000:  # CREATE_BREAKAWAY_FROM_JOB
            raise ValueError("Contained children cannot break away from their job")
        _contain_current_process(kernel)
        kwargs["creationflags"] = flags | subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(args, **kwargs)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()
