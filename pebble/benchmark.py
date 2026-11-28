"""Process-memory and generation-speed benchmarks for local inference."""
import os
import time

import numpy as np

from .generation import generate
from .tokenizer import BOS, ByteTokenizer


def memory_snapshot():
    """Return current and peak resident memory in bytes where supported."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)

        # Declare the Windows API signatures explicitly. Without argtypes,
        # ctypes may pass the pseudo-handle as a 32-bit integer on 64-bit
        # Windows, causing GetProcessMemoryInfo to fail.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        process = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        )
        if not ok:
            error = ctypes.get_last_error()
            raise OSError(error, "GetProcessMemoryInfo failed")
        return {
            "rss_bytes": int(counters.WorkingSetSize),
            "peak_rss_bytes": int(counters.PeakWorkingSetSize),
            "private_bytes": int(counters.PrivateUsage),
        }

    if os.path.exists("/proc/self/status"):
        values = {}
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, value = line.split(":", 1)
                    values[key] = int(value.strip().split()[0]) * 1024
        return {
            "rss_bytes": values.get("VmRSS", 0),
            "peak_rss_bytes": values.get("VmHWM", 0),
            "private_bytes": None,
        }

    # Portable fallback: resource reports peak RSS, but not current RSS.
    import resource
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if os.uname().sysname == "Darwin":
        peak_bytes = peak
    else:
        peak_bytes = peak * 1024
    return {"rss_bytes": None, "peak_rss_bytes": peak_bytes,
            "private_bytes": None}


def benchmark_generation(model, prompt_ids, max_new_tokens=64,
                         warmup_tokens=2, seed=123):
    """Warm up, time autoregressive generation, and capture process memory."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if warmup_tokens < 0:
        raise ValueError("warmup_tokens must be non-negative")
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")

    if warmup_tokens:
        generate(model, prompt_ids, max_new_tokens=warmup_tokens,
                 temperature=0, valid_utf8=True)

    before = memory_snapshot()
    started = time.perf_counter()
    result = generate(model, prompt_ids, max_new_tokens=max_new_tokens,
                      temperature=0, seed=seed, valid_utf8=True)
    elapsed = time.perf_counter() - started
    after = memory_snapshot()

    generated = len(result) - len(prompt_ids)
    return {
        "generated_tokens": generated,
        "elapsed_seconds": elapsed,
        "tokens_per_second": generated / elapsed if elapsed > 0 else 0.0,
        "rss_before_bytes": before["rss_bytes"],
        "rss_after_bytes": after["rss_bytes"],
        "peak_rss_bytes": after["peak_rss_bytes"],
        "peak_delta_bytes": (
            max(0, after["peak_rss_bytes"] - before["rss_bytes"])
            if before["rss_bytes"] is not None else None
        ),
        "private_bytes": after["private_bytes"],
    }
