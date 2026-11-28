"""Benchmark the offline GGUF inference backend."""
import os
import time


def process_memory():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    else:
        try:
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = int(value if os.uname().sysname == "Darwin" else value * 1024)
            return None, peak
        except (ImportError, AttributeError, OSError):
            pass
    return None, None


def benchmark_local_model(model, prompt="Explain what a CPU does.", tokens=64, warmup=8):
    if tokens < 1 or warmup < 0:
        raise ValueError("tokens must be positive and warmup cannot be negative.")
    messages = [{"role": "user", "content": prompt}]
    if warmup:
        model.create_chat_completion(messages=messages, max_tokens=warmup, temperature=0.0)
    before, peak_before = process_memory()
    started = time.perf_counter()
    result = model.create_chat_completion(messages=messages, max_tokens=tokens,
        temperature=0.0, top_p=1.0, repeat_penalty=1.0)
    elapsed = time.perf_counter() - started
    after, peak_after = process_memory()
    usage = result.get("usage", {})
    generated = int(usage.get("completion_tokens", tokens))
    return {"generated_tokens": generated, "elapsed_seconds": elapsed,
        "tokens_per_second": generated / elapsed if elapsed else 0.0,
        "rss_before_bytes": before, "rss_after_bytes": after,
        "peak_rss_bytes": peak_after if peak_after is not None else peak_before,
        "answer": result["choices"][0]["message"]["content"].strip()}
