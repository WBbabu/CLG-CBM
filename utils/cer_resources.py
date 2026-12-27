"""P1A wall clocks, process RSS and PyTorch allocator peaks (bytes)."""
import os
import sys
import threading
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter

_ACTIVE = ContextVar("cer_phase", default=None)


def _rss():
    """Current resident bytes and process high-water mark, not Python heap size."""
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as win

        class Counters(ct.Structure):
            _fields_ = [("cb", win.DWORD), ("faults", win.DWORD),
                        ("peak", ct.c_size_t), ("current", ct.c_size_t),
                        ("rest", ct.c_size_t * 6)]

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = win.HANDLE
        get_info = kernel.K32GetProcessMemoryInfo
        get_info.argtypes = (win.HANDLE, ct.POINTER(Counters), win.DWORD)
        info = Counters()
        info.cb = ct.sizeof(info)
        if not get_info(kernel.GetCurrentProcess(), ct.byref(info), info.cb):
            raise ct.WinError(ct.get_last_error())
        return info.current, info.peak
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE"), peak * 1024
    return None, peak if sys.platform == "darwin" else peak * 1024


def measure(label, *, gpu=False, transfer_bytes=0):
    phase = _ACTIVE.get()
    if phase is None or (transfer_bytes and not phase.cuda):
        return nullcontext()
    return phase.measure(label, gpu, transfer_bytes)


class PhaseResources:
    """Top-level intervals include their substeps. CUDA clocks synchronize both ends."""
    def __init__(self, device):
        self.device = str(device)
        self.cuda = self.device.startswith("cuda")
        self.seconds = {}
        self.calls = {}
        self.transfers = {}
        self.stop = threading.Event()
        self.sampled = None

    def _sample(self):
        rss, peak = _rss()
        if rss is not None:
            self.sampled = max(rss, self.sampled or 0)
        return peak

    def _poll(self):
        while not self.stop.wait(.05):
            self._sample()

    def __enter__(self):
        if self.cuda:
            from torch import cuda
            self.api = cuda
            cuda.synchronize(self.device)
            cuda.reset_peak_memory_stats(self.device)
        self._sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        self.token = _ACTIVE.set(self)
        self.start = perf_counter()
        return self

    @contextmanager
    def measure(self, name, gpu, size):
        if gpu and self.cuda:
            self.api.synchronize(self.device)
        start = perf_counter()
        yield
        if gpu and self.cuda:
            self.api.synchronize(self.device)
        self.seconds[name] = self.seconds.get(name, 0.) + perf_counter() - start
        self.calls[name] = self.calls.get(name, 0) + 1
        if size:
            self.transfers[name] = self.transfers.get(name, 0) + int(size)

    def __exit__(self, *exc):
        _ACTIVE.reset(self.token)
        self.stop.set()
        self.thread.join()
        if self.cuda:
            self.api.synchronize(self.device)
        self.wall = perf_counter() - self.start
        self.peak = self._sample()

    def report(self):
        return {"wall_s": self.wall, "inclusive_seconds": self.seconds, "calls": self.calls,
                "transfer_bytes": self.transfers, "cpu_process_peak_rss_bytes": self.peak,
                "cpu_phase_sampled_peak_rss_bytes": self.sampled, "rss_interval_ms": 50,
                "cuda_device": self.device if self.cuda else None,
                "cuda_peak_allocated_bytes": self.api.max_memory_allocated(self.device) if self.cuda else None,
                "cuda_peak_reserved_bytes": self.api.max_memory_reserved(self.device) if self.cuda else None,
                "timing": "Inclusive wall seconds; nested times overlap. CUDA stages synchronize. "
                          "Transfers count explicit tensor payloads, excluding allocator and scalar overhead."}
