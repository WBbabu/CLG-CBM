"""Single-device tensor boundaries, reproducibility and resource accounting for Stage I."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from time import process_time

import numpy as np
import torch

from utils import cer_proxy_io as io
from utils.cer_resources import PhaseResources


_ACTIVE = ContextVar("proxy_meters", default=())


def _identity():
    """Driver ordinal 0 respects CUDA_VISIBLE_DEVICES, including a reordered mask."""
    prop = torch.cuda.get_device_properties(0)
    uuid = getattr(prop, "uuid", None)
    if uuid is None:  # torch 1.13 does not always expose UUID in device properties.
        import ctypes as ct
        driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        device = ct.c_int()
        raw = (ct.c_ubyte * 16)()
        if driver.cuDeviceGet(ct.byref(device), 0) or driver.cuDeviceGetUuid(ct.byref(raw), device):
            raise RuntimeError("could not verify CUDA driver device UUID")
        uuid = bytes(raw).hex()
    return dict(name=prop.name, capability=[prop.major, prop.minor], uuid=str(uuid),
                visible=os.environ.get("CUDA_VISIBLE_DEVICES"))


def runtime(plan, device, chunk):
    """CPU tensors are explicit synthetic correctness tests only."""
    device = str(device)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    if device not in ("cuda:0", "cpu") or (device == "cpu" and not plan.startswith("synthetic")):
        raise ValueError("real runs require exactly one visible GPU and logical cuda:0")
    if device == "cuda:0":
        # torch 1.13 parses numeric ordinals for its cached device count.
        # A malformed list can otherwise appear to expose just one usable GPU.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and not (visible.isascii() and visible.isdecimal()):
            raise RuntimeError("use one numeric CUDA_VISIBLE_DEVICES index before starting Python")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("expose exactly one CUDA GPU per process, e.g. CUDA_VISIBLE_DEVICES=2")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        gpu = _identity()
    else:
        gpu = None
    return dict(engine="torch-v2", device=device, chunk=chunk, arch=gpu, torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG") if gpu else None,
                precision="native CLIP -> fp32 -> fp64; fp64 fit/risk/eval; P5 fp32 roundtrip",
                tf32=False)


def common_protocol(p):
    """Keep numeric policy and architecture, exclude only per-worker placement and names."""
    shared = {k: v for k, v in p.items() if k not in ("tasks", "plan", "run_name")}
    if "runtime" in p and p["runtime"]["arch"] is not None:
        arch = {k: v for k, v in p["runtime"]["arch"].items() if k not in ("visible", "uuid")}
        shared["runtime"] = dict(p["runtime"], arch=arch)
    return shared


def _count(direction, t):
    for timer in _ACTIVE.get():
        timer.bytes[direction] += t.numel()*t.element_size()
        timer.counts[direction] += 1


def tensor(data, device, dtype=torch.float64):
    if not torch.is_tensor(data):
        data = torch.as_tensor(data)
    if data.device.type == "cpu" and torch.device(device).type == "cuda":
        _count("h2d", data)
    if data.is_cuda and torch.device(device).type != "cuda":
        raise ValueError("no implicit GPU to CPU fallback")
    return data.to(device=device, dtype=dtype, non_blocking=data.is_pinned() if not data.is_cuda else False)


def host(t):
    if not torch.is_tensor(t):
        return np.asarray(t)
    if t.is_cuda:
        _count("d2h", t)
    return t.detach().cpu().numpy()


def fingerprint(*fields):
    return io.fingerprint(*(host(a) for a in fields))


def affine(model):
    return torch.nn.functional.pad(model["W"] @ model["U"], (0,1))


def load_model(folder, name, device):
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ValueError("invalid model ID")
    raw = io.arrays(folder/"models"/(name+".npz"), ("U","W","active"))
    if any(raw[key].dtype != np.float64 for key in ("U","W")):
        raise ValueError("expected FP64 CBM")
    u, w = (tensor(raw[key], device) for key in ("U","W"))
    ids = raw["active"]
    if (u.ndim != 2 or w.ndim != 2 or w.shape[1] != len(u) or ids.shape != (len(u),)
            or ids.dtype.kind not in "iu" or (ids < 0).any() or len(set(ids)) != len(ids)
            or not bool(torch.isfinite(w).all() & ((u.norm(dim=1)-1).abs() <= 1e-9).all())):
        raise ValueError("invalid named CBM")
    return dict(U=u, W=w, active=ids)


def load_view(folder, name, device):
    from utils.cer_proxy_archive import VIEW_KEYS
    from utils.cer_proxy_gmpa import VIEW_KEYS as P5_KEYS
    keys = P5_KEYS if name == "P5" else VIEW_KEYS[name]
    raw = io.arrays(folder/"views"/(name+".npz"), keys)
    view = {}
    for field, value in raw.items():
        integer = field in ("owners", "labels", "hard", "fit_seed", "attempt", "iterations")
        if value.dtype != (np.int64 if integer else np.float64):
            raise ValueError(f"invalid dtype for {name}.{field}")
        view[field] = tensor(value, device, torch.long if integer else torch.float64)
    if name == "P5":
        from utils.cer_proxy_torch_gmpa import validate_view
        validate_view(view)
    else:
        from utils.cer_proxy_torch_risk import validate_view
        validate_view(name, view)
    return view


class Meter(PhaseResources):
    """Wall, host process CPU time and stream intervals, without per-op synchronizations."""
    def __enter__(self):
        self.bytes = dict(h2d=0, d2h=0)
        self.counts = dict(h2d=0, d2h=0)
        self.events = []
        self.subpeak = [0, 0]
        self.cpu_start = process_time()
        if self.cuda:
            for other in _ACTIVE.get():
                other.update_peak()
        super().__enter__()
        self.start_event = self.event()
        self.token_stack = _ACTIVE.set(_ACTIVE.get()+(self,))
        return self

    def update_peak(self):
        if self.cuda:
            self.subpeak[0] = max(self.subpeak[0], self.api.max_memory_allocated(self.device))
            self.subpeak[1] = max(self.subpeak[1], self.api.max_memory_reserved(self.device))

    def event(self):
        if self.cuda:
            point = torch.cuda.Event(enable_timing=True)
            point.record()
            return point

    def __exit__(self, *exc):
        self.end_event = self.event()
        _ACTIVE.reset(self.token_stack)
        super().__exit__(*exc)
        self.cpu = process_time()-self.cpu_start
        self.update_peak()

    def report(self):
        info = super().report()
        parts = {}
        for label, a, b in self.events:
            parts[label] = parts.get(label, 0.) + a.elapsed_time(b)/1000
        info.update(cpu_process_s=self.cpu, transfer_bytes=self.bytes, transfer_ops=self.counts,
                    cuda_intervals_s=parts,
                    cuda_stream_s=self.start_event.elapsed_time(self.end_event)/1000 if self.cuda else None,
                    timing="Stream intervals include launch gaps. CPU process seconds overlap wall time. "
                           "Transfers count explicit tensor payloads, excluding scalar checks, "
                           "driver-managed copies and model loading.")
        if self.cuda:
            info.update(cuda_peak_allocated_bytes=self.subpeak[0], cuda_peak_reserved_bytes=self.subpeak[1])
        return info


@contextmanager
def region(name):
    timers = _ACTIVE.get()
    if not timers or not timers[-1].cuda:
        yield
        return
    start = timers[-1].event()
    yield
    end = timers[-1].event()
    for timer in timers:
        timer.events.append((name, start, end))
