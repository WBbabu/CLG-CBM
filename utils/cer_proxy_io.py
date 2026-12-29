"""Write-once, stage-level persistence for the training-split proxy study."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import platform

import numpy as np

from utils.cer_four_io import digest, save
from utils.cer_snapshot import read


ARMS = ("P1", "P2", "P3", "P4", "Q", "D", "P5")
PLANS = ("synthetic", "synthetic-long", "synthetic-short",
         "long1993", "long1994", "long1995", "short1993")


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def implementation():
    import scipy
    import sklearn

    base = Path(__file__).resolve().parents[1]
    files = [base / f for f in ("run_cer_proxy.py", "audit_cer_proxy.py", "models/cer_joint_train.py",
                                "models/cer_e0.py", "utils/cer_stream.py", "utils/cer_metrics.py",
                                "utils/cer_statistics.py", "utils/cer_four_io.py", "utils/cer_snapshot.py")]
    files += sorted((base / "utils").glob("cer_proxy_*.py"))
    files += [base/"models"/"cer_proxy_torch_train.py", base/"utils"/"cer_resources.py"]
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__,
                files={f.name: digest(f) for f in files})


def arrays(path, keys):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(keys) or len(f.files) != len(keys):
            raise ValueError(f"field whitelist violation: {path}")
        return {key: f[key] for key in keys}


def load_view(folder, name):
    from utils import cer_proxy_archive as archive
    from utils import cer_proxy_gmpa as gmpa
    path = folder / "views" / (name + ".npz")
    if name == "P5":
        view = arrays(path, gmpa.VIEW_KEYS)
        gmpa.validate_view(view)
    else:
        view = arrays(path, archive.VIEW_KEYS[name])
        archive.validate_view(name, view)
    return view


def load_model(folder, key):
    if not key or not all(c.isalnum() or c in "-_" for c in key):
        raise ValueError("invalid point ID")
    data = arrays(folder / "models" / (key + ".npz"), ("U", "W", "active"))
    U, W, ids = data["U"], data["W"], data["active"]
    if (U.ndim != 2 or W.ndim != 2 or W.shape[1] != len(U) or ids.shape != (len(U),)
            or ids.dtype.kind not in "iu" or (ids < 0).any() or len(set(ids)) != len(ids)
            or not np.isfinite(W).all() or not np.allclose(np.linalg.norm(U, axis=1), 1, atol=1e-9)):
        raise ValueError("invalid named CBM")
    return data


def affine(model):
    """Only for historical risk queries. Predictions must go through the CBL."""
    return np.column_stack((model["W"] @ model["U"], np.zeros(len(model["W"]))))


@contextmanager
def publish(folder):
    """An interrupted unit is invisible. Restart from the last complete stage."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=folder.parent) as work:
        staging = Path(work) / "unit"
        staging.mkdir()
        yield staging
        if folder.exists():
            raise FileExistsError(folder)
        staging.rename(folder)


def _inventory(folder):
    files = {}
    for f in folder.rglob("*"):
        if f.is_symlink():
            raise ValueError("link inside a sealed artifact")
        if f.is_file() and f != folder / "manifest.json":
            files[f.relative_to(folder).as_posix()] = digest(f)
    return files


def commit_unit(folder, parent, label):
    save(folder / "manifest.json", dict(parent=parent, label=label, files=_inventory(folder)))


def verify_unit(folder, parent, label):
    path = folder / "manifest.json"
    if (folder.is_symlink() or not path.is_file()
            or read(path) != dict(parent=parent, label=label, files=_inventory(folder))):
        raise ValueError(f"invalid sealed unit {label}")
    return digest(path)


def states(root, protocol, complete=True):
    link = digest(root / "protocol.json")
    tasks = protocol["tasks"]
    stages = []
    prefix = []
    for t, classes in enumerate(tasks):
        prefix += classes
        folder = root / f"T{t}"
        if not folder.exists():
            if complete or any((root / f"T{u}").exists() for u in range(t+1, len(tasks))):
                raise ValueError("missing or non-contiguous stage")
            break
        link = verify_unit(folder, link, folder.name)
        meta = read(folder / "trace.json")
        if meta["classes"] != prefix or meta["stage"] != t:
            raise ValueError("stage prefix mismatch")
        stages.append(folder)
    return stages, link


def protocol_at(root, *, bind=True):
    from utils.cer_proxy_stream import split_t0
    p = read(root / "protocol.json")
    if (p["implementation"] != implementation() or p["plan"] not in PLANS
            or p["tasks"] != [list(x) for x in split_t0(p["plan"])] or p["version"] not in (1, 2)
            or p["seed"] != 1993 or p["times"] != [5,15,25,90] or p["epochs"] != [30,60]
            or p["trial"] != [5,20] or p["slots"] != 2 or p["probes_per_slot"] != 4
            or p["l1_hash"] != digest(root / "l1-scale.json")):
        raise ValueError("code, dependencies or plan differ from prepared protocol")
    if p["version"] == 1:
        if not p["plan"].startswith("synthetic") or "runtime" in p:
            raise ValueError("NumPy reference is restricted to synthetic tests")
    else:
        from utils.cer_proxy_device import runtime
        spec = p["runtime"]
        if not p["plan"].startswith("synthetic") and spec["device"] != "cuda:0":
            raise ValueError("CUDA required for real studies")
        if bind and spec != runtime(p["plan"], spec["device"], spec["chunk"]):
            raise ValueError("device, precision or implementation differs from preparation")
    return p


def lock_record(root, protocol):
    stages, link = states(root, protocol)
    scores = {}
    for folder in stages[1:]:
        score = root / ("scores-" + folder.name)
        scores[folder.name] = verify_unit(score, link, score.name)
        expected = {"manifest.json", "decisions.json", *(a + ".json" for a in ARMS)}
        if protocol["version"] == 2:
            expected.add("resources.json")
        if {f.name for f in score.iterdir()} != expected:
            raise ValueError("incomplete or extra proxy scores")
    return dict(protocol=digest(root / "protocol.json"), trace=link, scores=scores)


def publish_lock(root, record):
    """Expose only the complete record, without replacing a concurrent seal."""
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "locked.json"
        save(path, record)
        target = root / "locked.json"
        if os.name == "nt":
            path.rename(target)  # Windows refuses to rename over an existing lock.
        else:
            os.link(path, target)  # POSIX rename would replace it.


def verify_lock(root, *, bind=True):
    protocol = protocol_at(root, bind=bind)
    if not (root / "locked.json").is_file() or read(root / "locked.json") != lock_record(root, protocol):
        raise ValueError("incomplete or changed study lock")
    return protocol


def source_args(parser):
    for name in ("data-root", "concept-dir", "checkpoint"):
        parser.add_argument("--" + name, type=Path)


def execution(root, requested):
    p = protocol_at(root)
    if p["version"] != 2:
        raise ValueError("reference fixtures cannot be resumed by the tensor CLI")
    device = p["runtime"]["device"]
    if requested is not None and requested != device:
        raise ValueError("CLI device differs from prepared device")
    return p


def audit_barrier(root, protocol):
    """Verify all real siblings without rebinding them to this worker's GPU."""
    if protocol["plan"].startswith("synthetic"):
        return
    from utils.cer_proxy_device import common_protocol
    from utils.cer_proxy_stream import REAL_PLANS
    if root.name != protocol["plan"]:
        raise ValueError("use one series directory with a subdirectory per real plan")
    for name in REAL_PLANS:
        sibling = verify_lock(root.parent/name, bind=False)
        if sibling["plan"] != name or common_protocol(sibling) != common_protocol(protocol):
            raise ValueError("all four matching real trajectories must be sealed before audit")


def open_source(args, protocol):
    from utils.cer_proxy_stream import make_source

    if protocol["checkpoint"] != (digest(args.checkpoint) if args.checkpoint else None):
        raise ValueError("checkpoint differs from prepared protocol")
    return make_source(protocol["plan"], data_root=args.data_root, concept_dir=args.concept_dir,
                       checkpoint=args.checkpoint, device=protocol["runtime"]["device"], tensors=True)
