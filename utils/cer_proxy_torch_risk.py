"""FP64 device-side historical statistics and batched scoring of blind probes."""
from math import log

import torch

from utils import cer_proxy_device as dev
from utils.cer_proxy_archive import VIEW_KEYS
from utils.cer_snapshot import read


BRANCHES = ("lower", "upper", "boundary", "interior")


def validate_view(name, view):
    """Validate the exact information boundary before any numerical access."""
    if name not in VIEW_KEYS or set(view) != VIEW_KEYS[name]:
        raise ValueError(f"unexpected fields for {name}")
    labels = view["labels"]
    if not torch.is_tensor(labels) or labels.ndim != 1 or not len(labels):
        raise ValueError("empty birth cohort")
    checks = []
    for key, value in view.items():
        dtype = torch.long if key in ("labels", "owners") else torch.float64
        if not torch.is_tensor(value) or value.dtype != dtype or value.device != labels.device:
            raise ValueError(f"invalid {name}.{key}")
        checks.append(value.isfinite().all())
    checks.extend([labels[0] >= 0, (labels.diff() == 1).all()])
    if name == "REF":
        star = view["Astar"]
        if star.ndim != 2 or len(star) < 2 or star.shape[1] < 2:
            raise ValueError("invalid audit anchor")
        checks.extend([labels[-1] == len(star)-2, (star[-1] == 0).all(),
                       (star[:-1].mean(0).abs() <= 1e-10).all()])
    else:
        n = len(labels)
        means = view["means" if name == "P1" else "centres"]
        if name != "P1":
            w, owner = view["masses"], view["owners"]
            if w.ndim != 1 or owner.shape != w.shape:
                raise ValueError("invalid soft group shape")
            assignment = labels[:, None] == owner
            checks.extend([(w > 0).all(), (owner.diff() >= 0).all(), assignment.any(0).all(),
                           (assignment.sum(1) <= 2).all(),
                           ((assignment.double() @ w - 1/n).abs() <= 1e-13+1e-12/n).all()])
            n = len(w)
        if means.ndim != 2 or len(means) != n or not means.shape[1]:
            raise ValueError("invalid mean shape")
        checks.append((means.norm(dim=1) <= 1+1e-6).all())
        d = means.shape[1]
        if "V" in view:
            v = view["V"]
            if v.shape != (d, d):
                raise ValueError("invalid second moment shape")
            checks.extend([(v == v.T).all(), (v.diagonal() >= -1e-12).all()])
        if "beta" in view:
            c = view["correction"]
            if c.ndim != 2 or c.shape[1] != d+1 or view["beta"].ndim:
                raise ValueError("invalid tangent shape")
            checks.append(labels[-1] == len(c)-1)
        if "delta" in view:
            if view["delta"].ndim:
                raise ValueError("invalid Jensen gap")
            checks.append(view["delta"] >= 0)
    if not bool(torch.stack(checks).all()):
        raise ValueError(f"inconsistent {name} archive")


def _groups(x, labels, members, counts, prob):
    # [cohort class, easy/hard, sample]. No floating-point scatter atomics.
    parts = members[:, None, :] * torch.stack((prob, 1-prob))
    peak = parts.amax(-1, keepdim=True)
    relative = parts / torch.where(peak > 0, peak, 1.)
    merge = (relative.sum(-1).square() < 10 * relative.square().sum(-1)).any(1)
    single = torch.stack((members, torch.zeros_like(members)), dim=1)
    parts = torch.where(merge[:, None, None], single, parts)
    mass = parts.sum(-1)
    valid = mass > 0
    centres = (parts[valid] / mass[valid][:, None]) @ x
    return dict(labels=labels, centres=centres, owners=labels[:, None].expand_as(valid)[valid],
                masses=(mass / (counts[:, None]*len(labels)))[valid])


def _response(A, x, w):
    logits = x @ A[:, :-1].T + A[:, -1]
    logp = logits.log_softmax(1)
    weighted = logp.exp().T * w
    return (w @ (logits[:, 0] - logp[:, 0]),
            torch.cat((weighted @ x, weighted.sum(1, keepdim=True)), dim=1))


def archive_birth(x, y, A):
    if (x.ndim != 2 or not x.numel() or y.shape != (len(x),) or y.dtype != torch.long
            or A.ndim != 2 or A.shape[1] != x.shape[1]+1 or x.dtype != torch.float64
            or A.dtype != x.dtype or x.device != y.device or x.device != A.device):
        raise ValueError("invalid birth data")
    labels, ix, counts = torch.unique(y, sorted=True, return_inverse=True, return_counts=True)
    expected = torch.arange(len(A)-len(labels), len(A), device=x.device)
    if (len(A) < len(labels) or not bool((labels == expected).all() & A.isfinite().all()
                                        & ((x.norm(dim=1)-1).abs() <= 1.001e-6).all())):
        raise ValueError("expected unit features for a contiguous new cohort")
    counts = counts.double()
    members = (labels[:, None] == y).double()
    means = (members @ x) / counts[:, None]
    w = (counts[ix]*len(labels)).reciprocal()
    second = (x.T * w) @ x
    real = A - A.mean(0)
    logp = (x @ real[:, :-1].T + real[:, -1]).log_softmax(1)
    groups = _groups(x, labels, members, counts, logp.gather(1, y[:, None]).squeeze(1).exp())
    mu, pi = groups["centres"], groups["masses"]
    v = second - (mu.T * pi) @ mu
    v = (v + v.T) / 2
    star = torch.cat((real, real.new_zeros((1, A.shape[1]))))
    direct, g = _response(star, x, w)
    central, gj = _response(star, mu, pi)
    gap = direct - central
    if bool(gap < -1e-12*direct.abs().clamp_min(1)):
        raise ArithmeticError("negative empirical Jensen gap")
    delta = gap.clamp_min(0)
    correction = (g - gj)[:-1]
    tangent = dict(groups, correction=correction, beta=delta - (correction*real).sum())
    views = dict(P1=dict(labels=labels, means=means), P2=groups, P3=tangent,
                 P4=dict(tangent, V=v), Q=dict(groups, V=v), D=dict(groups, V=v, delta=delta),
                 REF=dict(labels=labels, Astar=star))
    for name, fields in views.items():
        validate_view(name, fields)
    return {name: {k: v.clone() for k, v in fields.items()} for name, fields in views.items()}


def expand_anchor(star, K):
    m = K - len(star) + 1
    if m <= 0 or star.ndim != 2 or bool(star[-1].any()):
        raise ValueError("expected a virtual row and later classes")
    extra = star.new_zeros((m, star.shape[1]))
    extra[:, -1] = -log(m)
    return torch.cat((star[:-1], extra))


def expand_correction(view, K):
    c = view["correction"]
    m = K - len(c)
    if m <= 0:
        raise ValueError("no later classes for slope expansion")
    virtual = -c.sum(0)
    return torch.cat((c, (virtual/m).expand(m, -1))), view["beta"] + log(m)*virtual[-1]


def _ce(A, x, y, w, gradient):
    logits = x @ A[:, :, :-1].transpose(1, 2) + A[:, None, :, -1]
    lp = logits.log_softmax(-1)
    idx = y[None, :, None].expand(len(A), -1, 1)
    value = -(lp.gather(-1, idx).squeeze(-1) * w).sum(1)
    if not gradient:
        return value, None
    truth = torch.arange(A.shape[1], device=A.device) == y[:, None]
    error = (lp.exp() - truth.double()) * w[:, None]
    gradient = torch.cat((error.transpose(1, 2) @ x, error.sum(1).unsqueeze(-1)), -1)
    return value, gradient


def batch_risk(A, name, view, gradient=True):
    """A is [probe, class, affine dimension]. Inputs validated on load, per arm."""
    if A.ndim != 3 or not A.numel() or A.dtype != torch.float64:
        raise ValueError("expected an FP64 batch of affine classifiers")
    if name == "P5":
        if not isinstance(view, tuple) or len(view) != 2:
            raise ValueError("expected a fixed pseudo-feature draw")
        x, y = view
        if (x.ndim != 2 or not len(x) or x.shape[1]+1 != A.shape[2]
                or x.dtype != A.dtype or y.shape != (len(x),) or y.dtype != torch.long):
            raise ValueError("invalid fixed pseudo-feature draw")
        value, grad = _ce(A, x, y, x.new_full((len(x),), 1/len(x)), gradient)
        return value, grad, {}
    if name not in VIEW_KEYS or name == "REF" or set(view) != VIEW_KEYS[name]:
        raise ValueError("unexpected view for a blind estimator")
    if name == "P1":
        x, y = view["means"], view["labels"]
        w = x.new_full((len(x),), 1/len(x))
    else:
        x, y, w = view["centres"], view["owners"], view["masses"]
    j, grad = _ce(A, x, y, w, gradient)
    meta = {"j": j}
    if name in ("P1", "P2"):
        return j, grad, meta
    if name in ("P3", "P4"):
        correction, beta = expand_correction(view, A.shape[1])
        line = beta + (A*correction).sum((1,2))
        meta["l"] = line
        if name == "P3":
            return j + line, grad + correction if gradient else None, meta
    centred = A[:, :, :-1] - A[:, :, :-1].mean(1, keepdim=True)
    product = centred @ view["V"]
    trace = (centred*product).sum((1,2))
    if bool((trace < -1e-12 * centred.square().sum((1,2)).clamp_min(1)).any()):
        raise ArithmeticError("negative within-group quadratic")
    h = trace.clamp_min(0) / 4
    meta["h"] = h
    if gradient:
        dh = torch.cat((product/2, A.new_zeros((*A.shape[:2], 1))), dim=2)
    if name == "Q":
        scale = 2 / A.shape[1]
        return j + h*scale, grad + dh*scale if gradient else None, meta
    if name == "D":
        line = view["delta"].expand_as(j)
        meta["delta"] = line
    lower, upper = line < 0, line > h
    edge = (line == 0) | (line == h)
    codes = torch.full_like(line, 3, dtype=torch.long)
    meta["branch"] = codes.masked_fill_(edge, 2).masked_fill_(upper, 1).masked_fill_(lower, 0)
    if gradient:
        # At a single kink take the inner derivative. When both bounds coincide use J.
        grad = grad + dh*upper[:, None, None]
        if name == "P4":
            inner = ~lower & ~upper & (h != 0)
            grad = grad + correction*inner[:, None, None]
    return j + torch.minimum(line.clamp_min(0), h), grad, meta


def risk_and_grad(A, name, view):
    validate_view(name, view)
    if (name == "REF" or A.ndim != 2 or A.dtype != torch.float64 or not bool(A.isfinite().all())
            or A.shape[1] != view["means" if name == "P1" else "centres"].shape[1]+1
            or len(A) <= int(view["labels"][-1])+1):
        raise ValueError("invalid expanded classifier")
    value, grad, meta = batch_risk(A[None], name, view)
    return value[0], grad[0], {k: BRANCHES[int(v[0])] if k == "branch" else v[0]
                               for k, v in meta.items()}


def load_heads(current, device):
    points = [s["point"] for s in read(current/"trace.json")["probes"]]
    if not points or len(set(points)) != len(points):
        raise ValueError("missing or duplicate probe ID")
    return points, torch.stack([dev.affine(dev.load_model(current, pt, device)) for pt in points])


def score_arm(stages, name, device, chunk, heads=None):
    """Load one information type. Transfer just the resulting table for JSON."""
    if name not in ("P1","P2","P3","P4","D","Q","P5") or chunk < 1 or len(stages) < 2:
        raise ValueError("invalid scoring request")
    points, A = load_heads(stages[-1], device) if heads is None else heads
    results = {pt: [] for pt in points}
    for birth in stages[:-1]:
        view = dev.load_view(birth, name, device)
        if int(view["labels"][-1])+1 >= A.shape[1]:
            raise ValueError("no expansion for this birth")
        if name == "P5":
            from utils.cer_proxy_torch_gmpa import sample_fixed
            view = sample_fixed(view, len(stages)-1, 1993, 400, chunk=chunk)
        columns = []
        for sub in A.split(chunk):
            value, _, details = batch_risk(sub, name, view, gradient=False)
            details["value"] = value
            columns.append(torch.stack([v.double() for v in details.values()], 1))
        table = torch.cat(columns)
        if not bool(table.isfinite().all()):
            raise ArithmeticError("non-finite proxy risk")
        for pt, row in zip(points, dev.host(table).tolist(), strict=True):
            results[pt].append({k: BRANCHES[int(v)] if k == "branch" else v
                                for k, v in zip(details, row)})
    return results
