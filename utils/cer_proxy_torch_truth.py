"""Post-lock P6 only. Rebuild the empirical tangent and both bounds independently."""
from dataclasses import dataclass
import math

import torch

from utils import cer_proxy_device as dev
from utils import cer_proxy_io as io
from utils.cer_proxy_torch_risk import BRANCHES, batch_risk, load_heads
from utils.cer_snapshot import read


@dataclass
class _Batch:
    features: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor


@dataclass
class _Audit:
    actual: _Batch
    grouped: _Batch
    anchor: torch.Tensor
    value: torch.Tensor
    gradient: torch.Tensor
    delta: torch.Tensor
    slope: torch.Tensor


def _dot(a, b):
    return (a*b).sum((-2, -1))


def _norm(a):
    return _dot(a, a).sqrt()


def _angles(truth, grad):
    def cosine(x, y):
        nx, ny = _norm(x), _norm(y)
        # Tuple encodes an optional numerical value and its validity mask.
        return ((_dot(x, y)/(nx*ny).clamp_min(1e-24)).clamp(-1, 1),
                (nx >= 1e-12) & (ny >= 1e-12))

    c, valid = cosine(truth, grad)
    err, norm = _norm(truth-grad), _norm(truth)
    return dict(cosine=(c, valid), degrees=(c.acos()*(180/math.pi), valid),
                visual_cosine=cosine(truth[:, :, :-1], grad[:, :, :-1]),
                error=err, relative_error=(err/norm.clamp_min(1e-12), norm >= 1e-12),
                norm=_norm(grad))


def _records(tree):
    """Copy one compact table per chunk. No per-sample, per-probe scalar transfers."""
    columns = []

    def layout(item):
        if isinstance(item, dict):
            return {k: layout(v) for k, v in item.items()}
        if isinstance(item, tuple):
            return tuple(layout(v) for v in item)
        columns.append(item.double())
        return len(columns)-1

    def unpack(item, row, key=None):
        if isinstance(item, dict):
            return {k: unpack(v, row, k) for k, v in item.items()}
        if isinstance(item, tuple):
            return row[item[0]] if row[item[1]] else None
        if key in ("branch", "d_branch"):
            return BRANCHES[int(row[item])]
        return row[item]

    indices = layout(tree)
    data = torch.stack(columns, dim=1)
    if not bool(data.isfinite().all()):
        raise ArithmeticError("non-finite P6 diagnostic")
    return [unpack(indices, row) for row in dev.host(data).tolist()]


def _require(checks):
    passed = torch.stack([torch.isclose(x, y, rtol=1e-9, atol=1e-9).all()
                          for x, y in checks.values()])
    if not bool(passed.all()):
        raise ArithmeticError("P6 audit disagreement: " +
                              ", ".join(k for k, ok in zip(checks, dev.host(passed)) if not ok))


def _ce(A, batch):
    # Unlike the estimator, this uses explicit affine rows and logsumexp.
    f, y, w = batch.features, batch.targets, batch.weights
    scores = f @ A.transpose(1,2)
    lp = scores - scores.logsumexp(2, keepdim=True)
    log_y = lp.gather(2, y[None,:,None].expand(len(A), -1, 1)).squeeze(2)
    targets = torch.arange(A.shape[1], device=A.device) == y[:,None]
    grad = (lp.exp()-targets.double()).transpose(1,2) @ (w[:,None]*f)
    energy = ((scores-scores.mean(2,keepdim=True)).square().sum(2)*w).sum(1)
    return -(log_y*w).sum(1), grad, energy


def _group(batch, labels, real):
    scores = batch.features @ real.T
    logp = scores.gather(1, batch.targets[:, None]) - scores.logsumexp(1, keepdim=True)
    p = logp.exp()
    belongs = (batch.targets[:, None] == labels).double()
    groups = torch.stack((p*belongs, (1-p)*belongs), 2)
    maximum = groups.amax(0)
    ratios = groups / torch.where(maximum == 0, 1., maximum)
    collapse = (ratios.sum(0).square() < 10*ratios.square().sum(0)).any(1)
    single = torch.stack((belongs,torch.zeros_like(belongs)),2)
    weight = torch.where(collapse[None,:,None], single, groups)
    relative = torch.where(collapse[None,:,None], single, ratios)
    totals = relative.sum(0)
    present = totals > 0
    features = (relative[:,present].T @ batch.features)/totals[present][:,None]
    owners = labels[:,None].expand_as(present)[present]
    masses = (weight[:,present].T @ batch.weights)
    return _Batch(features, owners, masses)


def prepare_audit(x, y, ref, K):
    if set(ref) != {"labels", "Astar"}:
        raise ValueError("unexpected reference fields")
    star = ref["Astar"]
    if (x.ndim != 2 or not x.numel() or y.shape != (len(x),) or y.dtype != torch.long
            or star.ndim != 2 or star.shape[1] != x.shape[1]+1 or len(star) < 2
            or x.dtype != torch.float64 or star.dtype != x.dtype):
        raise ValueError("invalid audit data")
    k = len(star)-1
    labels, ix, counts = torch.unique(y, sorted=True, return_inverse=True, return_counts=True)
    if (K <= k or len(labels) > k or not torch.equal(labels, ref["labels"])
            or not torch.equal(labels, torch.arange(k-len(labels), k, device=x.device))
            or not bool(star.isfinite().all() & (star[-1] == 0).all()
                        & ((x.norm(dim=1)-1).abs() <= 1.001e-6).all())):
        raise ValueError("invalid historical cohort or expansion")
    f = torch.cat((x,x.new_ones((len(x),1))), dim=1)
    actual = _Batch(f, y, (len(labels)*counts[ix].double()).reciprocal())
    grouped = _group(actual, labels, star[:-1])
    expanded = x.new_zeros((K, f.shape[1]))
    expanded[:k] = star[:-1]
    expanded[k:, -1] = -math.log(K-k)
    loss, g0, _ = _ce(expanded[None], actual)
    j, gj, _ = _ce(expanded[None], grouped)
    return _Audit(actual, grouped, expanded, loss[0], g0[0], (loss-j)[0], (g0-gj)[0])


def audit_prepared(A, p):
    """Direct empirical, tangent and Jensen intervals. A has a leading probe axis."""
    D = A-p.anchor
    risk, grad, energy = _ce(A,p.actual)
    j, gj, group_energy = _ce(A,p.grouped)
    tangent = p.value + _dot(p.gradient, D)
    line = p.delta + _dot(p.slope, D)
    scores = p.actual.features @ D.transpose(1,2)
    d2 = ((scores-scores.mean(2,keepdim=True)).square().sum(2)*p.actual.weights).sum(1)
    q, h = d2 / 4, (energy-group_energy)/4
    lower, upper = torch.maximum(tangent,j), torch.minimum(tangent+q, j+h)
    p3 = j+line
    p4 = torch.maximum(lower,torch.minimum(upper,p3))
    violation = torch.stack((lower-risk, risk-upper, lower-upper, -h)).amax(0).clamp_min(0)
    if not bool((violation <= 1e-9*(1+risk.abs())).all()):
        raise ArithmeticError("true CE outside the tangent/Jensen interval")
    residual = grad-gj
    dot = _dot(residual,p.slope)
    denom = _norm(residual)*_norm(p.slope)
    return risk, grad, dict(
        truth=risk, j=j, d=d2.sqrt(), q=q, h=h, t=tangent, l=line, delta=p.delta.expand_as(j),
        lower=lower, upper=upper, width=(upper-lower).clamp_min(0), violation=violation,
        p3=p3, p4=p4, slope_advantage=2*dot-_dot(p.slope,p.slope),
        slope_advantage_visual=_dot((2*residual-p.slope)[:,:,:-1],p.slope[:,:-1]),
        slope_cosine=((dot/denom.clamp_min(1e-24)).clamp(-1,1), denom > 1e-24))


def _interpolation(A, p, view):
    # A is the batch of keep heads, one for each (epoch, budget).
    paths = [[] for _ in range(len(A))]
    for alpha in (0., .25, .5, 1.):
        point = p.anchor + alpha*(A-p.anchor)
        ce, g, info = audit_prepared(point,p)
        value, gp, meta = batch_risk(point,"P4",view)
        checks = {"interpolation": (value,info["p4"])}
        if alpha == 0:
            checks.update(anchor=(value,ce), gradient=(gp,g))
        _require(checks)
        row = dict(d=info["d"], value=ce, p2=info["j"], p3=info["p3"], p4=value,
                   width=info["width"], branch=meta["branch"], gradient=_angles(g,gp))
        for path, record in zip(paths, _records(row)):
            path.append(dict(record, alpha=alpha))
    return paths


def _blind_gain(batch, keep, zero, k):
    logits = batch.features @ keep.transpose(1,2)
    prior = logits.logsumexp(2)
    logits[:,:,k:] -= batch.features @ zero.transpose(1,2)
    return ((prior-logits.logsumexp(2))*batch.weights).sum(1)


def _direction(A, k, p, keep, base):
    B = keep-A
    true = base["truth"]
    residual = true - base["P2"]
    a, c = _dot(residual,B), _dot(p.slope,B)
    zero = B[:,k:] - B[:,k:].mean(1,keepdim=True)
    slope_zero = _dot(p.slope[k:], zero)
    _require({"later-row symmetry": (slope_zero,torch.zeros_like(slope_zero))})
    ce_zero = _blind_gain(p.actual, keep, zero, k)
    j_zero = _blind_gain(p.grouped, keep, zero, k)
    norm = _norm(B)
    return dict(true_linear_gain=_dot(true,B),
                linear_gains={name: _dot(base[name],B) for name in io.ARMS},
                residual=a, correction=c, slope_advantage=2*a*c-c.square(),
                zero_norm_fraction=(_norm(zero)/norm.clamp_min(1e-12), norm > 1e-12),
                zero_true_gain=ce_zero, zero_p2_gain=j_zero, zero_p3_gain=j_zero+slope_zero,
                zero_residual=_dot(residual[:, k:],zero), zero_correction=slope_zero,
                old_correction=_dot(p.slope[:k],B[:,:k]),
                future_correction=_dot(p.slope[k:],B[:,k:]))


def _p5(A, sample):
    """Audit the paired P5 draw directly, outside the blind scoring function."""
    x, y = sample
    logits = x @ A[:, :, :-1].transpose(1, 2) + A[:, None, :, -1]
    lp = logits.log_softmax(-1)
    rows = torch.arange(len(y), device=y.device)
    # Use the same normalized sum order as scoring to preserve very close ranks.
    loss = -(lp[:, rows, y] * (1/len(y))).sum(1)
    error = lp.exp() - (torch.arange(A.shape[1], device=y.device) == y[:, None]).double()
    grad = torch.cat((error.transpose(1, 2) @ x, error.sum(1).unsqueeze(-1)), dim=2)
    return loss, grad/len(y), {}


def _cohort(A, p, views):
    value, actual, info = audit_prepared(A,p)
    estimates, gradients, diagnostics = {}, {"truth":actual}, {}
    for name, view in views.items():
        v, g, meta = _p5(A, view) if name == "P5" else batch_risk(A, name, view)
        estimates[name], gradients[name] = v,g
        diagnostics[name] = dict(meta,value=v)
    p4, d = diagnostics["P4"], diagnostics["D"]
    _require({
        "P2":(estimates["P2"],info["j"]), "P3":(estimates["P3"],info["p3"]),
        "P4":(estimates["P4"],info["p4"]), "slope":(p4["l"],info["l"]),
        "bound":(p4["h"],info["h"]), "gap":(d["delta"],info["delta"]),
        "D":(estimates["D"],info["j"]+torch.minimum(info["delta"].clamp_min(0),info["h"])),
        "Q":(estimates["Q"],info["j"]+2*info["h"]/A.shape[1]),
        "expanded gradient":(gradients["P3"]-gradients["P2"],p.slope)})
    info.update(value=value, arms=estimates, d_normalized=info["d"]/math.sqrt(A.shape[1]-1),
                branch=p4["branch"], l=p4["l"], h=p4["h"], delta=d["delta"],
                d_branch=d["branch"], true_norm=_norm(actual),
                gradients={a:_angles(actual,gradients[a]) for a in io.ARMS},
                diagnostics=diagnostics)
    return _records(info), gradients


def _verify_scores(diagnostics, scores, point, birth):
    """JSON boundary. Every field and every discrete branch is checked."""
    for arm, values in diagnostics.items():
        locked = scores[arm][point][birth]
        if set(locked) != set(values):
            raise ValueError(f"unexpected sealed fields for {arm}")
        for key, v in values.items():
            expected = locked[key]
            if key == "branch":
                if expected != v:
                    raise ArithmeticError(f"changed {arm} clipping branch")
            elif not math.isfinite(expected) or abs(v-expected) > 1e-9*(1+abs(v)):
                raise ArithmeticError(f"sealed {arm} {point} {key} differs from P6")


def truth_stage(root, t, batches, device, chunk):
    """After verify_lock. Only scalar diagnostics, never raw features or gradients."""
    from utils.cer_proxy_torch_gmpa import sample_fixed
    if t < 1 or chunk < 1 or len(batches) != t or not (root/"locked.json").is_file():
        raise ValueError("expected locked study and previous birth cohorts")
    protocol = read(root/"protocol.json")
    stage = root/f"T{t}"
    trace = read(stage/"trace.json")
    K = len(trace["classes"])
    points, A = load_heads(stage,device)
    keeps = [f'e{r["epoch"]}-h{r["budget"]}-keep' for r in trace["probes"]]
    indices = {pt:i for i,pt in enumerate(points)}
    scores = {a:read(root/f"scores-T{t}"/f"{a}.json") for a in io.ARMS}
    if (A.shape[1] != K or any(pt not in indices for pt in keeps)
            or any(set(rows) != set(points) or any(len(v)!=t for v in rows.values())
                   for rows in scores.values())):
        raise ValueError("wrong class dimension or unmatched probes")
    groups = {flag:[i for i,pt in enumerate(points) if (pt==keeps[i]) == flag]
              for flag in (True,False)}
    results = {pt:dict(cohorts=[]) for pt in points}
    weighted = {a:torch.zeros_like(A) for a in ("truth",*io.ARMS)}
    n_old = sum(len(task) for task in protocol["tasks"][:t])
    offset = 0
    for birth,(ids,x,y) in enumerate(batches):
        folder = root/f"T{birth}"
        if dev.fingerprint(ids,x,y) != read(folder/"trace.json")["birth_hash"]:
            raise ValueError("audit features differ from the birth cohort")
        count = len(protocol["tasks"][birth])
        k = offset+count
        expected = torch.arange(offset,k,device=device)
        ref = dev.load_view(folder,"REF",device)
        views = {a:dev.load_view(folder,a,device) for a in io.ARMS}
        if not all(torch.equal(view["labels"],expected) for view in (ref,*views.values())):
            raise ValueError("inconsistent birth labels across views")
        views["P5"] = sample_fixed(views["P5"],t,protocol["seed"],400,chunk=chunk)
        p = prepare_audit(x,y,ref,K)
        gradients = {a:torch.empty_like(A) for a in weighted}
        # Same order and chunk shapes as blind scoring. Do not move keep rows first.
        for lo in range(0,len(A),chunk):
            sl = slice(lo,lo+chunk)
            rows, grad = _cohort(A[sl],p,views)
            for arm, g in grad.items():
                gradients[arm][sl] = g
                weighted[arm][sl].add_(g,alpha=count/n_old)
            for pt, row in zip(points[sl],rows,strict=True):
                _verify_scores(row.pop("diagnostics"),scores,pt,birth)
                row.update(birth=birth,age=t-birth,classes=count,m=K-k)
                results[pt]["cohorts"].append(row)
        for keep, ids_group in groups.items():
            for start in range(0,len(ids_group),chunk):
                ids_block = ids_group[start:start+chunk]
                ix = dev.tensor(ids_block,device,dtype=torch.long)
                if keep:
                    rows = _interpolation(A[ix],p,views["P4"])
                else:
                    bases = dev.tensor([indices[keeps[i]] for i in ids_block],device,dtype=torch.long)
                    base = {a:g[bases] for a,g in gradients.items()}
                    rows = _records(_direction(A[ix],k,p,A[bases],base))
                for i, extra in zip(ids_block,rows,strict=True):
                    results[points[i]]["cohorts"][-1]["interpolation" if keep else "direction"] = extra
        offset = k
    angles = _records({a:_angles(weighted["truth"], weighted[a]) for a in io.ARMS})
    for point, metrics in zip(points,angles,strict=True):
        result = results[point]
        cohorts = result["cohorts"]
        # Reuse precommit's exact scalar summation order and tie policy.
        result["value"] = sum(c["value"]*c["classes"] for c in cohorts)/n_old
        result["arms"] = {a:sum(c["arms"][a]*c["classes"] for c in cohorts)/n_old for a in io.ARMS}
        result["gradients"] = metrics
    return results
