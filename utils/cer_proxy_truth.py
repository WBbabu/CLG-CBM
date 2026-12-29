"""P6 only. Compare sealed estimates with the empirical historical training risk."""
import numpy as np
from scipy.special import log_softmax, logsumexp

from utils import cer_proxy_io as io
from utils.cer_proxy_gmpa import sample_fixed
from utils.cer_proxy_reference import audit_prepared, prepare_audit
from utils.cer_proxy_risk import risk_and_grad
from utils.cer_snapshot import read


def _cosine(x, y):
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if min(nx, ny) < 1e-12:
        return None
    return float(np.clip(np.sum(x*y)/(nx*ny), -1., 1.))


def _angles(truth, grad):
    cosine = _cosine(truth, grad)
    err, norm = np.linalg.norm(truth-grad), np.linalg.norm(truth)
    return dict(cosine=cosine, degrees=None if cosine is None else float(np.degrees(np.arccos(cosine))),
                visual_cosine=_cosine(truth[:, :-1], grad[:, :-1]),
                error=float(err), relative_error=float(err/norm) if norm >= 1e-12 else None,
                norm=float(np.linalg.norm(grad)))


def _check(observed, expected, where):
    if not np.allclose(observed, expected, rtol=1e-9, atol=1e-9):
        raise ArithmeticError(f"sealed score and independent audit disagree: {where}")


def _p5(A, fixed):
    x, y = fixed
    logp = log_softmax(x @ A[:, :-1].T + A[:, -1], axis=1)
    ix = np.arange(len(y)), y
    ce = -float(logp[ix].mean())
    residual = np.exp(logp)
    residual[ix] -= 1
    return ce, np.column_stack((residual.T @ x, residual.sum(0))) / len(y)


def _interpolation(A, p, view):
    path = []
    for alpha in (0., .25, .5, 1.):
        at = p.anchor + alpha*(A-p.anchor)
        ce, g, a = audit_prepared(at, p)
        value, gp, detail = risk_and_grad(at, "P4", view)
        _check(value, a["p4"], "interpolated double bound")
        if alpha == 0:
            _check(value, ce, "anchor CE")
            _check(gp, g, "anchor gradient")
        path.append(dict(alpha=alpha, d=a["d"], value=ce, p2=a["j"], p3=a["p3"],
                         p4=value, width=a["width"], branch=detail["branch"],
                         gradient=_angles(g, gp)))
    return path


def _blind_gain(batch, keep, zero, k):
    """Change in CE induced by later-row contrasts alone. True rows all precede k."""
    logits = batch.features @ keep.T
    prior = logsumexp(logits, axis=1)
    logits[:, k:] -= batch.features @ zero.T
    return float(batch.weights @ (prior-logsumexp(logits, axis=1)))


def _direction(A, k, p, base):
    # B is keep minus candidate so a positive directional gain is favourable.
    keep, truth, grads = base
    B = keep - A
    residual = truth - grads["P2"]
    a = float(np.sum(residual*B))
    c = float(np.sum(p.slope*B))
    zero = B[k:] - B[k:].mean(axis=0)
    slope_zero = float(np.sum(p.slope[k:]*zero))
    _check(slope_zero, 0., "symmetric future-row correction")
    ce_zero = _blind_gain(p.actual, keep, zero, k)
    j_zero = _blind_gain(p.grouped, keep, zero, k)
    norm = np.linalg.norm(B)
    return dict(true_linear_gain=float(np.sum(truth*B)),
                linear_gains={name: float(np.sum(g*B)) for name, g in grads.items()},
                residual=a, correction=c, slope_advantage=2*a*c-c*c,
                zero_norm_fraction=float(np.linalg.norm(zero)/norm) if norm > 1e-12 else None,
                zero_true_gain=ce_zero, zero_p2_gain=j_zero, zero_p3_gain=j_zero+slope_zero,
                zero_residual=float(np.sum(residual[k:]*zero)),
                zero_correction=slope_zero, old_correction=float(np.sum(p.slope[:k]*B[:k])),
                future_correction=float(np.sum(p.slope[k:]*B[k:])))


def _cohort(A, p, views, locked, birth, t):
    value, actual, info = audit_prepared(A, p)
    estimate, gradients, details = {}, {}, {}
    for name, view in views.items():
        if name == "P5":
            v, g = _p5(A, view)
            meta = {}
        else:
            v, g, meta = risk_and_grad(A, name, view)
        estimate[name], gradients[name], details[name] = v, g, meta
        recorded = locked[name]
        if set(recorded) != {"value", *meta}:
            raise ValueError(f"unexpected sealed diagnostic fields for {name}")
        for key, expected in dict(meta, value=v).items():
            if key == "branch":
                if recorded[key] != expected:
                    raise ArithmeticError(f"changed {name} clipping branch")
            else:
                _check(recorded[key], expected, f"{name} {key}")
    for name in ("P3", "P4"):
        _check(estimate[name], info[name.lower()], name)
    _check(estimate["P2"], info["j"], "grouping")
    _check(details["P4"]["l"], info["l"], "slope and intercept")
    _check(details["P4"]["h"], info["h"], "upper bound")
    _check(details["D"]["delta"], info["delta"], "constant gap")
    _check(estimate["D"], info["j"] + min(max(info["delta"], 0.), info["h"]), "no slope")
    _check(estimate["Q"], info["j"] + 2*info["h"]/len(A), "quadratic")
    _check(gradients["P3"]-gradients["P2"], p.slope, "expanded slope")
    labels = views["P1"]["labels"]
    k = int(labels[-1]+1)
    info.update(value=value, arms=estimate, birth=birth, age=t-birth, classes=len(labels),
                m=len(A)-k, d_normalized=info["d"]/float(np.sqrt(len(A)-1)),
                branch=details["P4"]["branch"], l=details["P4"]["l"], h=details["P4"]["h"],
                delta=details["D"]["delta"], d_branch=details["D"]["branch"],
                true_norm=float(np.linalg.norm(actual)),
                gradients={name: _angles(actual, g) for name, g in gradients.items()})
    return info, actual, gradients


def truth_stage(root, t, batches):
    """Call after verify_lock. Return only scalar diagnostics, never row-level features."""
    if t < 1 or len(batches) != t or not (root / "locked.json").is_file():
        raise ValueError("expected locked study and exactly the previous birth cohorts")
    protocol = read(root / "protocol.json")
    stage = root / f"T{t}"
    trace = read(stage / "trace.json")
    K = len(trace["classes"])
    units = [(r["point"], f'e{r["epoch"]}-h{r["budget"]}-keep') for r in trace["probes"]]
    scores = {name: read(root / f"scores-T{t}" / f"{name}.json") for name in io.ARMS}
    points = {pt for pt, _ in units}
    if (not points or len(points) != len(units) or any(keep not in points for _, keep in units)
            or any(set(rows) != points or any(len(v) != t for v in rows.values())
                   for rows in scores.values())):
        raise ValueError("missing, duplicate or unmatched score points")
    models = {pt: io.affine(io.load_model(stage, pt)) for pt in points}
    outputs = {pt: dict(cohorts=[]) for pt, _ in units}
    n_old = sum(len(task) for task in protocol["tasks"][:t])
    weighted = {pt: {} for pt in points}
    offset = 0
    # Keep each raw audit cohort and the corresponding fixed G3 draw local.
    for birth, (ids, x, y) in enumerate(batches):
        folder = root / f"T{birth}"
        if io.fingerprint(ids, x, y) != read(folder / "trace.json")["birth_hash"]:
            raise ValueError("audit features differ from the birth cohort")
        count = len(protocol["tasks"][birth])
        k = offset + count
        expected = np.arange(offset, k)
        ref = io.load_view(folder, "REF")
        views = {name: io.load_view(folder, name) for name in io.ARMS}
        if any(not np.array_equal(v["labels"], expected) for v in (ref, *views.values())):
            raise ValueError("inconsistent birth labels across views")
        views["P5"] = sample_fixed(views["P5"], t, protocol["seed"], 400)
        p = prepare_audit(x, y, ref, K)
        bases = {}
        for pt, keep in sorted(units, key=lambda pair: pair[0] != pair[1]):
            A = models[pt]
            locked = {name: vals[pt][birth] for name, vals in scores.items()}
            cohort, g, grads = _cohort(A, p, views, locked, birth, t)
            if pt == keep:
                bases[pt] = (A, g, grads)
                cohort["interpolation"] = _interpolation(A, p, views["P4"])
            else:
                cohort["direction"] = _direction(A, k, p, bases[keep])
            outputs[pt]["cohorts"].append(cohort)
            for name, grad in dict(grads, truth=g).items():
                contribution = grad * (count/n_old)
                if birth == 0:
                    weighted[pt][name] = contribution
                else:
                    weighted[pt][name] += contribution
        offset = k
    for pt, result in outputs.items():
        cohorts = result["cohorts"]
        accum = weighted[pt]
        result["value"] = sum(c["value"]*c["classes"] for c in cohorts) / n_old
        result["arms"] = {key: sum(c["arms"][key]*c["classes"] for c in cohorts) / n_old
                          for key in io.ARMS}
        result["gradients"] = {key: _angles(accum["truth"], accum[key]) for key in io.ARMS}
    return outputs
