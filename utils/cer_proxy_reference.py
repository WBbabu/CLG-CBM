"""Independent FP64 checks for the sealed audit process, never used to propose words.

Rebuild on the original images' features. No training risk, tangent-expansion or
clipping code is called here. The prepared object is transient and contains images'
individual features. It must not be serialized or passed to a learner.
"""
from dataclasses import dataclass
from math import exp, fsum, log

import numpy as np
from scipy.special import logsumexp


def scalar_ce(A, x, y):
    """Slow, class-balanced, sample-by-sample oracle with explicit affine coordinate."""
    labels, counts = np.unique(y, return_counts=True)
    weights = dict(zip(labels, 1. / (len(labels) * counts)))
    grad = np.zeros_like(A, dtype=np.float64)
    losses = []
    for sample, target in zip(x, y, strict=True):
        f = [*map(float, sample), 1.]
        scores = [fsum(float(a) * b for a, b in zip(row, f, strict=True)) for row in A]
        maximum = max(scores)
        probs = [exp(s - maximum) for s in scores]
        total = fsum(probs)
        losses.append(weights[target] * ((maximum - scores[target]) + log(total)))
        for k, p in enumerate(probs):
            grad[k] += weights[target] * (p / total - int(k == target)) * np.array(f)
    return fsum(losses), grad


@dataclass(frozen=True)
class _Batch:
    features: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class _Audit:
    actual: _Batch
    grouped: _Batch
    anchor: np.ndarray
    value: float
    gradient: np.ndarray
    delta: float
    slope: np.ndarray


def _ce(A, batch):
    logits = batch.features @ A.T
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    true = np.arange(len(logits)), batch.targets
    value = -float(np.dot(logp[true], batch.weights))
    diff = np.exp(logp)
    diff[true] -= 1
    return value, diff.T @ (batch.weights[:, None] * batch.features)


def _group(actual, real):
    scores = actual.features @ real.T
    true = scores[np.arange(len(scores)), actual.targets]
    py = np.exp(true - logsumexp(scores, axis=1))
    centres, owners, masses = [], [], []
    for label in np.unique(actual.targets):
        mask = actual.targets == label
        p = py[mask]
        parts = []
        for candidate in (p, 1 - p):
            if np.max(candidate) == 0:
                continue
            ratio = candidate / np.max(candidate)
            if ratio.sum() ** 2 < 10 * np.dot(ratio, ratio):
                parts = [np.ones(len(p))]
                break
            parts.append(candidate)
        for part in parts:
            masses.append(actual.weights[mask].sum() * float(part.mean()))
            owners.append(label)
            centres.append(np.average(actual.features[mask], axis=0, weights=part / part.max()))
    return _Batch(np.stack(centres), np.array(owners), np.array(masses))


def prepare_audit(x, y, ref, K):
    """Cache only for multiple audit points at the same expanded dimension K."""
    if set(ref) != {"labels", "Astar"}:
        raise ValueError("unexpected reference fields")
    x, y = np.asarray(x, np.float64), np.asarray(y)
    star = np.asarray(ref["Astar"], np.float64)
    if (x.ndim != 2 or not x.size or not np.isfinite(x).all() or
            not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-9, rtol=1e-6) or
            y.shape != (len(x),) or y.dtype.kind not in "iu" or
            star.ndim != 2 or star.shape[1] != x.shape[1]+1 or len(star) < 2 or
            not np.isfinite(star).all() or np.any(star[-1])):
        raise ValueError("invalid historical audit data")
    k = len(star) - 1
    labels, ix, counts = np.unique(y, return_inverse=True, return_counts=True)
    if (K <= k or labels[0] < 0 or not np.array_equal(labels, ref["labels"]) or
            not np.array_equal(labels, np.arange(k - len(labels), k))):
        raise ValueError("invalid cohort or expansion")
    actual = _Batch(np.column_stack((x, np.ones(len(x)))), y, 1. / (len(labels) * counts[ix]))
    grouped = _group(actual, star[:-1])
    anchor = np.zeros((K, x.shape[1]+1))
    anchor[:k] = star[:-1]
    anchor[k:, -1] = -log(K - k)
    loss, g0 = _ce(anchor, actual)
    j0, gj0 = _ce(anchor, grouped)
    return _Audit(actual, grouped, anchor, loss, g0, loss - j0, g0 - gj0)


def _energy(A, batch):
    response = batch.features @ A.T
    response -= response.mean(axis=1, keepdims=True)
    return float(batch.weights @ np.einsum("ij,ij->i", response, response))


def audit_prepared(A, prepared):
    """Raw empirical CE, full gradient and the original double-bound construction."""
    a = prepared
    A = np.asarray(A, np.float64)
    if A.shape != a.anchor.shape or not np.isfinite(A).all():
        raise ValueError("wrong dimension or non-finite audit point")
    D = A - a.anchor
    risk, grad = _ce(A, a.actual)
    j, gj = _ce(A, a.grouped)
    t = a.value + float(np.sum(a.gradient * D))
    l = a.delta + float(np.sum(a.slope * D))
    d2 = _energy(D, a.actual)
    q = d2 / 4
    h = (_energy(A, a.actual) - _energy(A, a.grouped)) / 4
    lower, upper = max(t, j), min(t + q, j + h)
    p3 = j + l
    err = max(lower - risk, risk - upper, lower - upper, -h, 0.)
    if err > 1e-9 * (1 + abs(risk)):
        raise ArithmeticError("true CE outside the tangent/Jensen interval")
    p4 = max(lower, min(upper, p3))
    branch = "lower" if l < 0 else "upper" if l > h else "boundary" if l in (0, h) else "interior"
    residual = grad - gj
    dot = float(np.sum(residual * a.slope))
    slope2 = float(np.sum(a.slope ** 2))
    denom = np.linalg.norm(residual) * np.sqrt(slope2)
    return risk, grad, dict(
        truth=risk, j=j, d=float(np.sqrt(d2)), q=q, h=h, t=t, l=l, delta=a.delta,
        lower=lower, upper=upper, width=max(0., upper-lower), violation=err,
        p3=p3, p4=p4, branch=branch, slope_advantage=2*dot-slope2,
        slope_advantage_visual=float(np.sum((2*residual-a.slope)[:, :-1]*a.slope[:, :-1])),
        slope_cosine=float(np.clip(dot / denom, -1., 1.)) if denom > 1e-24 else None,
    )


def audit_point(A, x, y, ref):
    return audit_prepared(A, prepare_audit(x, y, ref, len(A)))
