"""Vectorized CE estimators. These functions never read the raw audit cohort."""
import numpy as np
from scipy.special import log_softmax

from utils.cer_proxy_archive import expand_correction, validate_view


def _quadratic(A, V):
    # V stores only the visual block. The affine coordinate has zero within variance.
    visual = A[:, :-1]
    centred = visual - visual.mean(0)
    product = centred @ V
    trace = float(np.sum(centred * product))
    if trace < -1e-12 * max(1., np.sum(centred ** 2)):
        raise ArithmeticError("negative within-group quadratic")
    return max(0., trace), np.column_stack((2 * product, np.zeros(len(A))))


def _clip(l, h, gh, correction):
    if l < 0:
        return 0., 0., "lower"
    if l > h:
        return h, gh, "upper"
    # The interior gradient is the convention at one active kink. Predictions
    # involving a kink must use the actual finite difference or one-sided rule.
    if l == 0 or l == h:
        return l, correction if h else 0., "boundary"
    return l, correction, "interior"


def risk_and_grad(A, name, view):
    """Evaluate one historical cohort. Weight different cohorts by class count outside."""
    validate_view(name, view)
    if name == "REF":
        raise ValueError("audit-only view")
    labels = view["labels"]
    if name == "P1":
        x, y, w = view["means"], labels, np.full(len(labels), 1 / len(labels))
    else:
        x, y, w = view["centres"], view["owners"], view["masses"]
    A = np.asarray(A, np.float64)
    if (A.ndim != 2 or not np.isfinite(A).all() or
            A.shape[1] != x.shape[1] + 1 or len(A) <= int(labels[-1]) + 1):
        raise ValueError("invalid expanded classifier")
    logp = log_softmax(x @ A[:, :-1].T + A[:, -1], axis=1)
    ids = np.arange(len(x)), y
    j = float(-w @ logp[ids])
    residual = np.exp(logp)
    residual[ids] -= 1
    residual *= w[:, None]
    grad = np.column_stack((residual.T @ x, residual.sum(axis=0)))
    info = {"j": j}
    if name in ("P1", "P2"):
        return j, grad, info
    if name in ("P3", "P4"):
        correction, beta = expand_correction(view, len(A))
        l = float(beta + np.sum(A * correction))
        info["l"] = l
        if name == "P3":
            return j + l, grad + correction, info
    trace, gt = _quadratic(A, view["V"])
    h = trace / 4
    info["h"] = h
    if name == "Q":
        return j + trace / (2 * len(A)), grad + gt / (2 * len(A)), info
    if name == "D":
        # Retain the measured *gap*, never the intercept beta that contains C0.
        l, correction = float(view["delta"]), 0.
        info["delta"] = l
    extra, derivative, info["branch"] = _clip(l, h, gt / 4, correction)
    return j + extra, grad + derivative, info
