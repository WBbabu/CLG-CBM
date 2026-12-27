"""FP64, class-balanced sufficient statistics for P1A. No sample memory."""
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from utils.cer_resources import measure


def unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite matrix")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(n <= 1e-14):
        raise ValueError("zero feature or concept direction")
    return x / n


@dataclass(frozen=True)
class Moments:
    classes: tuple
    counts: np.ndarray
    means: np.ndarray
    second: np.ndarray  # E[ff^T], class-balanced, not pooled by sample count

    @classmethod
    def from_task(cls, x, y, classes):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y)
        classes = tuple(map(int, classes))
        if (not classes or len(set(classes)) != len(classes) or
                x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all()
                or set(y.tolist()) != set(classes)):
            raise ValueError("task must contain exactly the specified disjoint classes")
        counts, means = [], []
        second = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
        for label in classes:
            rows = x[y == label]
            counts.append(len(rows))
            means.append(rows.mean(0))
            second += rows.T @ rows / len(rows)
        return cls(classes, np.array(counts), np.stack(means), second / len(classes))

    def merge(self, new):
        if set(self.classes).intersection(new.classes):
            raise ValueError("classes may enter the stream only once")
        n, m = len(self.classes), len(new.classes)
        return Moments(self.classes + new.classes,
                       np.concatenate((self.counts, new.counts)),
                       np.vstack((self.means, new.means)),
                       (n * self.second + m * new.second) / (n + m))

    @property
    def mean(self):
        return self.means.mean(0)

    @property
    def covariance(self):
        return self.second - np.outer(self.mean, self.mean)

    @property
    def within(self):
        return self.second - self.means.T @ self.means / len(self.classes)

    @property
    def augmented(self):
        d = self.means.shape[1]
        g = np.ones((d + 1, d + 1), dtype=np.float64)
        g[:-1, :-1] = self.second
        g[-1, :-1] = g[:-1, -1] = self.mean
        return g

    @property
    def nbytes(self):
        return self.counts.nbytes + self.means.nbytes + self.second.nbytes

    def project(self, directions):
        e = np.asarray(directions, dtype=np.float64)
        return self.means @ e.T, e @ self.second @ e.T


def rank_concepts(stats, directions, labels, variance_floor=1e-12):
    """Sort each new class once. IDs are arrival indices, not class names."""
    e = np.asarray(directions, dtype=np.float64)
    variance = np.einsum("ij,ij->i", e @ stats.covariance, e)
    valid = np.flatnonzero(variance > variance_floor)
    if not len(valid) or len(stats.classes) < 2:
        raise ValueError("no varying concept directions or insufficient classes")
    ranking = {}
    for c in labels:
        n = len(stats.classes)
        delta = (stats.means[stats.classes.index(c)] - stats.mean) * n / (n - 1)
        signed = (e[valid] @ delta) / np.sqrt(variance[valid])
        order = np.lexsort((valid, -np.abs(signed)))
        ranking[c] = (valid[order], signed[order])
    return ranking


def ridge(stats, directions, rows, relative=1e-3, thin=False, fixed_penalty=None):
    """Fit a block of class rows with a shared support. Return raw-cosine weights.

    U = E.T / sqrt(m), lambda = relative * tr(U.T Cov U). Returning the
    weights on unscaled cosines multiplies the normal equation penalty by m.
    fixed_penalty is on that raw scale, as used by the T0 matched probe.
    """
    e = np.asarray(directions, dtype=np.float64)
    m = len(e)
    if not m or relative <= 0:
        raise ValueError("positive support and regularization required")
    cov = stats.covariance
    q = (stats.means[list(rows)] - stats.mean).T / len(stats.classes)
    if thin:
        # E = V D P.T, E has one row per concept. Solve in <= d dimensions.
        with measure("ridge_thin_svd"):
            v, d, pt = linalg.svd(e, full_matrices=False)
        design = d[:, None] * pt
    else:
        design = e
    gram = design @ cov @ design.T
    gram = (gram + gram.T) * 0.5
    total = float(np.trace(gram))
    if total <= m * 1e-12 or not np.isfinite(total):
        raise ValueError("degenerate concept response variance")
    penalty = relative * total if fixed_penalty is None else float(fixed_penalty)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("invalid ridge penalty")
    spectrum = np.maximum(linalg.eigvalsh(gram), 0.)
    system = gram + penalty * np.eye(len(gram))
    with measure("ridge_system_solve"):
        solution = linalg.solve(system, design @ q, assume_a="pos")
    w = (v @ solution if thin else solution).T
    bias = 1. / len(stats.classes) - w @ (e @ stats.mean)
    info = {"lambda": penalty / m, "raw_penalty": penalty,
            "df_excluding_intercept": float(np.sum(spectrum / (spectrum + penalty))),
            "regularized_condition": float((spectrum[-1] + penalty) /
                                            (penalty if m > len(gram) else spectrum[0] + penalty))}
    return w, bias, info


def relative_risk(stats, classes, a, b):
    """Audit ONLY. A is the composed map for moment evaluation, never inference.

    R = ordinary unregularized multi-output MSE (sum over logits)
        - E[(sum s - 1)^2]/K. All quantities are class balanced.
    """
    classes = tuple(classes)
    k = len(classes)
    if k < 2 or not set(stats.classes) <= set(classes):
        raise ValueError("competitors must include all evaluated classes")
    target = np.eye(k)[[classes.index(c) for c in stats.classes]]
    errors = stats.means @ a.T + b - target
    s = stats.within

    def squared(center, slopes):
        return float(np.mean(np.sum(center ** 2, axis=1)) + np.sum((slopes @ s) * slopes))

    plain = squared(errors, a)
    risk = squared(errors - errors.mean(axis=1, keepdims=True), a - a.mean(0))
    gap = squared(errors.sum(axis=1, keepdims=True), a.sum(axis=0, keepdims=True)) / k
    if min(plain, risk, gap) < -1e-9 or not np.isclose(plain, risk + gap, rtol=1e-8, atol=1e-10):
        raise ArithmeticError("relative risk decomposition failed")
    raw = 2 * max(0., risk)
    return {"unpenalized_squared": plain, "relative_squared": risk,
            "common_score_energy": gap, "equal_within_tol": bool(abs(gap) <= 1e-10),
            "error_bound_raw": raw, "error_bound": min(1., raw),
            "bound_nontrivial": raw < 1.}


def center_margins(stats, classes, a, b, shrinkage=1e-6):
    """Weakest old/old and old/new margins. Pooled scale is NOT class variance."""
    scores = stats.means @ a.T + b
    own = np.array([classes.index(c) for c in stats.classes])
    gaps = scores[np.arange(len(own)), own, None] - scores
    pooled = stats.within + shrinkage * np.eye(a.shape[1])
    gram = a @ pooled @ a.T
    diag = np.diag(gram)
    variance = diag[own, None] + diag[None, :] - 2 * gram[own]
    valid = variance > 1e-14
    scaled = np.divide(gaps, np.sqrt(np.maximum(variance, 0.)),
                       out=np.full_like(gaps, np.inf), where=valid)
    old = np.isin(classes, stats.classes)
    result = []
    for i, label in enumerate(stats.classes):
        for group, mask in (("old", old), ("new", ~old)):
            rivals = np.flatnonzero(mask & (np.arange(len(classes)) != own[i]))
            if not len(rivals):
                continue
            j = rivals[np.argmin(scaled[i, rivals])]
            result.append({"class": label, "rivals": group,
                           "min_raw": float(gaps[i, rivals].min()),
                           "degenerate_directions": int((~valid[i, rivals]).sum()),
                           "weakest_rival": classes[j] if valid[i, j] else None,
                           "min_scaled": float(scaled[i, j]) if valid[i, j] else None})
    return result
