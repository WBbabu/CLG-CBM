"""Birth-time summaries for a single cohort. No individual examples leave this module."""
import numpy as np
from scipy.special import log_softmax

from utils.cer_statistics import Moments


_GROUP = frozenset(("labels", "centres", "owners", "masses"))
VIEW_KEYS = {
    "P1": frozenset(("labels", "means")),
    "P2": _GROUP,
    "P3": _GROUP | {"correction", "beta"},
    "P4": _GROUP | {"correction", "beta", "V"},
    "Q": _GROUP | {"V"},
    "D": _GROUP | {"V", "delta"},
    "REF": frozenset(("labels", "Astar")),
}


def validate_view(name, view):
    """Reject wider views, even when their additional fields would not be accessed."""
    if name not in VIEW_KEYS or set(view) != VIEW_KEYS[name]:
        raise ValueError(f"unexpected fields for {name}")
    for key in view:
        value = view[key]
        dtype = np.int64 if key in ("labels", "owners") else np.float64
        if not isinstance(value, np.ndarray) or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"invalid {name}.{key}")
    labels = view["labels"]
    if labels.ndim != 1 or not len(labels) or labels[0] < 0 or np.any(np.diff(labels) != 1):
        raise ValueError("expected an ordered, nonempty birth cohort")
    k = int(labels[-1]) + 1
    if name == "REF":
        anchor = view["Astar"]
        if (anchor.ndim != 2 or anchor.shape[0] != k + 1 or anchor.shape[1] < 2 or
                np.any(anchor[-1]) or not np.allclose(anchor[:-1].mean(0), 0, atol=1e-10)):
            raise ValueError("invalid audit anchor")
        return
    means = view["means" if name == "P1" else "centres"]
    n = len(labels)
    if name != "P1":
        weights, owners = view["masses"], view["owners"]
        if (weights.ndim != 1 or owners.shape != weights.shape or np.any(weights <= 0)
                or np.any(np.diff(owners) < 0) or not np.array_equal(np.unique(owners), labels)):
            raise ValueError("invalid soft groups")
        ids = owners - labels[0]
        if (np.max(np.bincount(ids)) > 2 or
                not np.allclose(np.bincount(ids, weights), 1 / n, atol=1e-13, rtol=1e-12)):
            raise ValueError("inconsistent group count or per-class mass")
        n = len(weights)
    if (means.ndim != 2 or means.shape[0] != n or means.shape[1] < 1 or
            np.any(np.linalg.norm(means, axis=1) > 1 + 1e-6)):
        raise ValueError("invalid unnormalized means")
    d = means.shape[1]
    if "V" in view:
        v = view["V"]
        if v.shape != (d, d) or not np.array_equal(v, v.T) or np.any(v.diagonal() < -1e-12):
            raise ValueError("invalid within-group second moment")
    if "beta" in view and (view["correction"].shape != (k, d + 1) or view["beta"].ndim):
        raise ValueError("invalid compressed tangent")
    if "delta" in view and (view["delta"].ndim or view["delta"] < 0):
        raise ValueError("invalid Jensen gap")


def _groups(x, y, labels, prob):
    centres, owners, masses = [], [], []
    for label in labels:
        mask = y == label
        rows, confidence = x[mask], prob[mask]
        weights = []
        for w in (confidence, 1 - confidence):
            if not w.max():
                continue
            # Rescaling avoids squaring a tiny mass when computing effective support.
            relative = w / w.max()
            if relative.sum() ** 2 < 10 * (relative @ relative):
                weights = [np.ones(len(rows))]
                break
            weights.append(w)
        for w in weights:
            mass = w.sum()
            centres.append((w / mass) @ rows)
            owners.append(label)
            masses.append(mass / (len(rows) * len(labels)))
    return dict(labels=labels, centres=np.stack(centres), owners=np.array(owners),
                masses=np.array(masses))


def _response(A, x, w):
    """Value and derivative of weighted log-partition, with no label term."""
    logits = x @ A[:, :-1].T + A[:, -1]
    logp = log_softmax(logits, axis=1)
    responses = np.exp(logp).T * w
    return w @ (logits[:, 0] - logp[:, 0]), np.column_stack((responses @ x, responses.sum(1)))


def archive_birth(x, y, A):
    """A includes the affine column. New labels are its final contiguous row indices."""
    x, y, A = np.asarray(x, np.float64), np.asarray(y), np.asarray(A, np.float64)
    if (x.ndim != 2 or not x.size or not np.isfinite(x).all() or
            not np.allclose(np.linalg.norm(x, axis=1), 1, rtol=1e-6, atol=1e-9) or
            y.dtype.kind not in "iu" or y.shape != (len(x),) or A.ndim != 2 or
            not np.isfinite(A).all() or A.shape[1] != x.shape[1] + 1):
        raise ValueError("invalid birth data")
    y = y.astype(np.int64, copy=False)
    labels, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    if labels[0] < 0 or not np.array_equal(labels, np.arange(len(A) - len(labels), len(A))):
        raise ValueError("cohort must contain only the newly appended classifier rows")
    stats = Moments.from_task(x, y, labels)
    # Difficulty is measured before inserting the single virtual class.
    real = A - A.mean(axis=0)
    logp = log_softmax(x @ real[:, :-1].T + real[:, -1], axis=1)
    groups = _groups(x, y, labels, np.exp(logp[np.arange(len(y)), y]))
    mu, pi = groups["centres"], groups["masses"]
    within = stats.second - (mu.T * pi) @ mu
    within = (within + within.T) / 2
    anchor = np.vstack((real, np.zeros(A.shape[1])))
    direct, g = _response(anchor, x, 1 / (len(labels) * counts[inverse]))
    central, gj = _response(anchor, mu, pi)
    delta = direct - central
    if delta < -1e-12 * max(1., abs(direct)):
        raise ArithmeticError("negative empirical Jensen gap")
    delta = max(0., delta)
    # The omitted virtual row is the negative sum of the real rows.
    correction = (g - gj)[:-1]
    beta = delta - np.sum(correction * real)
    tangent = dict(groups, correction=correction, beta=np.asarray(beta))
    views = {
        "P1": dict(labels=labels, means=stats.means),
        "P2": groups,
        "P3": tangent,
        "P4": dict(tangent, V=within),
        "Q": dict(groups, V=within),
        "D": dict(groups, V=within, delta=np.asarray(delta)),
        "REF": dict(labels=labels, Astar=anchor),
    }
    # Separate copies let isolation tests replace one file without touching another.
    for name, view in views.items():
        validate_view(name, view)
        views[name] = {key: a.copy() for key, a in view.items()}
    return views


def expand_anchor(Astar, K):
    """Audit only. Split the unit virtual mass among the K-k later rows."""
    Astar = np.asarray(Astar, np.float64)
    m = K - len(Astar) + 1
    if m <= 0 or Astar.ndim != 2 or np.any(Astar[-1]):
        raise ValueError("an audit anchor requires a virtual row and later classes")
    expanded = np.zeros((K, Astar.shape[1]))
    expanded[:len(Astar)-1] = Astar[:-1]
    expanded[-m:, -1] = -np.log(m)
    return expanded


def expand_correction(view, K):
    """Return the linear correction and its absolute intercept after expansion."""
    c = view["correction"]
    m = K - len(c)
    if m <= 0:
        raise ValueError("historical correction requires at least one new class")
    virtual = -c.sum(0)
    return np.vstack((c, np.tile(virtual / m, (m, 1)))), float(view["beta"] + np.log(m) * virtual[-1])
