"""Post-seal functional interventions. Nothing here may be used to train or rank."""
import numpy as np
from scipy.special import logsumexp

from utils.cer_metrics import winner


def _ce(scores, y):
    return logsumexp(scores, axis=1) - scores[np.arange(len(y)), y]


def _responses(scores, y, classes, opposite):
    rows = np.arange(len(y)), y
    true = scores[rows]
    rivals = scores.copy()
    rivals[rows] = -np.inf
    den = logsumexp(scores, axis=1)
    pred = winner(scores, classes)
    return dict(ce=den-true, true=true, centered_true=true-scores.mean(1),
                margin=true-rivals.max(1), cross_margin=true-scores[:, opposite].max(1),
                other_mass=np.exp(logsumexp(scores[:, opposite], axis=1)-den),
                wrong=pred != classes[y], cross=np.isin(pred, classes[opposite]))


def _group(base, actual, removed, inserted, y, classes, opposite, n_old):
    before = _responses(base, y, classes, opposite)
    after = _responses(actual, y, classes, opposite)
    delta = {k: after[k]-before[k] for k in ("ce", "true", "centered_true", "margin",
                                            "cross_margin", "other_mass")}
    out = {k: float(v.mean()) for k, v in delta.items()}
    out.update(n=len(y), increases={k: int((v > 0).sum()) for k, v in delta.items()},
               decreases={k: int((v < 0).sum()) for k, v in delta.items()})
    for k in ("wrong", "cross"):
        out[k] = dict(before=int(before[k].sum()), after=int(after[k].sum()),
                      gains=int((before[k] & ~after[k]).sum()),
                      losses=int((~before[k] & after[k]).sum()))

    def change(scores):
        return float((_ce(scores, y)-before["ce"]).mean())

    # Evaluate both orders. Removed/inserted use the final fitted keep/swap columns.
    deletion = change(base-removed)
    direct = change(base-removed+inserted)
    rest = change(actual-inserted+removed)
    out["path"] = dict(delete=deletion, insert=direct-deletion, refit=out["ce"]-direct,
                       column_first=direct, refit_first=rest, column_last=out["ce"]-rest,
                       interaction=out["ce"]-direct-rest)
    old = change(np.column_stack((actual[:, :n_old], base[:, n_old:])))
    new = change(np.column_stack((base[:, :n_old], actual[:, n_old:])))
    out["rows"] = dict(old=old, new=new, interaction=out["ce"]-old-new)
    return out


def effect(keep, swap, slot, x, y, classes, n_old):
    """Return mean swap-minus-keep changes for each observed group, no raw rows.

    y indexes output rows. Tie breaks use original class IDs. A rewire model
    omits the removed column. For new samples, cross errors are NO, for old ON.
    The constructed scores do not identify causal optimization trajectories.
    """
    x, y, classes = np.asarray(x, np.float64), np.asarray(y), np.asarray(classes)
    k = len(classes)
    if (not 0 < n_old < k or len(np.unique(classes)) != k or x.ndim != 2 or not len(x)
            or y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= k):
        raise ValueError("invalid audit sample or class mapping")
    ids, other = keep["active"], swap["active"]
    if slot is None or not 0 <= slot < len(ids):
        raise ValueError("invalid deletion slot")
    rewire = len(other) == len(ids)-1
    if (len(other) != len(set(other)) or not np.array_equal(
            np.delete(ids, slot), other if rewire else np.delete(other, slot))):
        raise ValueError("intervention requires a single named slot")
    base = (x @ keep["U"].T) @ keep["W"].T
    actual = (x @ swap["U"].T) @ swap["W"].T
    if any(s.shape != (len(x), k) or not np.isfinite(s).all() for s in (base, actual)):
        raise ValueError("invalid model scores")
    removed = np.outer(x @ keep["U"][slot], keep["W"][:, slot])
    inserted = (np.zeros_like(base) if rewire else
                np.outer(x @ swap["U"][slot], swap["W"][:, slot]))
    result = {}
    for name, mask, opposite in (("old", y < n_old, slice(n_old, None)),
                                 ("new", y >= n_old, slice(None, n_old))):
        if mask.any():
            result[name] = _group(base[mask], actual[mask], removed[mask], inserted[mask],
                                  y[mask], classes, opposite, n_old)
    return result
