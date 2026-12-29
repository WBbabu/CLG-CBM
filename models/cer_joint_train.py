"""Stage-one common trajectory and paired refits. No access to historical samples.

The only history inputs are inherited parameters, named text axes, and one
unnormalized arithmetic mean per old class, in classifier row order.
"""
import numpy as np

from utils.cer_statistics import unit_rows


L1 = 0.00099
L2 = 0.00001
BATCH = 64
LR = 0.001


def _inputs(U, W, T, n_old_axes, x, y, old_means):
    U, W, T, x, old = (np.asarray(a, np.float64) for a in (U, W, T, x, old_means))
    y = np.asarray(y)
    if any(a.ndim != 2 or not np.isfinite(a).all() for a in (U, W, T, x, old)):
        raise ValueError("expected finite training matrices")
    k, s = W.shape
    if (not s or k < 2 or not isinstance(n_old_axes, (int, np.integer))
            or not 0 <= n_old_axes <= s or len(U) != s or U.shape != T.shape
            or not len(x) or x.shape[1] != U.shape[1] or old.shape[1] != U.shape[1]
            or y.shape != (len(x),) or y.dtype.kind not in "iu"
            or not np.array_equal(np.unique(y), np.arange(len(old), k))):
        raise ValueError("invalid axes, classes or current-only labels")
    for a in (U, T, x):
        if not np.allclose(np.linalg.norm(a, axis=1), 1., atol=1e-6, rtol=0.):
            raise ValueError("visual, concept and text directions must be unit rows")
    if np.any(np.linalg.norm(old, axis=1) > 1.000001):
        raise ValueError("invalid mean of unit features")
    # A uniform permutation samples examples, not classes. These multipliers
    # reduce to one for balanced data. Compute them once, never per mini-batch.
    y = y.astype(np.int64, copy=False)
    mass = len(x) / ((k - len(old)) * np.bincount(y)[y])
    return U, W, T, x, y, old, mass


def _ce(logits, labels):
    shifted = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    total = p.sum(axis=1)
    ids = np.arange(len(labels)), labels
    loss = np.log(total) - shifted[ids]
    p /= total[:, None]
    p[ids] -= 1.
    return loss, p


def _alignment(z, text):
    """Negative column cosine after cubing, and its derivative w.r.t. z."""
    a, b = z * z * z, text * text * text
    an, bn = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    invalid = np.flatnonzero((an == 0) | (bn == 0))
    if len(invalid):
        raise ValueError(f"zero cubic response on columns {invalid.tolist()}")
    a /= an
    b /= bn
    cosine = (a * b).sum(axis=0)
    return -cosine.mean(), 3 * z * z * (a * cosine - b) / (an * z.shape[1])


def _batch(U, W, T, x, y, old, mass):
    """Smooth part only. L1 is applied exactly once in the proximal step."""
    z = x @ U.T
    logits = z @ W.T
    loss, grad = _ce(logits, y)
    current_ce = loss @ mass / len(x)
    r = (len(W) - len(old)) / len(W)
    grad *= mass[:, None] * (r / len(x))
    dw = grad.T @ z + L2 * W
    du = (grad @ W).T @ x
    old_ce = None
    if len(old):
        z_old = old @ U.T
        old_losses, g_old = _ce(z_old @ W.T, np.arange(len(old)))
        old_ce = old_losses.mean()
        g_old /= len(W)
        dw += g_old.T @ z_old
        du += (g_old @ W).T @ old
    semantic, dz = _alignment(z, x @ T.T)
    return current_ce, old_ce, semantic, dw, du, dz.T @ x, logits


def _soft(values, threshold):
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.)


class _Adam:
    """Separate clocks: the CBL is not stepped in a head-only warm-up."""

    def __init__(self, param):
        self.m = np.zeros_like(param)
        self.v = np.zeros_like(param)
        self.n = 0

    def step(self, param, grad, rate, *, sparse):
        self.n += 1
        self.m *= .9
        self.m += .1 * grad
        self.v *= .999
        self.v += .001 * grad * grad
        m = self.m / (1 - .9 ** self.n)
        step = rate / (np.sqrt(self.v / (1 - .999 ** self.n)) + 1e-8)
        trial = param - step * m
        if sparse:
            if not np.isfinite(trial).all():
                raise FloatingPointError("nonfinite classifier step")
            return _soft(trial, step * L1)
        return unit_rows(trial)


def _lr(epoch, epochs, fixed):
    if not fixed:
        return LR
    milestones = (45, 60, 75) if epochs == 90 else (30, 40, 50)
    return LR * .1 ** sum(epoch > m for m in milestones)


def _response_gradient(U, x, y, old, k):
    sums = np.zeros((k, U.shape[1]))
    sums[:len(old)] = old
    np.add.at(sums, y, x)
    sums[len(old):] /= np.bincount(y)[len(old):, None]
    return ((sums.mean(axis=0) - sums) @ U.T) / k


def _axes(U, W, T, du, ds, cols):
    if not len(U[cols]):
        return None
    cosine = np.sum(U[cols] * T[cols], axis=1)
    angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    return dict(count=len(angle), mean_deg=float(angle.mean()), max_deg=float(angle.max()),
                active=int(np.count_nonzero(W[:, cols])),
                empty_cols=int(np.sum(~W[:, cols].any(axis=0))),
                classification_grad=float(np.linalg.norm(du[cols])),
                alignment_grad=float(np.linalg.norm(ds[cols])))


def diagnostics(U, W, T, n_old_axes, x, y, old_means):
    """Measure a deterministic full objective, independent of Adam state.

    Cubic alignment is batch-dependent. Use fixed contiguous blocks and
    sample-count weighting. The CE and elastic net are exact full objectives.
    """
    U, W, T, x, y, old, mass = _inputs(U, W, T, n_old_axes, x, y, old_means)
    dw, du, ds = np.zeros_like(W), np.zeros_like(U), np.zeros_like(U)
    logits = np.empty((len(x), len(W)))
    current_ce, semantic = 0., 0.
    above = np.zeros_like(W)
    for start in range(0, len(x), BATCH):
        sl = slice(start, start + BATCH)
        cur, old_ce, sem, gw, gu, gs, pred = _batch(U, W, T, x[sl], y[sl], old, mass[sl])
        fraction = len(pred) / len(x)
        current_ce += fraction * cur
        semantic += fraction * sem
        dw += fraction * gw
        du += fraction * gu
        ds += fraction * gs
        logits[sl] = pred
        above += fraction * (np.abs(gw) > L1)

    k, h = len(W), len(old)
    ce = current_ce if not h else ((k - h) * current_ce + h * old_ce) / k
    penalty = L1 * np.abs(W).sum() + .5 * L2 * np.sum(W * W)
    # A fixed reference step measures stationarity even after LR decay.
    rw = (W - _soft(W - LR * dw, LR * L1)) / LR
    ru = (U - unit_rows(U - LR * (du + ds))) / LR
    residual = np.hypot(np.linalg.norm(rw), np.linalg.norm(ru))
    denom = np.linalg.norm(du) * np.linalg.norm(ds)
    full_above = np.abs(dw) > L1
    zero_grad = _response_gradient(U, x, y, old, k)
    zero_row_max = np.abs(zero_grad).max(axis=1)
    active = W != 0.
    row_stats = {}
    for name, part in (("old", slice(None, h)), ("new", slice(h, None))):
        if len(active[part]):
            row_stats[name] = dict(
                empty=int(np.sum(~active[part].any(axis=1))),
                active=int(active[part].sum()),
                on_new_axes=int(active[part, n_old_axes:].sum()),
                beyond_l1=int(full_above[part].sum()),
                unopened=int((~active[part] & full_above[part]).sum()),
                smooth_gradient=float(np.linalg.norm(dw[part])))
    answer = logits.argmax(axis=1)
    true_score = logits[np.arange(len(y)), y].copy()
    confidence = 1. / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
    within = int(np.sum(logits[:, h:].argmax(axis=1) + h == y))
    logits[np.arange(len(y)), y] = -np.inf
    margin = true_score - logits.max(axis=1)
    if not np.isfinite([ce + semantic + penalty, residual]).all():
        raise FloatingPointError("nonfinite common objective or gradient mapping")
    return dict(
        objective=float(ce + semantic + penalty), current_ce=float(current_ce), rows=row_stats,
        old_ce=None if not h else float(old_ce), semantic=float(semantic), penalty=float(penalty),
        w_grad=float(np.linalg.norm(dw)), u_grad=float(np.linalg.norm(du + ds)),
        ce_w_grad=float(np.linalg.norm(dw - L2 * W)),
        ce_u_grad=float(np.linalg.norm(du)), semantic_grad=float(np.linalg.norm(ds)),
        grad_cosine=float(np.sum(du * ds) / denom) if denom else None,
        prox_residual=float(residual), prox_w=float(np.linalg.norm(rw)),
        projected_u=float(np.linalg.norm(ru)), active=int(active.sum()),
        empty_rows=int(np.sum(~active.any(axis=1))), empty_cols=int(np.sum(~active.any(axis=0))),
        old_row_density=float(active[:h].mean()) if h else None,
        new_row_density=float(active[h:].mean()), n_new_samples=len(x),
        correct=int(np.sum(answer == y)), no=int(np.sum(answer < h)), within_correct=within,
        min_margin=float(margin.min()), max_margin=float(margin.max()),
        max_confidence=float(confidence.max()), zero_head_row_max=zero_row_max.tolist(),
        zero_head_stationary=bool(zero_row_max.max() <= L1),
        zero_head_above=int(np.sum(np.abs(zero_grad) > L1)),
        response_threshold=float(k * L1), full_above_frac=float(full_above.mean()),
        batch_above_frac=float(above.mean()),
        batch_threshold_disagreement=float(np.where(full_above, 1 - above, above).mean()),
        inactive_violations=int(np.sum(~active & full_above)),
        old_axes=_axes(U, W, T, du, ds, slice(None, n_old_axes)),
        new_axes=_axes(U, W, T, du, ds, slice(n_old_axes, None)))


def fit_block(U, W, T, n_old_axes, x, y, old_means, epochs, seed, *, fixed=False, checkpoints=()):
    """One fresh optimizer per search, fixed-vocabulary run or paired probe.

    Return snapshots without modifying caller state. A longer probe with the
    same seed and fixed=False preserves the entire shorter trajectory prefix.
    """
    U, W, T, x, y, old, mass = _inputs(U, W, T, n_old_axes, x, y, old_means)
    save = set(checkpoints) | {epochs}
    if epochs < 1 or any(not isinstance(i, (int, np.integer)) or not 0 <= i <= epochs for i in save):
        raise ValueError("invalid training checkpoints")
    optimizer_u, optimizer_w = _Adam(U), _Adam(W)
    rate = np.ones((len(U), 1))
    rate[:n_old_axes] = .1
    rng = np.random.default_rng(seed)
    snapshots = {}
    opened = closed = 0
    for epoch in range(epochs + 1):
        lr = _lr(epoch, epochs, fixed)
        if epoch:
            order = rng.permutation(len(x))
            for start in range(0, len(x), BATCH):
                idx = order[start:start + BATCH]
                _, _, _, dw, du, ds, _ = _batch(U, W, T, x[idx], y[idx], old, mass[idx])
                updated = optimizer_w.step(W, dw, lr, sparse=True)
                opened += int(np.sum((W == 0.) & (updated != 0.)))
                closed += int(np.sum((W != 0.) & (updated == 0.)))
                W = updated
                if fixed or epoch > 1:
                    U = optimizer_u.step(U, du + ds, rate * lr, sparse=False)
        if epoch in save:
            metrics = diagnostics(U, W, T, n_old_axes, x, y, old)
            metrics.update(epoch=int(epoch), lr=lr, head_steps=optimizer_w.n,
                           cbl_steps=optimizer_u.n, opened=opened, closed=closed)
            snapshots[epoch] = (U.copy(), W.copy(), metrics)
    return snapshots


def l1_scale_audit():
    """Controlled 512-D example. Hold the class-specific response at 0.06.

    Each of 10K named slots has a class-specific coordinate and a component
    orthogonal to all examples. This is a mathematical stress test, not an
    estimate of the response distribution of CLIP.
    """
    results = []
    for k in (25, 50, 75, 100):
        x = np.eye(k, 512)
        axes = .06 * np.repeat(x, 10, axis=0)
        theta = np.arange(len(axes)) * (2 * np.pi / len(axes))
        axes[:, -2:] = np.sqrt(1 - .06 ** 2) * np.column_stack((np.cos(theta), np.sin(theta)))
        grad = _response_gradient(axes, x, np.arange(k), np.empty((0, 512)), k)
        head = np.zeros_like(grad)
        trial = _Adam(head).step(head, grad, LR, sparse=True)
        results.append(dict(classes=k, axes=len(axes), response_threshold=k * L1,
                            max_abs_grad=float(np.abs(grad).max()),
                            zero_head_stationary=bool(np.abs(grad).max() <= L1),
                            opened=int(np.count_nonzero(trial))))
    return results
