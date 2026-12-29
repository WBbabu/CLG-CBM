"""FP64 tensor implementation of the stage-I optimization problem.

U, W and text axes carry an independent leading branch dimension. Only
current observations and P1 means are shared. Explicit derivatives let us
reuse logits and expose both parts of dU at deterministic audit checkpoints.
"""
import numpy as np
import torch

from models.cer_joint_train import BATCH, L1, L2, LR, _lr
from utils.cer_proxy_device import host, tensor


def _norm(a):
    return torch.linalg.vector_norm(a, dim=(-2, -1))


def _soft(a, threshold):
    return a.sign() * (a.abs()-threshold).clamp_min_(0.)


def _project(a, stationary):
    # Invalid steps propagate to the next mandatory checkpoint, including
    # the final step. No host-side predicate in the mini-batch hot path.
    r = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    projected = a / r.masked_fill_(r <= 1.e-14, float("nan"))
    # Re-normalizing an exact, stationary text row can create a perturbation
    # that a later Adam step amplifies. Only bypass an FP64 identity operation.
    unit = (r-1.).abs() <= 32*torch.finfo(a.dtype).eps
    return torch.where(stationary[..., None] & unit, a, projected)


class _Adam:
    """Adam's diagonal step is also the elementwise L1 threshold multiplier."""

    def __init__(self, param):
        self.m = torch.zeros_like(param)
        self.v = torch.zeros_like(param)
        self.n = 0

    def step(self, param, grad, rate, *, sparse, aligned=None):
        self.n += 1
        self.m.mul_(.9).add_(grad, alpha=.1)
        self.v.mul_(.999).addcmul_(grad, grad, value=.001)
        m = self.m / (1 - .9**self.n)
        a = rate / (torch.sqrt(self.v / (1 - .999**self.n)) + 1.e-8)
        trial = param - a * m
        if sparse:
            return _soft(trial, a * L1)
        stationary = aligned & (self.m == 0).all(-1) & (self.v == 0).all(-1)
        return _project(trial, stationary)


def _inputs(U, W, T, n_old_axes, x, y, old):
    values = U, W, T, x, old
    if (any(a.device != x.device or a.dtype != torch.float64 for a in values)
            or y.device != x.device or y.dtype != torch.long
            or U.ndim != 3 or W.ndim != 3 or x.ndim != 2 or old.ndim != 2):
        raise ValueError("expected same-device FP64 matrices and int64 labels")
    p, k, s = W.shape
    h = len(old)
    if (not p or not s or not 0 <= h < k or k < 2 or not len(x)
            or not isinstance(n_old_axes, (int, np.integer)) or not 0 <= n_old_axes <= s
            or U.shape != (p, s, x.shape[1]) or T.shape != U.shape
            or y.shape != (len(x),) or old.shape[1] != x.shape[1]):
        raise ValueError("invalid shape or split")
    # The selector avoids CUDA atomics in class sums. Labels are checked before
    # they are ever used as indices. No count is estimated within a mini-batch.
    selector = (y[:, None] == torch.arange(k, device=x.device)).double()
    counts = selector.sum(0)
    checks = [torch.isfinite(a).all() for a in values]
    checks.extend(((torch.linalg.vector_norm(a, dim=-1)-1.).abs() <= 1.e-6).all()
                  for a in (U, T, x))
    checks += [(torch.linalg.vector_norm(old, dim=1) <= 1.000001).all(),
               (y >= h).all(), (y < k).all(), (counts[h:] > 0).all()]
    if not host(torch.stack(checks)).all():
        raise ValueError("invalid unit axes, current-only labels or historical means")
    mass = len(x) / ((k-h)*counts.index_select(0, y))
    target = x @ T.transpose(-1, -2)
    target = target * target * target
    return selector, mass, target


def _batch(U, W, x, target, selector, old, old_selector, mass, *, report, aligned):
    """Class-balanced CE over current images and old means, plus cubic alignment."""
    n, k, h = len(x), W.shape[1], len(old)
    f = torch.cat((x, old), 0) if h else x
    rows = torch.cat((selector, old_selector), 0) if h else selector
    z = f @ U.transpose(-1, -2)
    logits = z @ W.transpose(-1, -2)
    g = logits.softmax(-1) - rows
    g[:, :n].mul_(mass[None, :, None] * ((k-h)/(k*n)))
    if h:
        g[:, n:].div_(k)
    dw = g.transpose(-1, -2) @ z + L2 * W

    cur = z[:, :n]
    a = cur * cur * cur
    an = torch.linalg.vector_norm(a, dim=1, keepdim=True)
    bn = torch.linalg.vector_norm(target, dim=1, keepdim=True)
    a = a / an
    b = target / bn
    cos = (a * b).sum(1, keepdim=True)
    dz = (3 * cur * cur) * (a * cos - b) / (an * cur.shape[-1])
    # At U == T, d cos(z^3, z^3)/dz is exactly zero for a nonzero
    # response. Never mask the CE term, even for a very small connection.
    dz.masked_fill_(aligned[:, None] & (an > 0) & (bn > 0), 0.)
    dc = g @ W
    if not report:
        # One shared GEMM for dU. A zero norm must also be caught in the
        # classifier-only warm-up where dU itself will not be used.
        dc[:, :n].add_(dz)
        return dw, dc.transpose(-1, -2) @ f, ((an == 0) | (bn == 0)).flatten(1).any(1)
    losses = -(logits.log_softmax(-1)*rows).sum(-1)
    return ((losses[:, :n] * mass).mean(1), losses[:, n:].mean(1) if h else None,
            -cos.mean((1, 2)), dw, dc.transpose(-1, -2) @ f,
            dz.transpose(-1, -2) @ x, logits[:, :n])


def _zero_gradient(U, x, selector, old):
    h = len(old)
    new = selector[:, h:]
    means = torch.cat((old, (new.T @ x) / new.sum(0)[:, None]))
    return ((means.mean(0) - means) @ U.transpose(-1, -2)) / len(means)


def _axes(U, W, T, du, ds, part):
    columns = U[:, part]
    if not columns.shape[1]:
        return None
    theta = torch.rad2deg((columns*T[:, part]).sum(-1).clamp(-1., 1.).acos())
    active = W[:, :, part] != 0.
    return dict(count=columns.shape[1], mean_deg=theta.mean(1), max_deg=theta.amax(1),
                active=active.sum((1, 2)), empty_cols=(~active.any(1)).sum(1),
                classification_grad=_norm(du[:, part]), alignment_grad=_norm(ds[:, part]))


def _reports(record):
    """Batch all checkpoint counters and measurements into a single host copy."""
    arrays = []

    def collect(row):
        for value in row.values():
            if isinstance(value, dict):
                collect(value)
            elif isinstance(value, torch.Tensor):
                arrays.append(value.reshape(len(value), -1).double())

    collect(record)
    packed = host(torch.cat(arrays, dim=1))
    if not np.isfinite(packed).all():
        raise FloatingPointError("nonfinite checkpoint or zero cubic response")

    def unpack(row, values):
        result = {}
        for key, value in row.items():
            if isinstance(value, dict):
                result[key] = unpack(value, values)
            elif isinstance(value, torch.Tensor):
                if value.ndim == 2:
                    result[key] = [float(next(values)) for _ in range(value.shape[1])]
                else:
                    cast = bool if value.dtype == torch.bool else float if value.is_floating_point() else int
                    result[key] = cast(next(values))
            else:
                result[key] = value
        return result

    reports = [unpack(record, iter(row)) for row in packed]
    for entry in reports:
        if not entry.pop("alignment_defined"):
            raise ValueError("zero cubic response")
        if not entry.pop("nonzero_norms"):
            entry["grad_cosine"] = None
    return reports


def _diagnostics(U, W, n_old_axes, T, x, y, old, inputs, old_selector, **extra):
    selector, mass, target = inputs
    p, k, _ = W.shape
    dw = torch.zeros_like(W)
    du, ds = torch.zeros_like(U), torch.zeros_like(U)
    above = torch.zeros_like(W)
    logits = x.new_empty((p, len(x), k))
    current_ce, semantic = x.new_zeros(p), x.new_zeros(p)
    aligned = (U == T).all(-1)
    # Preserve the fixed contiguous alignment blocks and unequal last-block mass.
    for start in range(0, len(x), BATCH):
        sl = slice(start, start+BATCH)
        cur, old_ce, sem, gw, gu, gs, pred = _batch(
            U, W, x[sl], target[:, sl], selector[sl], old, old_selector, mass[sl],
            report=True, aligned=aligned)
        fraction = pred.shape[1] / len(x)
        current_ce.add_(cur, alpha=fraction)
        semantic.add_(sem, alpha=fraction)
        dw.add_(gw, alpha=fraction)
        du.add_(gu, alpha=fraction)
        ds.add_(gs, alpha=fraction)
        logits[:, sl] = pred
        above.add_((gw.abs() > L1).double(), alpha=fraction)

    h = len(old)
    ce = current_ce if not h else ((k-h)*current_ce + h*old_ce)/k
    penalty = L1*W.abs().sum((1, 2)) + .5*L2*W.square().sum((1, 2))
    rw = _norm((W - _soft(W - LR*dw, LR*L1)) / LR)
    stationary = aligned & ((du+ds) == 0).all(-1)
    ru = _norm((U - _project(U - LR*(du+ds), stationary)) / LR)
    residual = torch.hypot(rw, ru)
    denom = _norm(du) * _norm(ds)
    full = dw.abs() > L1
    zero = _zero_gradient(U, x, selector, old)
    row_max = zero.abs().amax(2)
    active = W != 0.
    rows = {}
    for name, sl in (("old", slice(None, h)), ("new", slice(h, None))):
        if active[:, sl].shape[1]:
            part = active[:, sl]
            rows[name] = dict(
                empty=(~part.any(2)).sum(1), active=part.sum((1, 2)),
                on_new_axes=part[:, :, n_old_axes:].sum((1, 2)),
                beyond_l1=full[:, sl].sum((1, 2)),
                unopened=(~part & full[:, sl]).sum((1, 2)),
                smooth_gradient=_norm(dw[:, sl]))
    answer = logits.argmax(-1)
    margin = (logits*selector).sum(-1) - logits.masked_fill(selector.bool(), -torch.inf).amax(-1)
    confidence = logits.softmax(-1).amax((1, 2))
    return _reports(dict(
        objective=ce+semantic+penalty, current_ce=current_ce, rows=rows, old_ce=old_ce,
        semantic=semantic, penalty=penalty, w_grad=_norm(dw), u_grad=_norm(du+ds),
        ce_w_grad=_norm(dw - L2*W), ce_u_grad=_norm(du), semantic_grad=_norm(ds),
        nonzero_norms=denom != 0., grad_cosine=(du*ds).sum((1, 2))/denom.masked_fill(denom == 0., 1.),
        prox_residual=residual, prox_w=rw, projected_u=ru,
        active=active.sum((1, 2)), empty_rows=(~active.any(2)).sum(1),
        empty_cols=(~active.any(1)).sum(1),
        old_row_density=active[:, :h].double().mean((1, 2)) if h else None,
        new_row_density=active[:, h:].double().mean((1, 2)), n_new_samples=len(x),
        correct=(answer == y).sum(1), no=(answer < h).sum(1),
        within_correct=(logits[:, :, h:].argmax(-1) + h == y).sum(1),
        min_margin=margin.amin(1), max_margin=margin.amax(1), max_confidence=confidence,
        zero_head_row_max=row_max, zero_head_stationary=row_max.amax(1) <= L1,
        zero_head_above=(zero.abs() > L1).sum((1, 2)), response_threshold=k*L1,
        full_above_frac=full.double().mean((1, 2)), batch_above_frac=above.mean((1, 2)),
        batch_threshold_disagreement=torch.where(full, 1.-above, above).mean((1, 2)),
        inactive_violations=(~active & full).sum((1, 2)),
        old_axes=_axes(U, W, T, du, ds, slice(None, n_old_axes)),
        new_axes=_axes(U, W, T, du, ds, slice(n_old_axes, None)), **extra))


@torch.no_grad()
def diagnostics(U, W, T, n_old_axes, x, y, old_means):
    U, W, T = U[None], W[None], T[None]
    inputs = _inputs(U, W, T, n_old_axes, x, y, old_means)
    labels = torch.eye(W.shape[1], device=W.device, dtype=W.dtype)[:len(old_means)]
    return _diagnostics(U, W, n_old_axes, T, x, y, old_means, inputs, labels,
                        alignment_defined=True)[0]


@torch.no_grad()
def fit_pack(U, W, T, n_old_axes, x, y, old_means, epochs, seed,
             *, fixed=False, checkpoints=(), probes=False):
    inputs = _inputs(U, W, T, n_old_axes, x, y, old_means)
    selector, mass, target = inputs
    save = set(checkpoints) | {epochs}
    if epochs < 1 or any(not isinstance(i, (int, np.integer)) or not 0 <= i <= epochs for i in save):
        raise ValueError("invalid training checkpoints")
    p, k, s = W.shape
    old_selector = torch.eye(k, device=W.device, dtype=W.dtype)[:len(old_means)]
    opt_u, opt_w = _Adam(U), _Adam(W)
    rate = U.new_ones((s, 1))
    rate[:n_old_axes] = .1
    # Preserve the registered NumPy stream, with only one order transfer per block.
    rng = np.random.default_rng(seed)
    order = tensor(np.stack([rng.permutation(len(x)) for _ in range(epochs)]), x.device, torch.long)
    path = {}
    opened = torch.zeros(p, device=W.device, dtype=torch.long)
    closed = torch.zeros_like(opened)
    if probes:
        # A reset column can open and close between two saved epochs.
        column_steps = torch.zeros((p, s), device=W.device, dtype=torch.long)
    valid = torch.ones(p, device=W.device, dtype=torch.bool)
    for epoch in range(epochs+1):
        lr = _lr(epoch, epochs, fixed)
        if epoch:
            for indices in order[epoch-1].split(BATCH):
                aligned = (U == T).all(-1)
                dw, du, bad = _batch(U, W, x.index_select(0, indices), target.index_select(1, indices),
                                     selector.index_select(0, indices), old_means, old_selector,
                                     mass.index_select(0, indices), report=False, aligned=aligned)
                valid.logical_and_(~bad)
                updated = opt_w.step(W, dw, lr, sparse=True)
                opened.add_(((W == 0.) & (updated != 0.)).sum((1, 2)))
                closed.add_(((W != 0.) & (updated == 0.)).sum((1, 2)))
                W = updated
                if probes:
                    column_steps.add_((W != 0.).any(1))
                if fixed or epoch > 1:
                    U = opt_u.step(U, du, rate*lr, sparse=False, aligned=aligned)
        if epoch in save:
            # Probe diagnostics consume only first-epoch W. Keep the actual
            # prefix and avoid an unnecessary full diagnostic forward pass.
            if probes and epoch == 1:
                path[epoch] = (None, W.clone(), None)
                continue
            metrics = _diagnostics(U, W, n_old_axes, T, x, y, old_means, inputs, old_selector,
                                   alignment_defined=valid, epoch=int(epoch), lr=lr,
                                   head_steps=opt_w.n, cbl_steps=opt_u.n, opened=opened, closed=closed,
                                   **({"column_steps": column_steps} if probes else {}))
            path[epoch] = (U.clone(), W.clone(), metrics)
    return path


def fit_block(U, W, T, n_old_axes, x, y, old_means, epochs, seed, *, fixed=False, checkpoints=()):
    path = fit_pack(U[None], W[None], T[None], n_old_axes, x, y, old_means,
                    epochs, seed, fixed=fixed, checkpoints=checkpoints)
    return {e: (u[0], w[0], info[0]) for e, (u, w, info) in path.items()}


def l1_scale_audit(device):
    results = []
    for k in (25, 50, 75, 100):
        x = torch.eye(k, 512, dtype=torch.float64, device=device)
        axes = .06 * x.repeat_interleave(10, dim=0)
        theta = torch.arange(len(axes), dtype=x.dtype, device=device) * (2*torch.pi/len(axes))
        axes[:, -2:] = (1-.06**2)**.5*torch.stack((theta.cos(), theta.sin()), 1)
        grad = _zero_gradient(axes[None], x, x[:, :k], x[:0])[0]
        trial = _Adam(grad).step(torch.zeros_like(grad), grad, LR, sparse=True)
        value, opened = host(torch.stack((grad.abs().amax(), (trial != 0.).double().sum())))
        results.append(dict(classes=k, axes=len(axes), response_threshold=k*L1, max_abs_grad=float(value),
                            zero_head_stationary=bool(value <= L1), opened=int(opened)))
    return results
