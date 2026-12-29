"""P5, per-class batched FP64 G3. Only the prescribed random streams run on host.

The first two axes of a covariance batch are class and mixture component.
Candidate scores never call fit_birth, nor do they draw independent samples.
"""
import logging
import math
from collections import defaultdict

import numpy as np
import torch

from utils.cer_proxy_device import host, tensor
from utils.cer_proxy_gmpa import VIEW_KEYS


def _hot(labels):
    return (labels[..., None] == torch.arange(3, device=labels.device)).double()


def _initial_centers(x, seeds):
    """One greedy k-means++ start, 2+floor(log(3)) trials per added center."""
    size, n, _ = x.shape
    first = np.empty(size, np.int64)
    draws = np.empty((size, 2, 3))
    probabilities = np.full(n, 1./n)
    for i, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        first[i] = rng.choice(n, p=probabilities)
        draws[i] = rng.uniform(size=(2, 3))
    batch = torch.arange(size, device=x.device)
    centers = [x[batch, tensor(first, x.device, torch.long)]]
    nearest = (x - centers[0][:, None]).square().sum(-1)
    # Deterministic inclusive prefix sums for the small per-class sampling CDF.
    prefix = torch.ones((n, n), dtype=x.dtype, device=x.device).triu()
    for uniforms in tensor(draws, x.device).unbind(1):
        target = uniforms * nearest.sum(1, keepdim=True)
        ids = torch.searchsorted(nearest @ prefix, target).clamp_max(n - 1)
        candidates = x[batch[:, None], ids]
        costs = (x[:, None] - candidates[:, :, None]).square().sum(-1)
        costs = torch.minimum(costs, nearest[:, None])
        chosen = costs.sum(-1).argmin(1)
        centers.append(candidates[batch, chosen])
        nearest = costs[batch, chosen]
    return torch.stack(centers, 1)


def _assign(x, centers):
    return (centers.square().sum(-1)[:, None] - 2*(x @ centers.transpose(1, 2))).argmin(-1)


def _lloyd_update(x, centers, labels):
    membership = _hot(labels)
    total = membership.transpose(1, 2) @ x
    counts = membership.sum(1)
    # Empty clusters take distinct farthest points unless the residual is zero.
    # Stable sample order resolves exact ties without a floating point scatter.
    missing = counts == 0
    if missing.any():
        residual = (x - membership @ centers).square().sum(-1)
        farthest = torch.argsort(residual, dim=1, descending=True, stable=True)
        indices = farthest.gather(1, (missing.long().cumsum(1)-1).clamp_min(0))
        move = missing & (residual.amax(1, keepdim=True) > 0.)
        batch = torch.arange(len(x), device=x.device)[:, None]
        picked = x[batch, indices] * move[..., None]
        sources = membership[batch, indices] * move[..., None]
        total += picked - sources.transpose(1, 2) @ picked
        counts += move.double() - sources.sum(1)
    new = total / counts.clamp_min(1.)[..., None]
    largest = new[torch.arange(len(x), device=x.device), counts.argmax(1)]
    return torch.where((counts > 0)[..., None], new, largest[:, None])


def _kmeans(x, seeds):
    tol = x.var(1, unbiased=False).mean(1)*1e-4
    x = x - x.mean(1, keepdim=True)
    centers = _initial_centers(x, seeds)
    prev = torch.full(x.shape[:2], -1, dtype=torch.long, device=x.device)
    done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for _ in range(300):
        labels = _assign(x, centers)
        update = _lloyd_update(x, centers, labels)
        shift = (update-centers).square().sum((1, 2))
        centers = torch.where(done[:, None, None], centers, update)
        done |= (prev == labels).all(1) | (shift <= tol)
        if done.all():
            break
        prev = labels
    return _assign(x, centers)


def _maximize(x, resp, initial=False):
    mass = resp.sum(1) + 10*torch.finfo(x.dtype).eps
    means = (resp.transpose(1, 2) @ x) / mass[..., None]
    delta = x[:, None] - means[:, :, None]
    cov = (delta.transpose(-2, -1)*resp.transpose(1, 2)[:, :, None]) @ delta
    cov.div_(mass[..., None, None])
    cov.diagonal(dim1=-2, dim2=-1).add_(1e-6)
    weights = mass / (x.shape[1] if initial else mass.sum(1, keepdim=True))
    return weights, means, cov


def _cholesky(cov):
    factors, info = torch.linalg.cholesky_ex(cov)
    if (info != 0).any():
        raise ValueError("P5 covariance is not positive definite")
    return factors


def _expect(x, weights, means, cov):
    # Solve L z = x-mu instead of forming inverse covariance or whitening on host.
    factors = _cholesky(cov)
    delta = x[:, None] - means[:, :, None]
    z = torch.linalg.solve_triangular(factors, delta.transpose(-2, -1), upper=False)
    half_logdet = factors.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    logp = (weights.log()-half_logdet)[..., None] - .5*(
        x.shape[-1]*math.log(2*math.pi) + z.square().sum(-2))
    norm = torch.logsumexp(logp, dim=1)
    resp = (logp-norm[:, None]).exp().transpose(1, 2)
    return norm.mean(1), resp


def _fit_batch(x, seeds):
    params = _maximize(x, _hot(_kmeans(x, seeds)), initial=True)
    last = x.new_full((len(x),), -math.inf)
    iterations = torch.zeros(len(x), dtype=torch.long, device=x.device)
    for i in range(1, 101):
        lower, resp = _expect(x, *params)
        update = _maximize(x, resp)
        live = iterations == 0
        # The M-step of the first converged iteration belongs to the final model.
        params = tuple(torch.where(live.view(-1, *([1]*(v.ndim-1))), v, old)
                       for old, v in zip(params, update))
        iterations.masked_fill_(live & ((lower-last).abs() < .001), i)
        if (iterations > 0).all():
            break
        last = lower
    else:
        raise RuntimeError("G3 GMM did not converge")
    _, resp = _expect(x, *params)
    if not torch.isfinite(resp).all():
        raise ValueError("non-finite G3 probabilities")
    hard = _hot(resp.argmax(2)).sum(1).long()
    squares = resp.square().sum(1)
    ess = torch.where(squares > 0, resp.sum(1).square()/squares, 0.)
    weights, means, cov = params
    return dict(weights=weights, means=means, covariances=cov, hard=hard, ess=ess,
                iterations=iterations)


def _supported(x, labels, t, seed):
    pending = np.arange(len(labels), dtype=np.int64)
    for attempt in range(6):
        seeds = []
        for c in labels[pending]:
            stream = [seed, t, int(c), 0] if not attempt else [seed, t, int(c), 2, attempt]
            seeds.append(int(np.random.SeedSequence(stream).generate_state(1)[0]))
        indices = tensor(pending, x.device, torch.long)
        values = _fit_batch(x if not attempt else x[indices], seeds)
        values.update(attempt=torch.full_like(indices, attempt),
                      fit_seed=tensor(np.array(seeds, np.int64), x.device, torch.long))
        if not attempt:
            fitted = values
        else:
            for name, value in values.items():
                fitted[name].index_copy_(0, indices, value)
        bad = ((values["hard"] < 2) | (values["ess"] < 2)).any(1)
        rejected = host(bad)
        if not rejected.any():
            return fitted
        for row in np.flatnonzero(rejected):
            logging.warning("P5 task=%d class=%d attempt=%d seed=%d hard=%s ESS=%s",
                            t, labels[pending[row]], attempt, seeds[row],
                            host(values["hard"][row]), host(values["ess"][row]))
        pending = pending[rejected]
    raise ValueError(f"G3 task={t} classes={labels[pending]}: insufficient support after 6 attempts")


@torch.no_grad()
def fit_birth(x, y, t, seed, chunk=8):
    """Batches of classes with equal population, retaining original within-class order."""
    if (x.ndim != 2 or not x.numel() or x.dtype != torch.float64 or y.dtype != torch.long
            or y.device != x.device or y.shape != (len(x),) or chunk < 1
            or not ((x.norm(dim=1)-1).abs() <= 2e-7).all()):
        raise ValueError("expected unit FP64 training features and integer birth labels")
    labels, count = torch.unique(y, sorted=True, return_counts=True)
    ids, sizes = host(torch.stack((labels, count)))
    if ids[0] < 0 or np.any(np.diff(ids) != 1) or min(sizes) < 6:
        raise ValueError("P5 requires contiguous birth labels and at least six rows per class")
    parts = x[torch.argsort(y, stable=True)].split(sizes.tolist())
    groups = defaultdict(list)
    for index, n in enumerate(sizes):
        groups[n].append(index)
    results = [None]*len(ids)
    for group in groups.values():
        for start in range(0, len(group), chunk):
            idx = group[start:start+chunk]
            fitted = _supported(torch.stack([parts[i] for i in idx]), ids[idx], t, seed)
            for j, index in enumerate(idx):
                results[index] = {k: v[j] for k, v in fitted.items()}
    view = {k: torch.stack([r[k] for r in results]) for k in results[0]}
    view["labels"] = labels
    _check(view)
    return view


def _check(view):
    if set(view) != VIEW_KEYS or any(not torch.is_tensor(a) for a in view.values()):
        raise ValueError("unexpected P5 view")
    labels, means = view["labels"], view["means"]
    if labels.ndim != 1 or not labels.numel() or means.ndim != 3 or not means.numel():
        raise ValueError("invalid P5 labels or means")
    n, d = len(labels), means.shape[-1]
    shapes = dict(labels=(n,), weights=(n, 3), means=(n, 3, d), covariances=(n, 3, d, d),
                  hard=(n, 3), ess=(n, 3), attempt=(n,), fit_seed=(n,), iterations=(n,))
    integers = ("labels", "iterations", "hard", "attempt", "fit_seed")
    for key, a in view.items():
        dtype = torch.long if key in integers else torch.float64
        if a.shape != shapes[key] or a.dtype != dtype or a.device != labels.device:
            raise ValueError(f"invalid P5 field: {key}")
    valid = [torch.isfinite(a).all() for k, a in view.items()
             if a.is_floating_point() and k != "covariances"]
    for cov in view["covariances"].split(8):
        valid.append(torch.isfinite(cov).all())
        valid.append(torch.isclose(cov, cov.transpose(-1, -2), atol=1e-12, rtol=1e-12).all())
    valid.extend([(labels >= 0).all(), (labels.diff() == 1).all(),
                  (view["weights"] > 0).all(), ((view["weights"].sum(1)-1).abs() <= 2e-12).all(),
                  (view["hard"] >= 2).all(), (view["ess"] >= 2).all(),
                  (view["attempt"] >= 0).all(), (view["attempt"] <= 5).all(),
                  (view["iterations"] >= 1).all(), (view["iterations"] <= 100).all(),
                  (view["fit_seed"] >= 0).all(), (view["fit_seed"] < 2**32).all()])
    if not torch.stack(valid).all():
        raise ValueError("invalid P5 weights, covariance or fit diagnostics")


def validate_view(view):
    _check(view)
    for cov in view["covariances"].split(8):
        _cholesky(cov)


def _draw(labels, weights, dimension, count, t, seed, device):
    # Keep PCG64, NumPy's exact multinomial and shuffle in the historical stream.
    # Pad component-specific white noise only within this class block.
    rngs = [np.random.default_rng([seed, t, int(c), 1]) for c in labels]
    sizes = [rng.multinomial(count, prob) for rng, prob in zip(rngs, weights)]
    height = max(max(ns) for ns in sizes)
    noise = np.zeros((len(labels), 3, height, dimension), np.float64)
    picks = np.empty((len(labels), count), np.int64)
    for i, (rng, ns) in enumerate(zip(rngs, sizes)):
        for k, size in enumerate(ns):
            noise[i, k, :size] = rng.standard_normal((size, dimension))
        order = np.concatenate([k*height + np.arange(size) for k, size in enumerate(ns)])
        rng.shuffle(order)
        picks[i] = order
    return tensor(noise, device), tensor(picks, device, torch.long)


@torch.no_grad()
def sample_fixed(view, t, seed, count, chunk=8):
    """One paired draw, including the original FP32 row round-trip before normalization."""
    _check(view)
    if not isinstance(count, (int, np.integer)) or count < 1 or chunk < 1:
        raise ValueError("expected positive sample count and class chunk")
    labels, weights = host(view["labels"]), host(view["weights"])
    dev = view["labels"].device
    rows = []
    for start in range(0, len(labels), chunk):
        sl = slice(start, start+chunk)
        means = view["means"][sl]
        chol = _cholesky(view["covariances"][sl])
        white, picks = _draw(labels[sl], weights[sl], means.shape[-1], count, t, seed, dev)
        values = (white @ chol.transpose(-1, -2)) + means[:, :, None]
        batch = torch.arange(len(means), device=dev)
        rows.append(values.flatten(1, 2)[batch[:, None], picks].float())
    x = torch.cat(rows).flatten(0, 1).double()
    norms = x.norm(dim=-1, keepdim=True)
    if not ((norms > 1e-14) & torch.isfinite(norms)).all():
        raise ValueError("invalid P5 draw")
    return x/norms, view["labels"].repeat_interleave(int(count))
