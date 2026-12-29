"""Stage-I tensor proposals, conditional ranking audit and paired trial fits."""
from collections import Counter, defaultdict
import re

import numpy as np
import torch

from models.cer_proxy_torch_train import L1, fit_pack
from utils.cer_proxy_candidates import eligible as eligible
from utils.cer_proxy_device import host, tensor
from utils.cer_proxy_panel import _diversity, _slots


def _indices(ids, device):
    return tensor(ids, device, torch.long)


def add_words(pool, t, terms, text):
    """Mirror ConceptPool's lexical bookkeeping without converting axes to NumPy."""
    if not terms or len(terms) != len(text) or text.ndim != 2 or text.dtype != torch.float64:
        raise ValueError("unpaired text arrivals")
    first = []
    for i, (c, name, raw) in enumerate(terms):
        word = " ".join(raw.split())
        if not word:
            raise ValueError(f"empty concept for class {c}")
        key = word.casefold()
        if key not in pool.ids:
            pool.ids[key] = len(pool.records)
            pool.records.append(dict(id=len(pool.records), text=word, born=t, sources=[], flags=[]))
            first.append(i)
        row = pool.records[pool.ids[key]]
        row["sources"].append({"class": c, "task": t, "raw": raw})
        if re.search(r"\b" + re.escape(name.casefold()) + r"\b", key):
            row["flags"].append("source_class_name")
        if re.search(r"\b(smell|taste|sound|flavor|touch|scent)\w*\b", key):
            row["flags"].append("check_nonvisual")
        row["flags"] = sorted(set(row["flags"]))
    if first:
        fresh = text.index_select(0, _indices(first, text.device))
        length = torch.linalg.vector_norm(fresh, dim=1, keepdim=True)
        if not bool(host((torch.isfinite(length) & (length > 1.e-14)).all())):
            raise ValueError("invalid text axis")
        fresh = fresh / length
        pool.axes = fresh if pool.axes is None else torch.cat((pool.axes, fresh))
    if pool.axes is None:
        raise ValueError("empty concept pool")


def _selector(x, y, n, k):
    if y.shape != (len(x),) or y.device != x.device or y.dtype != torch.long:
        raise ValueError("incompatible training labels")
    labels = (y[:, None] == torch.arange(k, device=x.device)).double()
    counts = labels.sum(0)
    if not bool(host((y >= n).all() & (y < k).all() & (counts[n:] > 0).all())):
        raise ValueError("expected all and only arriving classes")
    return labels, counts


def extend(pool, allowed, x, y, old_means, previous):
    n = len(old_means)
    k = int(host(y.amax())) + 1
    if k <= n or k > n + len(x):
        raise ValueError("unexpected arrival order")
    labels, counts = _selector(x, y, n, k)
    means = torch.cat((old_means, (labels[:, n:].T @ x) / counts[n:, None]))
    old_ids = previous["active"] if n else np.empty(0, dtype=np.int64)
    free = np.setdiff1d(allowed, old_ids)
    need = 10*(k-n)
    if len(free) < need:
        raise ValueError("not enough distinct visible named concepts")
    axes = pool.axes.index_select(0, _indices(free, x.device))
    scores = means @ axes.T
    top, index = scores.topk(2, dim=0)
    classes = torch.arange(n, k, device=x.device)
    gain = scores[n:] - torch.where(classes[:, None] == index[0], top[1], top[0])
    # free is in increasing ID order. Only the first 'need' ranks per row
    # can be visited by the serial round-robin de-duplication protocol.
    leaders = torch.argsort(gain, dim=1, descending=True, stable=True)[:, :need]
    ranks = [iter(row) for row in free[host(leaders)]]
    chosen = {}
    for _ in range(10):
        for rank in ranks:
            chosen[next(i for i in rank if i not in chosen)] = None
    active = np.concatenate((old_ids, list(chosen)))
    U = pool.axes.index_select(0, _indices(active, x.device))
    W = U.new_zeros((k, len(active)))
    if n:
        U[:len(old_ids)] = previous["U"]
        W[:n, :len(old_ids)] = previous["W"]
    return U, W, active


def _winning_index(scores, order):
    return order.index_select(0, scores.index_select(1, order).argmax(1))


def predict(U, W, x, classes):
    labels = _indices(classes, x.device)
    idx = _winning_index((x @ U.T) @ W.T, labels.argsort())
    return labels.index_select(0, idx)


def current_guard(U, W, x, y, classes, n):
    labels = _indices(classes, x.device)
    scores = (x @ U.T) @ W.T
    pred = _winning_index(scores, labels.argsort())
    local = _winning_index(scores, labels[n:].argsort()+n)
    counts = host(torch.stack(((pred == y).sum(), (pred < n).sum(), (local == y).sum())))
    return dict(correct=int(counts[0]), no=int(counts[1]), within=int(counts[2]), n=len(y))


def _score(logits, selector, scaled, text):
    grad = (logits.softmax(-1) - selector).T @ scaled / logits.shape[1]
    values = torch.linalg.vector_norm(((grad @ text.T).abs() - L1).clamp_min_(0.), dim=0)
    return grad, values


def sparse_scores(U, W, slot, text, x, y, n_old):
    selector, counts = _selector(x, y, n_old, len(W))
    keep = torch.cat((torch.arange(slot, device=x.device),
                      torch.arange(slot+1, len(U), device=x.device)))
    logits = (x @ U.index_select(0, keep).T) @ W.index_select(1, keep).T
    return _score(logits, selector, x/counts.index_select(0, y)[:, None], text)[1]


def propose_common(U, W, active, pool, allowed, n_old_axes, x, y, n_old, seed):
    rng = np.random.default_rng(seed)
    slots = rng.choice(np.arange(n_old_axes, len(U)), 2, replace=False)
    free = np.setdiff1d(allowed, active)
    if len(free) < 4:
        raise ValueError("insufficient held-out words to build paired probe sets")
    text = pool.axes.index_select(0, _indices(free, x.device))
    specs = [dict(key="keep", kind="keep", position=None, slot=None, word=None)]
    for pos, slot in enumerate(slots):
        j = int(slot)
        common = dict(position=pos, slot=j, removed=int(active[j]))
        for kind in ("reset", "rewire"):
            specs.append(dict(common, key=f"{pos}-{kind}", kind=kind, word=None))
        scores = sparse_scores(U, W, j, text, x, y, n_old)
        random = _indices(rng.choice(len(free), 2, replace=False), x.device)
        top = torch.argsort(scores.index_fill(0, random, -torch.inf), descending=True, stable=True)[:2]
        choices = torch.cat((top, random))
        table = host(torch.stack((choices.double(), scores.index_select(0, choices),
                                  (scores > 0.).double().sum().expand(4))))
        for r, idx in enumerate(table[0]):
            method = "gradient" if r < 2 else "random"
            word = int(free[int(idx)])
            specs.append(dict(common, key=f"{pos}-{method}-{r % 2}", kind="swap", proposal=method,
                              word=word, born=pool.records[word]["born"], score=float(table[1, r]),
                              positive=int(table[2, r]), candidates=len(free)))
    return specs


def _rho(a, b):
    def ranks(z):
        values = z.sort().values
        lo = torch.searchsorted(values, z)
        hi = torch.searchsorted(values, z, right=True)
        return (lo+hi).double() - len(z)
    ra, rb = ranks(a), ranks(b)
    return (ra @ rb) / (torch.linalg.vector_norm(ra)*torch.linalg.vector_norm(rb))


def _relative(a, b):
    return torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b)


def _nullable(v):
    return float(v) if np.isfinite(v) else None


def panel(U, W, active, pool, allowed, x, y, n_old, t, specs):
    free = np.setdiff1d(allowed, active)
    births = Counter(int(pool.records[i]["born"]) for i in free)
    if len(free) < 4 or max(births) > t:
        raise ValueError("invalid panel")
    text = pool.axes.index_select(0, _indices(free, x.device))
    swaps = [dict(s, sources={src["class"] for src in pool.records[s["word"]]["sources"]})
             for s in specs if s["kind"] == "swap"]
    selector, counts = _selector(x, y, n_old, len(W))
    scaled = x / counts.index_select(0, y)[:, None]
    z = x @ U.T
    full = z @ W.T
    g0, s0 = _score(full, selector, scaled, text)
    order = torch.argsort(s0, descending=True, stable=True)
    first = order[:2]
    best = host(first)
    slots, scores = [], []
    for pos, items in _slots(swaps).items():
        j = items[0]["slot"]
        g, s = _score(full-torch.outer(z[:, j], W[:, j]), selector, scaled, text)
        scores.append(s)
        idx = np.searchsorted(free, [a["word"] for a in items])
        if (idx >= len(free)).any() or any(free[i] != a["word"] for i, a in zip(idx, items)):
            raise ValueError("unexpected proposal")
        chosen = host(s.index_select(0, _indices(idx, x.device)))
        if not np.allclose(chosen, [a["score"] for a in items], rtol=1.e-9, atol=1.e-12):
            raise ValueError("recorded proposal differs from its deleted-model score")
        bound = torch.linalg.vector_norm((g-g0) @ text.T, dim=0)
        margin = (s0-bound).index_select(0, first).amin() - (s0+bound).index_select(0, order[2:]).amax()
        top = host(torch.argsort(s, descending=True, stable=True)[:2])
        values = host(torch.stack((_relative(g, g0), _relative(s, s0), _rho(s, s0),
                                   (s-s0).abs().amax(), margin, (s > 0).double().mean())))
        random = {a["word"] for a in items if a["proposal"] == "random"}
        slots.append(dict(
            position=pos, slot=j, removed_born=int(pool.records[active[j]]["born"]),
            relative_gradient=_nullable(values[0]), relative_scores=_nullable(values[1]),
            rho=_nullable(values[2]), max_abs_shift=float(values[3]),
            top2=free[top].tolist(), top2_unchanged=set(best) == set(top),
            ordered_unchanged=bool(np.array_equal(best, top)), certified=bool(values[4] > 0.),
            certificate_margin=float(values[4]), random_excluded_top2=bool(random.intersection(free[top])),
            positive_fraction=float(values[5])))
    gap = s0.index_select(0, order[1:3])
    return dict(free=len(free), free_by_birth=dict(births), free_current_share=births[t]/len(free),
                proposal=_diversity(swaps, t), slots=slots, full_top2=free[best].tolist(),
                full_gap=float(host(gap[0]-gap[1])),
                between_rho=_nullable(host(_rho(*scores))) if len(scores) == 2 else None)


def rewire(U, W, slot):
    # CUDA lstsq offers only gels (full rank). Match NumPy rcond=1e-10
    # even for duplicated and undercomplete axes via a truncated SVD.
    R = torch.cat((U[:slot], U[slot+1:]))
    weights = torch.cat((W[:, :slot], W[:, slot+1:]), 1)
    options = {"driver": "gesvd"} if U.is_cuda else {}
    left, s, right = torch.linalg.svd(R.T, full_matrices=False, **options)
    inv = torch.where(s > 1.e-10*s[0], s.reciprocal(), torch.zeros_like(s))
    coeff = right.T @ ((left.T @ U[slot]) * inv)
    change = torch.outer(W[:, slot], coeff)
    residual, cost = host(torch.stack((torch.linalg.vector_norm(U[slot]-coeff@R), change.abs().sum())))
    return R, weights + change, dict(residual=float(residual), connection_cost=float(cost))


def trial_start(U, W, active, text, spec):
    j = spec["slot"]
    kind = spec["kind"]
    if kind == "keep":
        return U.clone(), W.clone(), active.copy(), {}
    if j is None or not 0 <= j < len(active):
        raise ValueError("invalid deletion slot")
    if kind == "rewire":
        u, w, meta = rewire(U, W, j)
        return u, w, np.delete(active, j), meta
    if kind not in ("reset", "swap"):
        raise ValueError("unknown trial")
    ids = active.copy()
    if kind == "swap":
        new = spec["word"]
        if not 0 <= new < len(text) or new in active:
            raise ValueError("unknown or duplicate replacement")
        ids[j] = new
    u, w = U.clone(), W.clone()
    u[j] = text[int(ids[j])]
    w[:, j] = 0.
    return u, w, ids, {}


def _response_std(response):
    """Column population standard deviations on the original FP64 device."""
    # CUDA std in torch 1.13 merges Welford states with a float32 ratio.
    # Translate first so constant columns center exactly, even near a large offset.
    n = response.shape[0]
    shifted = response - response[:1]
    centered = shifted - shifted.sum(dim=0) / n
    return (centered.square().sum(dim=0) / n).sqrt()


def _columns(axes, head, first, target, trials, x, n_old):
    """One transfer per pack for all reset and swap column diagnostics."""
    selected = [(i, s["slot"]) for i, s in enumerate(trials) if s["kind"] in ("reset", "swap")]
    if not selected:
        return {}
    rows, slots = _indices(selected, axes.device).T
    current = axes[rows, slots]
    w1 = first[rows, :, slots]
    weights = head[rows, :, slots]
    values = host(torch.stack((
        (w1 != 0).sum(1).double(), torch.linalg.vector_norm(w1, dim=1),
        (current * target[rows, slots]).sum(1), (weights[:, :n_old] != 0).sum(1).double(),
        (weights[:, n_old:] != 0).sum(1).double(), torch.linalg.vector_norm(weights, dim=1),
        _response_std(x @ current.T)), 1))
    return {i: dict(first_active=int(v[0]), first_norm=float(v[1]), axis_cos=float(v[2]),
                    old_active=int(v[3]), new_active=int(v[4]), norm=float(v[5]),
                    response_std=float(v[6])) for (i, _), v in zip(selected, values)}


def refit_many(U, W, active, text, specs, n_old_axes, x, y, means, seed, extend_budget, chunk):
    """Bucket by width and horizon; preserve original order and 5/20 prefixes."""
    if not isinstance(chunk, int) or chunk < 1:
        raise ValueError("invalid branch chunk size")
    buckets = defaultdict(list)
    for i, spec in enumerate(specs):
        if spec["kind"] != "keep" and spec["slot"] < n_old_axes:
            raise ValueError("cannot delete an inherited slot")
        long = extend_budget and spec["position"] in (0, None)
        buckets[spec["kind"] == "rewire", 20 if long else 5].append(i)
    results = defaultdict(list)
    for (_, epochs), group in buckets.items():
        for start in range(0, len(group), chunk):
            indices = group[start:start+chunk]
            trials = [trial_start(U, W, active, text, specs[i]) for i in indices]
            u, w = (torch.stack([a[j] for a in trials]) for j in (0, 1))
            ids = _indices(np.stack([a[2] for a in trials]), x.device)
            T = text.index_select(0, ids.flatten()).reshape_as(u)
            path = fit_pack(u, w, T, n_old_axes, x, y, means, epochs, seed,
                            checkpoints=(1, 5), probes=True)
            for budget in (5, 20):
                if budget not in path:
                    continue
                axes, head, reports = path[budget]
                columns = _columns(axes, head, path[1][1], T, [specs[i] for i in indices], x, len(means))
                for r, i in enumerate(indices):
                    spec = specs[i]
                    extra = columns[r] if spec["kind"] in ("swap", "reset") else trials[r][3]
                    steps = reports[r].pop("column_steps")
                    if r in columns:
                        extra["active_steps"] = int(steps[spec["slot"]])
                    results[i].append((spec, budget, axes[r], head[r], trials[r][2],
                                       dict(reports[r], column=extra)))
    for i in range(len(specs)):
        yield from results[i]


def rank_audit(U):
    options = {"driver": "gesvd"} if U.is_cuda else {}
    s = torch.linalg.svdvals(U, **options)
    tol = torch.finfo(s.dtype).eps * max(U.shape) * s[0]
    q = tensor(np.array([0., .1, .5, .9, 1.]), U.device, torch.float64)
    rank, effective = host(torch.stack(((s > tol).sum(), (s > 1.e-4*s[0]).sum())))
    return dict(columns=len(U), rank=int(rank), effective=int(effective),
                singular=host(torch.quantile(s, q)).tolist(), spans=bool(rank == U.shape[1]))
