"""Stage-I named supports and paired probes. No historical gradients or audit inputs."""
import re

import numpy as np

from models.cer_joint_train import fit_block
from utils.cer_metrics import winner


TIMES = (5, 15, 25, 90)


def add_words(pool, t, terms, text):
    if len(terms) != len(text) or not len(terms):
        raise ValueError("unpaired text arrivals")
    lookup = {}
    for (_, _, word), axis in zip(terms, text):
        lookup.setdefault(" ".join(word.split()), axis)
    pool.extend(t, terms, lambda fresh: [lookup[w] for w in fresh])


def eligible(pool, names):
    """Only use names already released. Preserve previously selected IDs."""
    names = {re.sub(r"[\W_]+", " ", s.casefold()).strip() for s in names}
    if not names or "" in names:
        raise ValueError("missing class name")
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names))) + r")\b")
    return np.asarray([r["id"] for r in pool.records if not r["flags"] and
                       not pattern.search(re.sub(r"[\W_]+", " ", r["text"].casefold()))], int)


def extend(pool, allowed, x, y, old_means, previous):
    """Use current positives vs strongest competing mean, round robin, ten slots per class."""
    n = len(old_means)
    classes = np.unique(y)
    if not np.array_equal(classes, np.arange(n, n + len(classes))):
        raise ValueError("unexpected arrival order")
    count = n + len(classes)
    means = np.vstack([old_means, [x[y == c].mean(0) for c in classes]])
    old_ids = previous["active"] if n else np.empty(0, int)
    free = np.setdiff1d(allowed, old_ids)
    if len(free) < 10 * len(classes):
        raise ValueError("not enough distinct visible named concepts")
    scores = means @ pool.axes[free].T
    best = np.argmax(scores, axis=0)
    first, second = np.partition(scores, -2, axis=0)[[-1, -2]]
    ranks = []
    for c in classes:
        gain = scores[c] - np.where(best == c, second, first)
        ranks.append(iter(free[np.lexsort((free, -gain))]))
    chosen = {}
    for _ in range(10):
        for rank in ranks:
            chosen[next(i for i in rank if i not in chosen)] = None
    active = np.concatenate([old_ids, list(chosen)])
    U = pool.axes[active].copy()
    W = np.zeros((count, len(U)))
    if n:
        U[:len(old_ids)] = previous["U"]
        W[:n, :len(old_ids)] = previous["W"]
    return U, W, active


def current_guard(U, W, x, y, classes, n):
    labels = np.asarray(classes)
    scores = (x @ U.T) @ W.T
    pred = winner(scores, labels)
    local = winner(scores[:, n:], labels[n:])
    return dict(correct=int((pred == labels[y]).sum()), no=int(np.isin(pred, labels[:n]).sum()),
                within=int((local == labels[y]).sum()), n=len(y))


def passes(now, anchor):
    return (now["correct"] >= anchor["correct"] and now["no"] <= anchor["no"]
            and now["within"] >= anchor["within"])


def sparse_scores(U, W, slot, text, x, y, n_old):
    """Gradient of current term only at the deleted model, including its class mass."""
    from scipy.special import softmax

    keep = np.arange(len(U)) != slot
    p = softmax((x @ U[keep].T) @ W[:, keep].T, axis=1)
    p[np.arange(len(y)), y] -= 1
    counts = np.bincount(y, minlength=len(W))
    if (counts[n_old:] == 0).any() or counts[:n_old].any():
        raise ValueError("proposal expects all and only arriving classes")
    G = p.T @ (x / counts[y, None]) / len(W)
    return np.linalg.norm(np.maximum(abs(G @ text.T) - .00099, 0), axis=0)


def propose_common(U, W, active, pool, allowed, n_old_axes, x, y, n_old, seed):
    """Two fixed positions, two gradient and two seeded proposals per position."""
    rng = np.random.default_rng(seed)
    slots = rng.choice(np.arange(n_old_axes, len(U)), 2, replace=False)
    free = np.setdiff1d(allowed, active)
    if len(free) < 4:
        raise ValueError("insufficient held-out words to build paired probe sets")
    specs = [dict(key="keep", kind="keep", position=None, slot=None, word=None)]
    for pos, slot in enumerate(slots):
        j = int(slot)
        common = dict(position=pos, slot=j, removed=int(active[j]))
        for kind in ("reset", "rewire"):
            specs.append(dict(common, key=f"{pos}-{kind}", kind=kind, word=None))
        scores = sparse_scores(U, W, j, pool.axes[free], x, y, n_old)
        random = rng.choice(len(free), 2, replace=False)
        order = np.lexsort((free, -scores))
        top = order[~np.isin(order, random)][:2]
        for method, indices in (("gradient", top), ("random", random)):
            for k, idx in enumerate(indices):
                word = int(free[idx])
                specs.append(dict(common, key=f"{pos}-{method}-{k}", kind="swap",
                                  proposal=method, word=word, born=pool.records[word]["born"],
                                  score=float(scores[idx]), positive=int((scores > 0).sum()),
                                  candidates=len(free)))
    return specs


def rewire(U, W, slot):
    """Least squares projection of the lost axis. Only remaining columns may contribute."""
    keep = np.arange(len(U)) != slot
    R = U[keep]
    coeff, _, _, _ = np.linalg.lstsq(R.T, U[slot], rcond=1e-10)
    change = np.outer(W[:, slot], coeff)
    return R, W[:, keep] + change, dict(residual=float(np.linalg.norm(U[slot] - coeff @ R)),
                                       connection_cost=float(abs(change).sum()))


def trial_start(U, W, active, text, spec):
    j = spec["slot"]
    kind = spec["kind"]
    if kind != "keep" and (j is None or not 0 <= j < len(active)):
        raise ValueError("invalid deletion slot")
    u, w, ids = U.copy(), W.copy(), active.copy()
    meta = {}
    if kind == "rewire":
        u, w, meta = rewire(U, W, j)
        ids = np.delete(ids, j)
    elif kind in ("swap", "reset"):
        if kind == "swap":
            if not 0 <= spec["word"] < len(text) or spec["word"] in ids:
                raise ValueError("unknown or duplicate replacement")
            ids[j] = spec["word"]
        u[j] = text[ids[j]]
        w[:, j] = 0.
    elif kind != "keep":
        raise ValueError("unknown probe")
    return u, w, ids, meta


def refit_equal(U, W, active, text, spec, n_old_axes, x, y, old_means, seed, extend_budget):
    """One optimizer trajectory. The five-epoch prefix is identical for extended probes."""
    if spec["kind"] != "keep" and spec["slot"] < n_old_axes:
        raise ValueError("cannot delete an inherited slot")
    u, w, ids, init = trial_start(U, W, active, text, spec)
    epochs = 20 if extend_budget else 5
    path = fit_block(u, w, text[ids], n_old_axes, x, y, old_means, epochs, seed,
                     checkpoints=(1, 5))
    j = spec["slot"]
    for epoch, (axes, head, metrics) in path.items():
        if epoch not in (5, 20):
            continue
        extra = dict(init)
        if spec["kind"] in ("reset", "swap"):
            w1 = path[1][1][:, j]
            weights = head[:, j]
            extra.update(first_active=int(np.count_nonzero(w1)),
                         first_norm=float(np.linalg.norm(w1)),
                         axis_cos=float(axes[j] @ text[ids[j]]),
                         old_active=int(np.count_nonzero(weights[:len(old_means)])),
                         new_active=int(np.count_nonzero(weights[len(old_means):])),
                         norm=float(np.linalg.norm(weights)),
                         response_std=float((x @ axes[j]).std()))
        yield epoch, axes, head, ids, dict(metrics, column=extra)


def rank_audit(U):
    s = np.linalg.svd(U, compute_uv=False)
    tol = np.finfo(float).eps * max(U.shape) * s[0]
    return dict(columns=len(U), rank=int((s > tol).sum()), effective=int((s > s[0]*1e-4).sum()),
                singular=np.percentile(s, [0, 10, 50, 90, 100]).tolist(),
                spans=bool((s > tol).sum() == U.shape[1]))
