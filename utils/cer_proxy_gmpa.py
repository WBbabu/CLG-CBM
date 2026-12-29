"""P5 only. Reproduce c4a49b5 G3 fitting and fixed stream-1 feature generation."""
import logging

import numpy as np

from utils.cer_statistics import unit_rows


VIEW_KEYS = frozenset(("labels", "weights", "means", "covariances", "hard", "ess",
                       "attempt", "fit_seed", "iterations"))


def _fit_class(x, t, cls, seed, mixture):
    for attempt in range(6):
        stream = [seed, t, cls, 0] if not attempt else [seed, t, cls, 2, attempt]
        init = int(np.random.SeedSequence(stream).generate_state(1)[0])
        model = mixture.GaussianMixture(
            n_components=3, covariance_type="full", reg_covar=1e-6,
            init_params="kmeans", n_init=1, tol=1e-3, max_iter=100, random_state=init)
        model.fit(x)
        if not model.converged_:
            raise RuntimeError(f"G3 task={t} class={cls}: GMM did not converge")
        resp = model.predict_proba(x)
        parameters = model.weights_, model.means_, model.covariances_
        if not all(np.isfinite(a).all() for a in (*parameters, resp)):
            raise ValueError(f"G3 task={t} class={cls}: non-finite mixture")
        np.linalg.cholesky(model.covariances_)
        hard = np.bincount(resp.argmax(axis=1), minlength=3)
        mass, squares = resp.sum(axis=0), (resp ** 2).sum(axis=0)
        ess = np.divide(mass ** 2, squares, out=np.zeros_like(mass), where=squares > 0)
        if (hard >= 2).all() and (ess >= 2).all():
            return dict(weights=model.weights_, means=model.means_,
                        covariances=model.covariances_, hard=hard, ess=ess,
                        attempt=attempt, fit_seed=init, iterations=model.n_iter_)
        logging.warning("P5 task=%d class=%d attempt=%d seed=%d hard=%s ESS=%s",
                        t, cls, attempt, init, hard, ess)
    raise ValueError(f"G3 task={t} class={cls}: insufficient support after 6 attempts")


def fit_birth(x, y, t, seed):
    """Consume one current training batch. Never retain rows or responsibilities."""
    from sklearn import mixture  # Load native dependencies before limiting thread pools.
    from threadpoolctl import threadpool_limits

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    if (x.ndim != 2 or not x.size or y.shape != (len(x),) or y.dtype.kind not in "iu"
            or np.min(y) < 0 or not np.isfinite(x).all()
            or not np.allclose(np.linalg.norm(x, axis=1), 1., atol=1e-7, rtol=1e-7)):
        raise ValueError("expected unit training features and integer birth labels")
    labels, counts = np.unique(y, return_counts=True)
    if (counts < 6).any() or not np.all(np.diff(labels) == 1):
        raise ValueError("P5 requires contiguous birth labels and at least six rows per class")
    with threadpool_limits(limits=1):
        fitted = [_fit_class(x[y == c], t, int(c), seed, mixture) for c in labels]
    view = {key: np.stack([item[key] for item in fitted]) for key in fitted[0]}
    view["labels"] = labels
    validate_view(view)
    return view


def validate_view(view):
    """Whitelist the aggregate P5 parameters plus convergence/support diagnostics."""
    if set(view) != VIEW_KEYS or any(not isinstance(a, np.ndarray) for a in view.values()):
        raise ValueError("unexpected P5 view")
    labels, means = view["labels"], view["means"]
    if labels.ndim != 1 or not labels.size or means.ndim != 3 or not means.size:
        raise ValueError("invalid P5 labels or means")
    n, d = len(labels), means.shape[-1]
    shapes = dict(labels=(n,), weights=(n, 3), means=(n, 3, d), covariances=(n, 3, d, d),
                  hard=(n, 3), ess=(n, 3), attempt=(n,), fit_seed=(n,), iterations=(n,))
    for key, value in view.items():
        kind = "iu" if key in ("labels", "hard", "attempt", "fit_seed", "iterations") else "f"
        if value.shape != shapes[key] or value.dtype.kind not in kind or not np.isfinite(value).all():
            raise ValueError(f"invalid P5 field: {key}")
    if labels[0] < 0 or not np.all(np.diff(labels) == 1):
        raise ValueError("P5 labels must be contiguous")
    if ((view["weights"] <= 0).any()
            or not np.allclose(view["weights"].sum(1), 1., atol=1e-12, rtol=1e-12)
            or (view["hard"] < 2).any() or (view["ess"] < 2).any()
            or (view["attempt"] < 0).any() or (view["attempt"] > 5).any()
            or (view["iterations"] < 1).any() or (view["iterations"] > 100).any()
            or (view["fit_seed"] < 0).any() or (view["fit_seed"] >= 2**32).any()):
        raise ValueError("invalid P5 weights or fit diagnostics")
    for cov in view["covariances"]:
        if not np.allclose(cov, cov.swapaxes(-1, -2), atol=1e-12, rtol=1e-12):
            raise ValueError("asymmetric P5 covariance")
        np.linalg.cholesky(cov)


def sample_fixed(view, t, seed, count):
    """Sample once per scoring task, paired across all candidates and snapshots."""
    validate_view(view)
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("expected a positive per-class sample count")
    rows = np.empty((len(view["labels"]), count, view["means"].shape[-1]), dtype=np.float32)
    for i, cls in enumerate(view["labels"]):
        rng = np.random.default_rng([seed, t, int(cls), 1])
        counts = rng.multinomial(count, view["weights"][i])
        start = 0
        for size, mean, cov in zip(counts, view["means"][i], view["covariances"][i]):
            if size:
                noise = rng.standard_normal((size, len(mean)))
                rows[i, start:start+size] = noise @ np.linalg.cholesky(cov).T + mean
                start += size
        rng.shuffle(rows[i])
    # Historical G3 stores float32 rows. The proxy study uses unit FP64 inputs.
    return unit_rows(rows.reshape(-1, rows.shape[-1])), np.repeat(view["labels"], count)
