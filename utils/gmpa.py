"""G3 replaces only the translated old-class rows in the feature table."""
import logging
from typing import NamedTuple

import numpy as np
from sklearn.mixture import GaussianMixture


class Mixture(NamedTuple):
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray


class G3:
    def __init__(self, seed):
        self.seed = seed
        self.mixtures = {}
        logging.info("GMPA G3 K=3 full reg_covar=1e-6 seed=%s", seed)

    def fit(self, task, cls, features):
        context = f"G3 task={task} class={cls}"
        if cls in self.mixtures:
            raise ValueError(f"{context}: already fitted")
        # Separate streams for sklearn initialization (0) and replay (1).
        seed = np.random.SeedSequence([self.seed, task, cls, 0])
        model = GaussianMixture(
            n_components=3, covariance_type="full", reg_covar=1e-6,
            init_params="kmeans", n_init=1, tol=1e-3, max_iter=100,
            random_state=int(seed.generate_state(1)[0]),
        )
        x = np.asarray(features, dtype=np.float64)
        model.fit(x)
        resp = model.predict_proba(x)
        hard = np.bincount(resp.argmax(axis=1), minlength=3)
        mass = resp.sum(axis=0)
        squares = (resp ** 2).sum(axis=0)
        ess = np.divide(mass ** 2, squares, out=np.zeros(3), where=squares > 0)
        mixture = Mixture(model.weights_, model.means_, model.covariances_)
        logging.info("%s n=%d converged=%s iterations=%d weights=%s hard=%s mass=%s ESS=%s",
                     context, len(x), model.converged_, model.n_iter_,
                     mixture.weights, hard, mass, ess)
        if not model.converged_:
            raise RuntimeError(f"{context}: GMM did not converge")
        if not all(np.isfinite(a).all() for a in mixture):
            raise ValueError(f"{context}: non-finite GMM parameters")
        if (hard < 2).any() or (ess < 2).any():
            raise ValueError(f"{context}: degenerate component hard={hard} ESS={ess}")
        factors = np.linalg.cholesky(mixture.covariances)
        logging.info("%s min_cholesky_diag=%s covariance_trace=%s", context,
                     factors.diagonal(axis1=1, axis2=2).min(axis=1),
                     mixture.covariances.trace(axis1=1, axis2=2))
        self.mixtures[cls] = mixture

    def sample(self, task, cls, count):
        weights, means, covariances = self.mixtures[cls]
        rng = np.random.default_rng([self.seed, task, cls, 1])
        counts = rng.multinomial(count, weights)
        rows = np.empty((count, means.shape[1]), dtype=np.float32)
        start = 0
        for n, mean, cov in zip(counts, means, covariances):
            if n:
                noise = rng.standard_normal((n, means.shape[1]))
                rows[start:start+n] = noise @ np.linalg.cholesky(cov).T + mean
                start += n
        rng.shuffle(rows)
        if not np.isfinite(rows).all():
            raise ValueError(f"G3 task={task} class={cls}: non-finite replay")
        norms = np.linalg.norm(rows, axis=1)
        logging.info("G3 task=%d class=%d budget=%d generated=%d counts=%s "
                     "norm_p05_p50_p95=%s mean_error_l2=%.6g variance_trace=%.6g",
                     task, cls, count, start, counts, np.percentile(norms, [5, 50, 95]),
                     np.linalg.norm(rows.mean(axis=0) - weights @ means),
                     rows.var(axis=0).sum())
        return rows
