"""Synthetic L1 stress check, from the repository root: python -B -m tests.cer_proxy_scale

The same five incoming classes and the same semantic bank serve every K. The
nonzero block is a controlled initialization, not a learned historical model.
All accuracy counts are training diagnostics; no old samples are generated.
"""
import json

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from models.cer_joint_train import L1, L2, fit_block
from utils.cer_resources import PhaseResources
from utils.cer_statistics import unit_rows


def fixture():
    rng = np.random.default_rng(1729)
    centers = unit_rows(rng.normal(size=(100, 512)))
    axes = unit_rows(.30 * np.repeat(centers, 10, axis=0)
                     + unit_rows(rng.normal(size=(1000, 512))))
    x = unit_rows(.27 * np.repeat(centers[95:], 400, axis=0)
                  + unit_rows(rng.normal(size=(2000, 512))))
    return centers, axes, x


def gradient_audit(U, W, old, x, y):
    """Independent full CE gradient, one mean per old class, 400 examples per new class."""
    n = len(old)
    z = np.vstack((old, x)) @ U.T
    error = softmax(z @ W.T, axis=1)
    error[np.arange(len(z)), np.r_[np.arange(n), y]] -= 1.
    error[n:] /= 400.
    grad = error.T @ z / len(W) + L2 * W
    report = {}
    for name, rows in (("old", slice(None, n)), ("new", slice(n, None))):
        active = W[rows] != 0.
        above = np.abs(grad[rows]) > L1
        report[name] = dict(
            active=int(active.sum()), active_new_axes=int(active[:, 10*n:].sum()),
            empty_rows=int(np.sum(~active.any(axis=1))), above=int(above.sum()),
            inactive_violations=int(np.sum(~active & above)),
            max_smooth_grad=float(np.max(np.abs(grad[rows]))))
    return report


def trial(k, nonzero, centers, axes, x):
    n = k - 5
    T = axes[np.r_[0:10*n, 950:1000]]
    y = np.repeat(np.arange(n, k), 400)
    old = .27 * centers[:n]
    W = np.zeros((k, 10 * k))
    if nonzero:
        W[np.repeat(np.arange(n), 10), np.arange(10*n)] = .1
    with PhaseResources("cpu") as timer:
        path = fit_block(T, W, T, 10*n, x, y, old, 3, 231, checkpoints=(0, 1))
    stages = []
    for epoch, (U, head, metrics) in path.items():
        by_group = gradient_audit(U, head, old, x, y)
        for key in ("active", "empty_rows", "inactive_violations"):
            if sum(row[key] for row in by_group.values()) != metrics[key]:
                raise AssertionError(f"L1 check failed for {key}")
        stages.append(dict(epoch=epoch, rows=by_group, **{
            key: metrics[key] for key in ("objective", "correct", "no", "within_correct",
                                          "active", "empty_rows", "empty_cols", "head_steps",
                                          "cbl_steps", "full_above_frac", "batch_above_frac",
                                          "batch_threshold_disagreement", "prox_residual")}))
    return dict(classes=k, init="old_0.1" if nonzero else "zero", points=stages,
                wall_s=timer.wall, process_peak_bytes=timer.peak,
                sampled_phase_peak_bytes=timer.sampled)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        data = fixture()
        for init in (False, True):
            for classes in (25, 50, 75, 100):
                print(json.dumps(trial(classes, init, *data), allow_nan=False), flush=True)
