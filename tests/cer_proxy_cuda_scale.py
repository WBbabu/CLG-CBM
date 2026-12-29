"""Synthetic only: python -B -m tests.cer_proxy_cuda_scale [--device cpu]

CUDA is mandatory by default. Timers exclude NumPy oracle checks. The three
training epochs match tests.cer_proxy_scale, not the real training schedule.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from models import cer_joint_train as oracle
from models import cer_proxy_torch_train as train
from tests.cer_proxy_scale import fixture, gradient_audit
from utils import cer_proxy_device as dev
from utils import cer_proxy_torch_candidates as candidates


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def resources(meter, phase):
    info = meter.report()
    if meter.cuda and not (info["cuda_intervals_s"][phase] > 0
                           and info["cuda_peak_allocated_bytes"] > 0
                           and info["transfer_bytes"]["d2h"] > 0):
        raise AssertionError("missing CUDA phase, allocator or diagnostic transfer evidence")
    return {k: info[k] for k in ("wall_s", "cpu_process_s", "cpu_phase_sampled_peak_rss_bytes",
                                  "cuda_intervals_s", "cuda_peak_allocated_bytes",
                                  "cuda_peak_reserved_bytes", "transfer_bytes")}


def check_device(device, *arrays):
    if any(str(a.device) != device or a.dtype != torch.float64 for a in arrays):
        raise AssertionError("model is not FP64 on requested device")


def threshold_check(device):
    # Both inputs round to the same float32 value. They straddle the exact
    # coordinate condition for a zero weight in the first proximal Adam step.
    g = torch.tensor([train.L1 - 1.e-12, train.L1 + 1.e-12], dtype=torch.float64, device=device)
    steps = {}
    for grad in (g, g.float()):
        w = torch.zeros_like(grad)
        values = train._Adam(w).step(w, grad, train.LR, sparse=True)
        steps[str(grad.dtype)] = dev.host(values).tolist()
    lo, hi = steps["torch.float64"]
    if lo != 0. or hi >= 0. or len(set(steps["torch.float32"])) != 1:
        raise AssertionError("unexpected proximal boundary")
    return steps


def stationary_oracle(T, W, x, y, old):
    """Independent NumPy trajectory with the two exact stationary identities.

    Balanced 400-per-class fixture only. Reuse the original analytical gradient
    and Adam. A strictly aligned axis has zero semantic derivative; do not
    renormalize that unit axis when both moments are still identically zero.
    """
    rng = np.random.default_rng(231)
    u, w = T, W
    cbl, head = oracle._Adam(u), oracle._Adam(w)
    rate = np.full((len(T), 1), oracle.LR)
    rate[:10*len(old)] *= .1
    for epoch in range(3):
        order = rng.permutation(len(x))
        for start in range(0, len(x), oracle.BATCH):
            idx = order[start:start+oracle.BATCH]
            _, _, _, dw, du, ds, _ = oracle._batch(u, w, T, x[idx], y[idx], old, np.ones(len(idx)))
            w = head.step(w, dw, oracle.LR, sparse=True)
            if epoch:
                aligned = (u == T).all(1)
                ds[aligned] = 0.
                new = cbl.step(u, du+ds, rate, sparse=False)
                same = aligned & (cbl.m == 0.).all(1) & (cbl.v == 0.).all(1)
                new[same] = u[same]
                u = new
    return u, w


def verify(path, T, W, x, y, old, device):
    # First-epoch dynamics are compared directly. At later checkpoints use
    # NumPy on the exact same state, independent of accumulated rounding in
    # separate CBL trajectories, especially for initially disconnected axes.
    n_axes = 10*len(old)
    _, warmup, _ = oracle.fit_block(T, W, T, n_axes, x, y, old, 1, 231)[1]
    peaks = dict(objective=0., prox_residual=0., w_grad=0., u_grad=0.)
    for epoch, (axes, head, metrics) in path.items():
        check_device(device, axes, head)
        u, w = dev.host(axes), dev.host(head)
        np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1., rtol=0, atol=1.e-12)
        if epoch == 1:
            np.testing.assert_array_equal(T, u)
            np.testing.assert_allclose(warmup, w, atol=1.e-10, rtol=1.e-9)
            np.testing.assert_array_equal(warmup != 0., w != 0.)
            peaks["warmup_w"] = float(np.max(np.abs(warmup-w)))
        truth = oracle.diagnostics(u, w, T, n_axes, x, y, old)
        for name in ("objective", "prox_residual", "w_grad", "u_grad"):
            err = abs(truth[name]-metrics[name])
            np.testing.assert_allclose(metrics[name], truth[name], atol=1.e-10, rtol=1.e-9)
            peaks[name] = max(peaks[name], err)
        for group, rows in gradient_audit(u, w, old, x, y).items():
            for key, field in (("active","active"), ("empty","empty_rows"),
                               ("beyond_l1","above"), ("unopened","inactive_violations"),
                               ("on_new_axes","active_new_axes")):
                if metrics["rows"][group][key] != rows[field]:
                    raise AssertionError(f"epoch {epoch}: {group} {key} disagrees with full CE")
    if len(W) == 100 and W.any():
        targets = stationary_oracle(T, W, x, y, old)
        for name, trial, target in zip(("joint_u", "joint_w"), path[3][:2], targets):
            value = dev.host(trial)
            np.testing.assert_allclose(value, target, atol=1.e-9, rtol=1.e-9)
            peaks[name] = float(np.max(np.abs(value-target)))
    return peaks


def run_fit(k, nonzero, data, device):
    centers, axes, x = data
    n = k - 5
    T = axes[np.r_[0:10*n, 950:1000]]
    y = np.repeat(np.arange(n, k, dtype=np.int64), 400)
    old = .27 * centers[:n]
    W = np.zeros((k, 10*k))
    if nonzero:
        W[np.repeat(np.arange(n), 10), np.arange(10*n)] = .1
    with dev.Meter(device) as meter:
        t, w, images, means = (dev.tensor(a, device) for a in (T, W, x, old))
        labels = dev.tensor(y, device, torch.long)
        with dev.region("joint"):
            path = train.fit_block(t, w, t, 10*n, images, labels, means, 3, 231, checkpoints=(0, 1))
    timing = resources(meter, "joint")
    errors = verify(path, T, W, x, y, old, device)
    u, w, final = path[3]
    emit(classes=k, init="old_0.1" if nonzero else "zero", errors=errors,
         active=[m["active"] for _, _, m in path.values()], new_active=final["rows"]["new"]["active"],
         empty_rows=final["empty_rows"], initial_zero_head_above=path[0][2]["zero_head_above"],
         objective=final["objective"], prox_residual=final["prox_residual"], **timing)
    if nonzero and k == 100:
        return u, w, t, images, labels, means


def run_panel(state, centers, device, chunk):
    # All 13 actions including two unequal-width rewire controls. The spare
    # synthetic text axes are the fixed unit centers from the same fixture.
    u, w, t, x, y, old = state
    n_axes = len(old)*10
    ids = np.arange(len(t), dtype=np.int64)
    with dev.Meter(device) as meter:
        text = torch.cat((t, dev.tensor(centers, device)))
        pool = SimpleNamespace(axes=text, records=[dict(born=1) for _ in range(len(text))])
        with dev.region("refit"):
            specs = candidates.propose_common(u, w, ids, pool, np.arange(len(text)), n_axes,
                                              x, y, len(old), 301)
            results = list(candidates.refit_many(u, w, ids, text, specs, n_axes,
                                                 x, y, old, 777, False, chunk))
    timing = resources(meter, "refit")
    if len(results) != 13 or [r[0] for r in results] != specs:
        raise AssertionError("missing or reordered refits")
    objectives = []
    for spec, epoch, axes, head, active, metrics in results:
        check_device(device, axes, head)
        width = len(t) - (spec["kind"] == "rewire")
        if epoch != 5 or len(set(active)) != width or head.shape != (len(w), width):
            raise AssertionError("invalid trial shape or budget")
        objectives.append(metrics["objective"])
    # Independently repeat one replacement without neighbors or batch padding.
    chosen = next(r for r in results if r[0]["kind"] == "swap")
    solo, = candidates.refit_many(u, w, ids, text, [chosen[0]], n_axes, x, y, old, 777, False, 1)
    diffs = {}
    for i, name in ((2, "U"), (3, "W")):
        torch.testing.assert_close(chosen[i], solo[i], atol=1.e-9, rtol=1.e-9)
        diffs[name] = float((chosen[i]-solo[i]).abs().max())
    emit(classes=len(w), branches=len(specs), epochs=5, chunk=chunk,
         objective_range=[min(objectives), max(objectives)], solo_max_abs=diffs, **timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--chunk", type=int, default=8)
    args = parser.parse_args()
    runtime = dev.runtime("synthetic", args.device, args.chunk)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        emit(device=args.device, torch=runtime["torch"], cuda=runtime["cuda"], dimensions=512,
             chunk=args.chunk, synthetic=True, threshold_steps=threshold_check(args.device))
        data = fixture()
        for nonzero in (False, True):
            for k in (25, 50, 75, 100):
                state = run_fit(k, nonzero, data, args.device)
        run_panel(state, data[0], args.device, args.chunk)


if __name__ == "__main__":
    main()
