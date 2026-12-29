"""Independent P1 training. The optimizer sees no evaluator or previous observations."""
from copy import deepcopy

import numpy as np
import torch

from models import cer_proxy_torch_train as core
from models.cer_e0 import ConceptPool
from utils import cer_proxy_torch_candidates as vocab
from utils.cer_proxy_device import tensor, host


EARLY = (30, 40, 50)
LATE = (45, 60, 75)


def milestones(epochs, drops=None):
    """Fixed-block rates decay after a listed epoch. Only legacy lengths have defaults."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("fixed_epochs must be a positive integer")
    if drops is None:
        if epochs not in (60, 90):
            raise ValueError("specify fixed_milestones explicitly for this length")
        return EARLY if epochs == 60 else LATE
    if (not isinstance(drops, (tuple, list))
            or any(type(m) is not int or not 0 < m < epochs for m in drops)
            or any(a >= b for a, b in zip(drops, drops[1:]))):
        raise ValueError("fixed_milestones must increase strictly within the fixed block")
    if core.LR * .1 ** len(drops) * .1 == 0.:
        raise ValueError("too many decays for a positive inherited CBL rate")
    return tuple(drops)


@torch.no_grad()
def fit_stage(U, W, T, x, y, means, classes, seed, log, fixed_epochs, *,
              fixed_milestones=None, audit=None, local=None, capture=False):
    """Run P1. When requested, fork only the final development task."""
    from utils import cer_formal_diagnostics as diag
    from utils.cer_formal_probes import Probes

    n, k = len(means), len(classes)
    schedule = milestones(fixed_epochs, fixed_milestones)
    if local is not None and (fixed_epochs != 60 or schedule != EARLY or not n):
        raise ValueError("local comparison requires an incremental F0 endpoint")
    tracker = diag.Tracker(U, W, n) if audit is not None else None
    probes = Probes(n) if capture and n and tracker is not None else None
    if audit is not None:
        audit["initial"] = diag.gradient_report(U, W, x, y, means)
        audit["rank_initial"] = diag.rank_report(U)
    U, W = U[None], W[None]
    inputs = core._inputs(U, W, T[None], 10*n, x, y, means)
    selector, mass, target = inputs
    old_selector = torch.eye(k, device=x.device, dtype=x.dtype)[:n]
    rate = U.new_ones((len(T), 1))
    rate[:10*n] = .1

    def permutations(offset, count):
        rng = np.random.default_rng(seed + offset)
        return tensor(np.stack([rng.permutation(len(x)) for _ in range(count)]), x.device, torch.long)

    def segment(u, w, optim, orders, start, end, drops, monitor, record, snapshots):
        fixed = drops is not None
        opt_u, opt_w = optim
        valid = torch.ones(1, device=x.device, dtype=torch.bool)
        for epoch in range(start, end + 1):
            number = epoch + (30 if fixed else 0)
            lr = core.LR * .1 ** sum(epoch > m for m in drops) if fixed else core.LR
            if monitor is not None:
                monitor.begin(u[0], w[0])
            for idx in orders[epoch-1].split(core.BATCH):
                aligned = (u == T[None]).all(-1)
                dw, du, bad = core._batch(
                    u, w, x.index_select(0, idx), target.index_select(1, idx),
                    selector.index_select(0, idx), means, old_selector, mass.index_select(0, idx),
                    report=False, aligned=aligned)
                valid.logical_and_(~bad)
                updated = opt_w.step(w, dw, lr, sparse=True)
                if monitor is not None:
                    monitor.step(w[0], updated[0], opt_w)
                if snapshots is not None:
                    snapshots.observe(u[0], w[0], updated[0])
                w = updated
                if fixed or epoch > 1:
                    u = opt_u.step(u, du, rate*lr, sparse=False, aligned=aligned)
            if snapshots is not None:
                snapshots.finish_epoch(number)
            stats = core._diagnostics(u, w, 10*n, T[None], x, y, means, inputs, old_selector,
                                      alignment_defined=valid)[0]
            guard = vocab.current_guard(u[0], w[0], x, y, classes, n)
            ce = stats["current_ce"]
            if n:
                ce = (n*stats["old_ce"] + (k-n)*ce)/k
            stats.update(epoch=number, block="fixed" if fixed else "initial",
                         head_steps=opt_w.n, cbl_steps=opt_u.n, lr=lr,
                         lr_old=lr*.1 if n and opt_u.n else 0., lr_new=lr if opt_u.n else 0.,
                         classification=ce, concepts=len(T), effective=len(T)-stats["empty_cols"],
                         correct=guard["correct"], no=guard["no"], within_correct=guard["within"],
                         train_accuracy=100.*guard["correct"]/len(y))
            if monitor is not None:
                detail = (epoch in (1, 30, 60, 90, end) or epoch in drops) if fixed else epoch in (1, 5, 15, 30)
                stats["optimization"] = monitor.epoch(u[0], w[0], T, x, y, means, detail=detail)
            record(stats)
        return u, w

    def reset(u, w):
        return core._Adam(u), core._Adam(w)

    U, W = segment(U, W, reset(U, W), permutations(0, 30), 1, 30, None, tracker, log, probes)
    orders = permutations(1, 90 if local is not None else fixed_epochs)
    optim = reset(U, W)
    if local is None:
        U, W = segment(U, W, optim, orders, 1, fixed_epochs, schedule, tracker, log, probes)
    else:
        U, W = segment(U, W, optim, orders, 1, 30, schedule, tracker, log, probes)
        # Both Adam states include their own bias-correction clock. No restart at the fork.
        late = U.clone(), W.clone(), deepcopy(optim), deepcopy(tracker)
        U, W = segment(U, W, optim, orders, 31, 60, schedule, tracker, log, probes)

        def side(name, u, w, states, monitor, start, end, drops):
            tail = []
            u, w = segment(u, w, states, orders, start, end, drops, monitor, tail.append, None)
            local[name] = dict(U=u[0].clone(), W=w[0].clone(), tail=tail,
                               milestones=list(drops), fixed_epochs=end)
            if monitor is not None:
                local[name]["life"] = monitor.arrays()
                local[name]["rank"] = diag.rank_report(u[0])
            return u, w

        # E60 is the original main result. Only its private continuation changes.
        side("E90", U.clone(), W.clone(), optim, deepcopy(tracker), 61, 90, EARLY)
        ul, wl, late_optim, late_tracker = late
        ul, wl = side("L60", ul, wl, late_optim, late_tracker, 31, 60, LATE)
        side("L90", ul, wl, late_optim, late_tracker, 61, 90, LATE)

    if audit is not None:
        audit["life"] = tracker.arrays()
        audit["rank_final"] = diag.rank_report(U[0])
        audit["probes"] = probes.finish() if probes is not None else {}
    return U[0], W[0]


@torch.no_grad()
def learn(arrival, classes, new_classes, task, seed, previous, log, *, fixed_epochs=60,
          fixed_milestones=None, audit=None, local=None, capture=False):
    """Only the current release, seen names, P1 means and inherited named head."""
    ids, x, y, terms, text = arrival
    k, n = len(classes), len(classes)-len(new_classes)
    if (len(ids) != len(x) or len(set(ids)) != len(ids) or len(classes) != len(set(classes))
            or list(classes[n:]) != list(new_classes) or text.device != x.device
            or set(c for c, _, _ in terms) != set(range(n, k))
            or not np.array_equal(np.unique(host(y)), np.arange(n, k))):
        raise ValueError("inconsistent or out-of-stage release")
    pool = ConceptPool()
    names, model = [], None
    means = x.new_empty((0, x.shape[1]))
    if n:
        if list(previous["classes"]) != list(classes[:n]):
            raise ValueError("wrong training prefix")
        means, names, model = previous["means"], list(previous["names"]), previous["model"]
        # add_words appends new owners to the records of reused words.
        pool.axes, pool.records = previous["text"], deepcopy(previous["records"])
        pool.ids = {r["text"].casefold(): r["id"] for r in pool.records}
        if (means.shape != (n, x.shape[1]) or model["W"].shape != (n, 10*n)
                or len(pool.records) != len(pool.ids) or len(pool.axes) != len(pool.ids)
                or any(r["born"] >= task for r in pool.records)):
            raise ValueError("bad inherited memory")
    elif previous is not None or task != 0:
        raise ValueError("T0 must start empty")
    names.extend(sorted({name for _, name, _ in terms}))
    vocab.add_words(pool, task, terms, text)
    allowed = vocab.eligible(pool, names)
    U, W, active = vocab.extend(pool, allowed, x, y, means, model)
    T = pool.axes.index_select(0, tensor(active, x.device, torch.long))
    U, W = fit_stage(U, W, T, x, y, means, classes, seed + 100*task, log, fixed_epochs,
                     fixed_milestones=fixed_milestones, audit=audit, local=local, capture=capture)
    # Store class means in the frozen feature space, without renormalization.
    membership = (torch.arange(n, k, device=x.device)[:, None] == y).double()
    born = (membership @ x) / membership.sum(1, keepdim=True)
    return dict(classes=list(classes), names=names, text=pool.axes, records=pool.records,
                means=torch.cat((means, born)), model=dict(U=U, W=W, active=active))
