"""Fixed-reference joint heads. No example-level features or labels are inputs."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import lsq_linear

from models.cer_e0 import Head
from utils.cer_competition import GROUPS, DegenerateMargin, margins, rows_dot, slopes

ATOL = 1e-10
RTOL = 1e-8
STRATEGIES = ("A", "B", "C")
DEFAULT_STRATEGY = "B"


class SolverError(ArithmeticError):
    pass


def close_bound(x):
    return ATOL + RTOL * np.abs(x)


def slope_params(head, axes):
    return np.column_stack((slopes(head, axes), head.bias))


def risk(snap, head):
    """Full penalized risk, not the relative risk or affected-row mapping loss."""
    a = slopes(head, snap.axes)
    stats = snap.stats
    c = len(a)
    return float(np.sum(rows_dot(a @ stats.covariance, a)
                        + (head.bias + a @ stats.mean - 1/c)**2
                        - 2 * rows_dot(a, stats.means - stats.mean)/c
                        + snap.penalties * rows_dot(head.weight, head.weight)) + 1 - 1/c)


def drift(snap, left, right):
    delta = (slope_params(right, snap.axes) - slope_params(left, snap.axes))[:snap.n_old]
    return float(np.sum((delta @ snap.old.augmented)*delta))


def ridge_blocks(snap, e):
    return (e @ snap.stats.covariance @ e.transpose(0, 2, 1)
            + snap.penalties[:, None, None] * np.eye(e.shape[1]))


def noise_budget(snap, graph):
    counts = snap.stats.counts.astype(float)
    c = len(counts)
    e = snap.axes[np.asarray(snap.base.support)]
    h = ridge_blocks(snap, e)
    v = (graph.metric - 1e-6*np.eye(e.shape[2])) / np.mean(1-1/counts)
    gamma = ((1-2/c)/counts + np.sum(1/counts)/c**2)/c**2
    omega = gamma[:, None, None] * (e @ v @ e.transpose(0, 2, 1))
    amount = float(np.trace(np.linalg.solve(h, omega), axis1=1, axis2=2).sum())
    if amount < -1e-14 or not np.isfinite(amount):
        raise ArithmeticError("invalid noise budget")
    return max(0., amount)


class Coordinates:
    """Rows of local w plus centered c. x = chol(K).T @ (theta - theta_anchor)."""
    def __init__(self, snap, anchor):
        self.snap, self.anchor = snap, anchor
        self.ids = np.asarray(anchor.support)
        self.e = snap.axes[self.ids]
        c, s, d = self.e.shape
        n = snap.n_old
        k = np.zeros((c, s+1, s+1))
        k[:, :s, :s] = ridge_blocks(snap, self.e)
        k[:, s, s] = 1
        # Push the OLD raw [x, 1] moments through the CURRENT centering map.
        transform = np.zeros((n, s+1, d+1))
        transform[:, :s, :d] = self.e[:n]
        transform[:, :s, d] = -(self.e[:n] @ snap.stats.mean)
        transform[:, s, d] = 1.
        k[:n] += transform @ snap.old.augmented @ transform.transpose(0, 2, 1)
        self.chol = np.linalg.cholesky((k + k.transpose(0, 2, 1))/2)
        self.inverse = np.linalg.inv(self.chol)
        self.initial = self.pack(anchor)
        self.base_risk = risk(snap, anchor)

    def pack(self, head):
        if head.support != self.anchor.support:
            raise ValueError("cross-support local coordinates")
        w = np.take_along_axis(head.weight, self.ids, axis=1)
        return np.column_stack((w, head.bias + slopes(head, self.snap.axes) @ self.snap.stats.mean))

    def unpack(self, theta):
        weight = np.zeros_like(self.anchor.weight)
        np.put_along_axis(weight, self.ids, theta[:, :-1], axis=1)
        bias = theta[:, -1] - rows_dot(theta[:, :-1], self.e @ self.snap.stats.mean)
        return Head(self.anchor.classes, self.anchor.support, weight, bias, self.anchor.fit)

    def decode(self, x):
        return self.unpack(self.initial + np.einsum("cji,cj->ci", self.inverse,
                                                   x.reshape(self.initial.shape)))

    def gradients(self, head, graph, m, std):
        # Accumulate outgoing minus incoming derivatives in the common visual space.
        a = slopes(head, self.snap.axes)
        means = self.snap.stats.means - self.snap.stats.mean
        h = graph.weights / std
        signed = h.sum(axis=2) - h.sum(axis=1)
        g = h.sum(axis=2)[:, :, None] * means - h.transpose(0, 2, 1) @ means
        b = graph.weights * m / std**2
        b = b + b.transpose(0, 2, 1)
        al = a @ graph.metric
        g -= b.sum(axis=2)[:, :, None]*al - b @ al
        raw = np.concatenate((np.einsum("gcd,csd->gcs", g, self.e), signed[:, :, None]), axis=2)
        white = np.einsum("cij,gcj->gci", self.inverse, raw)
        return raw, white.reshape(4, -1)


@dataclass
class Direction:
    p: np.ndarray
    eta: float
    dual: np.ndarray
    derivatives: np.ndarray
    residual: float


def _strict_dual(g, normal):
    # Project onto the four-gradient convex hull plus the optional normal ray.
    best = None
    for width in range(1, 5):
        for subset in combinations(range(4), width):
            for ray in range(1 + int(normal is not None)):
                first, *others = subset
                cols = [g[k] - g[first] for k in others]
                if ray:
                    cols.append(normal)
                coeff = (np.linalg.lstsq(np.stack(cols, axis=1), -g[first], rcond=None)[0]
                         if cols else np.empty(0))
                weights = np.zeros(4 + int(normal is not None))
                weights[others] = coeff[:len(others)]
                weights[first] = 1 - weights.sum()
                if ray:
                    weights[-1] = coeff[-1]
                if weights.min() < -1e-11:
                    continue
                weights = np.maximum(weights, 0.)
                weights /= weights[:4].sum()
                z = weights[:4] @ g
                if ray:
                    z += weights[-1]*normal
                norm = np.linalg.norm(z)
                if best is None or norm < best[0]:
                    best = norm, weights
    return best[1]


def solve_direction(g, normal=None, strict=False):
    """g is ordered OO, NO, ON, NN. The normal points INWARD."""
    if (g.ndim != 2 or g.shape[0] != 4 or not np.isfinite(g).all()
            or (normal is not None and (normal.shape != (g.shape[1],)
                                       or not np.isfinite(normal).all()))):
        raise SolverError("invalid gradients")
    scale = np.linalg.norm(g, axis=1).max()
    if scale == 0:
        dual = np.array([.5, .5, 0., 0.])
        return Direction(np.zeros(g.shape[1]), 0., dual if normal is None else np.r_[dual, 0.],
                         np.zeros(4), 0.)
    a = g/scale
    cone = a if normal is None else np.vstack((a, normal))
    if strict:
        dual = _strict_dual(a, normal)
    else:
        mat = np.vstack((a[0]-a[1], cone[2:])).T
        upper = np.full(mat.shape[1], np.inf)
        upper[0] = 1
        solution = lsq_linear(mat, -a[1], bounds=(np.zeros_like(upper), upper),
                              method="bvls", tol=1e-13)
        if not solution.success or not np.isfinite(solution.x).all():
            raise SolverError(str(solution.message))
        dual = np.r_[solution.x[0], 1-solution.x[0], solution.x[1:]]
    z = dual @ cone
    eta = np.linalg.norm(z)
    if not np.isfinite(eta) or dual.min() < -1e-10:
        raise SolverError("invalid dual")
    if eta < 1e-10:
        p = np.zeros_like(z)
        eta = 0.
    else:
        p = z/eta
    count = 4 if strict else 2
    slack = cone @ p
    slack[:count] -= eta
    residual = max(float(-slack.min()), float(abs(slack @ dual)),
                   abs(dual[:count].sum()-1), abs(eta-np.linalg.norm(z)))
    if residual > 1e-7:
        raise SolverError(f"direction KKT residual {residual}")
    if normal is not None:
        dual[-1] *= scale
    return Direction(p, float(eta*scale), dual, g @ p, residual)


def direction_diagnostics(g, normal, eta):
    """Counterfactuals for the ordinary two-target problem at the same point."""
    result = {}
    for label, removed in (("eta_targets_only", [2, 3]), ("eta_without_ON", [2]),
                           ("eta_without_NN", [3])):
        trial = g.copy()
        trial[removed] = 0.
        result[label] = solve_direction(trial, normal).eta
    result["eta_without_boundary"] = solve_direction(g).eta if normal is not None else eta
    # Separate, explicitly unconstrained baseline for distinguishing cancellations.
    if normal is None:
        result["eta_targets_unconstrained"] = result["eta_targets_only"]
    else:
        targets = g.copy()
        targets[2:] = 0.
        result["eta_targets_unconstrained"] = solve_direction(targets).eta
    return result


def project_ball(x, step, radius):
    trial = x + step
    length = np.linalg.norm(trial)
    if not np.isfinite(length):
        raise ArithmeticError("nonfinite projection")
    return trial if length <= radius else trial * (radius / length)


def straight_limit(x, p, budget):
    """Diagnostic only. Projected steps can move further along the sphere."""
    a, b = float(p @ p), float(x @ p)
    slack = max(0., budget - x @ x)
    root = np.sqrt(b*b + a*slack)
    return slack / (root+b) if b > 0 else (root-b)/a


def segment_minimum(a, b, metric):
    """Minimum variance over all pairs and the actual (possibly projected) segment."""
    i, j = np.triu_indices(len(a), 1)
    delta = b-a
    # All pairwise scalar products without allocating C*C*d tensors.
    def pair(x, y):
        g = x @ metric @ y.T
        return g[i, i]+g[j, j]-g[i, j]-g[j, i]
    cross, energy = pair(a, delta), pair(delta, delta)
    t = np.clip(np.divide(-cross, energy, out=np.zeros_like(cross), where=energy > 0), 0., 1.)
    return float(np.min(pair(a, a) + 2*t*cross + t*t*energy))


def edge_summary(graph, ref, now, counts):
    floor = graph.floors(ref, counts)
    mask = ~np.eye(len(now), dtype=bool)
    slack = now - floor
    violation = mask & (slack < -close_bound(floor))
    diffs = graph.groups(now) - graph.groups(ref)
    active = np.argwhere(mask & (np.abs(slack) <= close_bound(floor)))
    worst = np.unravel_index(np.argmin(np.where(mask, slack, np.inf)), slack.shape)
    return dict(groups=graph.groups(now), delta=diffs, minimum_slack=slack[worst],
                largest_violation=-slack[worst] if violation.any() else 0.,
                worst_pair=worst, failed_groups=[key for key, d, tol in
                                               zip(GROUPS, diffs, close_bound(graph.groups(ref)))
                                               if d < -tol],
                active_edges=active, violations=int(violation.sum()),
                passed=bool(not violation.any() and np.all(diffs >= -close_bound(graph.groups(ref)))))


def overall(snap, graph, heads):
    """One common visual coordinate system, even when the local IDs differ."""
    params = {k: slope_params(h, snap.axes) for k, h in heads.items()}
    margins_all = {k: margins(snap.stats, p[:, :-1], p[:, -1], graph.metric)[0]
                   for k, p in params.items()}
    comparisons = {}
    n = snap.n_old
    for source, dest in (("R00", "R01"), ("R10", "R11"), ("R00", "R10"), ("R00", "R11")):
        summary = edge_summary(graph, margins_all[source], margins_all[dest], snap.stats.counts)
        change = params[dest] - params[source]
        rms = np.sqrt(np.maximum(0., rows_dot(change @ snap.stats.augmented, change)))
        energy = rows_dot(params[source] @ snap.stats.augmented, params[source])
        old_energy = np.sum((params[source][:n] @ snap.old.augmented)*params[source][:n])
        d = drift(snap, heads[source], heads[dest])
        original = risk(snap, heads[source])
        current = risk(snap, heads[dest])
        comparisons[f"{dest}-{source}"] = dict(
            **summary, rms=rms, rms_ratio=[r/np.sqrt(e) if e > 0 else None
                                           for r, e in zip(rms, energy)],
            rms_quantiles={key: np.percentile(group, [50, 90, 100])
                           for key, group in (("old", rms[:n]), ("new", rms[n:]))},
            risk=current, risk_delta=current-original, risk_ratio=current/original,
            drift=d, relative_drift=d/old_energy if old_energy > 0 else None)
    ds = (params["R10"] - params["R00"])[:n]
    dh = (params["R11"] - params["R10"])[:n]
    cross = 2*np.sum((ds @ snap.old.augmented)*dh)
    comparisons["R11-R00"]["drift_cross"] = cross
    np.testing.assert_allclose(comparisons["R11-R00"]["drift"], cross +
                               comparisons["R10-R00"]["drift"] + comparisons["R11-R10"]["drift"],
                               atol=1e-12, rtol=1e-8)
    np.testing.assert_allclose(comparisons["R11-R00"]["risk_delta"],
                               comparisons["R10-R00"]["risk_delta"] + comparisons["R11-R10"]["risk_delta"],
                               atol=1e-12, rtol=1e-8)
    for arm in ("R00", "R10"):
        margins_all[arm+"_floor"] = graph.floors(margins_all[arm], snap.stats.counts)
    return comparisons, margins_all


def direct_margins(snap, graph, head):
    """Independent FP64 recomputation using explicit support columns and pair differences."""
    e = snap.axes[np.array(head.support)]
    w = np.take_along_axis(head.weight, np.array(head.support), axis=1)
    a = np.sum(w[:, :, None]*e, axis=1)
    result = np.zeros((len(a), len(a)))
    for i in range(len(a)):
        d = a[i]-a
        v = rows_dot(d @ graph.metric, d)
        v[i] = 1.
        if v.min() <= 1e-14:
            raise DegenerateMargin("reference verification failed")
        result[i] = (d @ snap.stats.means[i] + head.bias[i]-head.bias) / np.sqrt(v)
    return result


def verify_step(coords, graph, before, head, x, budget, anchor_m, now, required):
    snap = coords.snap
    delta = coords.pack(head)-coords.initial
    recovered = np.einsum("cji,cj->ci", coords.chol, delta).ravel()
    np.testing.assert_allclose(recovered, x, atol=1e-12, rtol=1e-8)
    used = float(x @ x)
    h = ridge_blocks(snap, coords.e)
    ex = float(np.einsum("ci,cij,cj->", delta[:, :-1], h, delta[:, :-1]) + delta[:, -1] @ delta[:, -1])
    d = drift(snap, coords.anchor, head)
    np.testing.assert_allclose(risk(snap, head) - coords.base_risk, ex, atol=1e-12, rtol=1e-8)
    np.testing.assert_allclose((ex+d)/budget, used/budget, atol=1e-10, rtol=1e-8)
    check = direct_margins(snap, graph, head)
    np.testing.assert_allclose(check, now, atol=1e-10, rtol=1e-8)
    summary = edge_summary(graph, anchor_m, check, snap.stats.counts)
    gains = graph.groups(check) - graph.groups(before)
    if (not summary["passed"] or used/budget > 1+RTOL or (gains[:2] < required-1e-12).any()
            or (gains[2:] < -close_bound(graph.groups(before)[2:])-1e-12).any()):
        raise ArithmeticError("independent step verification failed")
    return dict(**summary, used=used, remaining=max(0., budget-used), risk_change=ex, drift=d,
                used_fraction=used/budget)


def line_search(coords, graph, x, head, m, origin, floors, budget, direction):
    snap = coords.snap
    a = slopes(head, snap.axes)
    old = graph.groups(m)
    baseline = graph.groups(origin)
    bound = np.maximum(old[2:], baseline[2:])
    radius = np.sqrt(budget)
    rejected = []
    eta_dir = float(min(direction.derivatives[:2]))
    if eta_dir <= 0:
        raise SolverError("nonpositive primal direction")
    for trial in range(24):
        alpha = radius * .5**trial
        y = project_ball(x, alpha*direction.p, radius)
        length = float(np.linalg.norm(y-x))
        faults = []
        attempt = dict(alpha=alpha, displacement=length, failures=faults)
        proposed = coords.decode(y)
        b = slopes(proposed, snap.axes)
        minimum = segment_minimum(a, b, graph.metric)
        if not np.isfinite(minimum):
            raise DegenerateMargin("nonfinite projected segment")
        if minimum <= 1e-14:
            faults.append("variance")
            rejected.append(attempt)
            continue
        now, std, _ = margins(snap.stats, b, proposed.bias, graph.metric)
        phi = graph.groups(now)
        attempt["actual"] = phi-old
        required = np.maximum(.1*alpha*eta_dir, close_bound(old[:2]))
        if np.any(phi[:2]-old[:2] < required):
            faults.append("ascent")
        guard_fail = phi[2:] < bound - close_bound(bound)
        if np.any(guard_fail):
            faults.append("protection")
            attempt["failed_protections"] = [k for k, failed in zip(GROUPS[2:], guard_fail) if failed]
        violations = now < floors-close_bound(floors)
        if violations.any():
            faults.append("edge_floor")
            attempt.update(blockers=np.argwhere(violations)[:5], failed_edges=violations.sum())
        if faults:
            rejected.append(attempt)
            continue
        verified = verify_step(coords, graph, m, proposed, y, budget, origin, now, required)
        prev, current = coords.pack(head), coords.pack(proposed)
        anchor_norms = np.linalg.norm(slopes(coords.anchor, snap.axes), axis=1)
        row_change = (b-a) @ snap.stats.covariance
        rms_centered = np.sqrt(np.maximum(0., rows_dot(row_change, b-a)))
        norms = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
        cos = np.divide(rows_dot(a, b), norms, out=np.full(len(a), np.nan), where=norms > 0)
        detail = dict(**verified, predicted=alpha*direction.derivatives, actual=phi-old,
                      minimum_required=required, target_slack=phi[:2]-old[:2]-required,
                      protection_slack=phi[2:]-bound, protection_tol=close_bound(bound),
                      protection_needs_tol=[k for k, value, limit in zip(GROUPS[2:], phi[2:], bound)
                                            if value < limit],
                      active_protections=[key for key, value, limit in zip(GROUPS[2:], phi[2:], bound)
                                          if abs(value-limit) <= close_bound(limit)],
                      min_gain=min((phi-old)[:2]), predicted_min=alpha*eta_dir,
                      realization=min((phi-old)[:2])/(alpha*eta_dir),
                      alpha=alpha, projected_step=length, budget_active=y@y >= budget*(1-RTOL),
                      coordinate_change=np.linalg.norm(current-prev), delta_x=y-x,
                      bias_delta=proposed.bias-head.bias,
                      weight_norm=np.linalg.norm(current[:, :-1], axis=1),
                      weight_change=np.linalg.norm(current[:, :-1]-prev[:, :-1], axis=1),
                      centered_score_rms_change=rms_centered, slope_norm=np.linalg.norm(b, axis=1),
                      slope_ratio=[v/u if u > 0 else None for v, u in
                                   zip(np.linalg.norm(b, axis=1), anchor_norms)],
                      rotation_degrees=[float(np.degrees(np.arccos(np.clip(z, -1, 1))))
                                        if np.isfinite(z) else None for z in cos],
                      min_segment_variance=minimum, backtracks=trial)
        return (y, proposed, now, std, detail), rejected
    return None, rejected


def _candidate(coords, graph, x, head, m, origin, floors, budget, g, normal, strict, turn):
    """Test one direction without advancing any of the current iterate's state."""
    direction = solve_direction(g, normal, strict)
    if not strict:
        turn.update(direction_diagnostics(g, normal, direction.eta))
    attempt = dict(strict=strict, dual=direction.dual, eta=direction.eta,
                   derivatives=direction.derivatives, residual=direction.residual,
                   direction=direction.p, budget_prediction=np.sqrt(budget)*direction.eta,
                   rejected=[], feasible=False)
    turn["attempts"].append(attempt)
    levels = np.full(4, direction.eta)
    if not strict:
        levels[2:] = 0.
    attempt["active_groups"] = [name for name, value, target in
                                zip(GROUPS, direction.derivatives, levels)
                                if abs(value-target) <= close_bound(target)]
    if normal is not None:
        attempt["inward_product"] = normal @ direction.p
    if direction.eta == 0:
        attempt["eta_targets_only"] = turn["eta_targets_only"]
        if strict:
            free = solve_direction(g, strict=True).eta if normal is not None else 0.
            attempt.update(eta_without_boundary=free,
                           stop="budget_limit" if free > 0 else "protection_blocked")
        else:
            attempt["eta_without_boundary"] = turn["eta_without_boundary"]
            if turn["eta_targets_unconstrained"] == 0:
                attempt.update(stop="no_common_direction", zero_cause="targets")
            elif turn["eta_without_boundary"] > 0:
                cause = "joint_conflict" if turn["eta_targets_only"] > 0 else "boundary"
                attempt.update(stop="budget_limit", zero_cause=cause)
            elif turn["eta_targets_only"] > 0:
                attempt.update(stop="protection_blocked", zero_cause="protection")
            else:
                attempt.update(stop="budget_limit", zero_cause="both_independently_block")
        return None
    attempt["straight_limit"] = straight_limit(x, direction.p, budget)
    result, rejected = line_search(coords, graph, x, head, m, origin, floors, budget, direction)
    attempt["rejected"] = rejected
    attempt["largest_rejected_solely_for"] = {
        reason: max((row["alpha"] for row in rejected if row["failures"] == [reason]),
                    default=None)
        for reason in ("variance", "edge_floor", "protection", "ascent")}
    if result is not None:
        detail = result[-1]
        attempt.update(feasible=True, candidate={k: detail[k] for k in (
            "actual", "min_gain", "backtracks", "alpha", "projected_step", "used_fraction",
            "minimum_slack", "protection_slack", "protection_needs_tol")})
        return result
    failures = {reason for item in rejected for reason in item["failures"]}
    if failures == {"variance"}:
        attempt["stop"] = "numerical_degeneracy"
    elif failures & {"protection", "edge_floor"}:
        attempt["stop"] = "protection_blocked"
    elif normal is not None:
        attempt["stop"] = "budget_limit"
    else:
        attempt["stop"] = "insufficient_ascent"
    return None


def strict_trigger(strategy, ordinary):
    if strategy == "C":
        return "always"
    if ordinary["feasible"]:
        if strategy == "B" and ordinary["candidate"]["protection_needs_tol"]:
            return "tolerance"
    elif (ordinary["eta"] > 0 and
          min(ordinary["derivatives"][2:]) <= close_bound(ordinary["eta"]) and
          any("protection" in r["failures"] for r in ordinary["rejected"])):
        return "recovery"
    return None


def choose_candidate(attempts):
    """Prefer the ordinary direction on an exact FP64 tie, never round the gains."""
    feasible = [i for i, item in enumerate(attempts) if item["feasible"]]
    return max(feasible, key=lambda i: min(attempts[i]["candidate"]["actual"][:2]), default=None)


def solve_joint(snap, anchor, graph, budget, max_updates=4, strategy=DEFAULT_STRATEGY):
    if strategy not in STRATEGIES or max_updates < 0 or not np.isfinite(budget) or budget < 0:
        raise ValueError("invalid joint settings")
    coords = Coordinates(snap, anchor)
    head, first = anchor, None
    m, std, _ = margins(snap.stats, slopes(head, snap.axes), head.bias, graph.metric)
    origin = direct_margins(snap, graph, anchor)
    np.testing.assert_allclose(m, origin, atol=1e-10, rtol=1e-8)
    floors = graph.floors(origin, snap.stats.counts)
    x = np.zeros(coords.initial.size)
    log = []
    accepted = 0
    stop = "update_cap" if budget else "budget_limit"
    for index in range(max_updates if budget else 0):
        raw, g = coords.gradients(head, graph, m, std)
        boundary = x @ x >= budget*(1-RTOL)
        normal = -x / np.linalg.norm(x) if boundary else None
        turn = dict(iteration=index+1, gradient_norms=np.linalg.norm(raw, axis=(1, 2)),
                    white_norms=np.linalg.norm(g, axis=1), boundary=boundary, attempts=[],
                    selected_attempt=None, selected_direction=None, recovery=False)
        log.append(turn)
        args = (coords, graph, x, head, m, origin, floors, budget, g, normal)
        candidates = [_candidate(*args, False, turn)]
        ordinary = turn["attempts"][0]
        turn["strict_trigger"] = strict_trigger(strategy, ordinary)
        if turn["strict_trigger"] is not None:
            candidates.append(_candidate(*args, True, turn))
        selected = choose_candidate(turn["attempts"])
        if selected is None:
            # A/B retain the original recovery stop code. C records both failures.
            last = 1 if turn["strict_trigger"] == "recovery" else 0
            stop = turn["attempts"][last]["stop"]
            break
        winner = turn["attempts"][selected]
        turn.update(selected_attempt=selected,
                    selected_direction="strict" if winner["strict"] else "ordinary",
                    recovery=winner["strict"] and not ordinary["feasible"])
        x, head, m, std, turn["accepted"] = candidates[selected]
        turn["accepted"]["projected_prediction"] = g @ turn["accepted"]["delta_x"]
        accepted += 1
        if first is None:
            first = head
    strict_steps = sum(t["selected_direction"] == "strict" for t in log)
    summary = edge_summary(graph, origin, m, snap.stats.counts)
    return head, first, dict(iterations=log, accepted=accepted, stop=stop, strategy=strategy,
                             ordinary_steps=accepted-strict_steps, strict_steps=strict_steps,
                             recovery_steps=sum(t["recovery"] for t in log),
                             early_stop=accepted < max_updates, at_cap=accepted == max_updates,
                             local_pass=summary["passed"] and accepted > 0,
                             local_safe=summary["passed"], initial=graph.groups(origin),
                             final=summary["groups"], budget=budget, used=x@x)
