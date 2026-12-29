"""Frozen R00 competition graph and classifier-independent support exchanges."""
from dataclasses import dataclass
import re

import numpy as np
from scipy import linalg

GROUPS = ("OO", "NO", "ON", "NN")
REASONS = ("class_name", "nonvisual", "no_variance", "axis_reversal",
           "response_reversal", "redundant", "no_target_gain", "no_net_gain")
STATES = ("LL", "LU", "UL", "UU")


def within_metric(stats):
    v = stats.within
    values, basis = np.linalg.eigh((v + v.T) / 2)
    if values.min() < -1e-10:
        raise ValueError("indefinite within-class covariance")
    return (basis * np.maximum(values, 0.)) @ basis.T + 1e-6 * np.eye(len(v))


def rows_dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def slopes(head, axes):
    ids = np.asarray(head.support)
    return np.einsum("ij,ijd->id", np.take_along_axis(head.weight, ids, axis=1), axes[ids])


class DegenerateMargin(ArithmeticError):
    pass


def margins(stats, a, bias, metric):
    scores = stats.means @ a.T + bias
    gram = (a @ metric) @ a.T
    var = gram.diagonal()[:, None] + gram.diagonal() - 2 * gram
    np.fill_diagonal(var, 1.)
    if not np.isfinite(var).all() or not np.isfinite(scores).all() or var.min() <= 1e-14:
        raise DegenerateMargin("non-finite scores or degenerate pair variance")
    std = np.sqrt(var)
    return (scores.diagonal()[:, None] - scores) / std, std, scores


@dataclass(frozen=True)
class Graph:
    metric: np.ndarray
    masks: np.ndarray   # OO, NO (targets), ON, NN (guards)
    rivals: np.ndarray
    weights: np.ndarray

    def groups(self, values):
        return np.einsum("gij,ij->g", self.weights, values)

    def floors(self, reference, counts):
        # Non-target pairs may approach, but not cross, the reference hard region.
        limit = reference.copy()
        for i, group in enumerate(self.rivals):
            k = min(5, len(group)) - 1
            threshold = np.partition(reference[i, group], k)[k]
            limit[i, group] = np.minimum(reference[i, group], threshold)
        selected = self.masks.any(axis=0)
        limit[selected] = reference[selected]
        limit -= 1 / np.sqrt(counts[:, None] - 1)
        np.fill_diagonal(limit, 0.)
        return limit


def build_graph(snapshot):
    n = snapshot.n_old
    stats = snapshot.stats
    c = len(stats.classes)
    if min(n, c - n) < 2:
        raise ValueError("four groups require at least two old and two new classes")
    metric = within_metric(stats)
    a = slopes(snapshot.base, snapshot.axes)
    m, _, scores = margins(stats, a, snapshot.base.bias, metric)
    labels = np.asarray(stats.classes)
    masks = np.zeros((4, c, c), bool)
    rivals = []
    for i in range(c):
        old = np.arange(n)
        old = old[old != i]
        new = np.arange(n, c)
        key = -scores[i] if i < n else m[i]
        ranked = old[np.lexsort((labels[old], key[old]))]
        rivals.append(ranked)
        target = int(i >= n)
        masks[target, i, ranked[:5]] = True
        masks[target + 2, i, new[new != i]] = True
    weights = masks / np.maximum(1, masks.sum(axis=2, keepdims=True))
    weights /= masks.any(axis=2).sum(axis=1)[:, None, None]
    return Graph(metric, masks, tuple(rivals), weights)


def no_row_effects(snap, graph, rebuilt, ledger):
    """Post-selection only. Four row combinations use the fixed R00 NO neighbors."""
    n = snap.n_old
    base = snap.base
    a0, a1 = slopes(base, snap.axes), slopes(rebuilt, snap.axes)
    old0, old1 = a0[:n], a1[:n]
    new0, new1 = a0[n:], a1[n:]
    means = snap.stats.means[n:]
    labels = np.asarray(base.classes[:n])
    selected = graph.masks[1, n:, :n]

    def cross(new, old, new_bias, old_bias):
        q = (rows_dot(means, new)+new_bias)[:, None] - (means @ old.T+old_bias)
        d = new[:, None, :]-old
        v = np.sum((d @ graph.metric)*d, axis=-1)
        if not np.isfinite(v).all() or not np.isfinite(q).all() or (v <= 1e-14).any():
            raise DegenerateMargin("invalid NO counterfactual pair")
        return q / np.sqrt(v), q, np.sqrt(v)

    m00, q00, s00 = cross(new0, old0, base.bias[n:], base.bias[:n])
    m10, q10, _ = cross(new1, old0, rebuilt.bias[n:], base.bias[:n])
    m01, q01, _ = cross(new0, old1, base.bias[n:], rebuilt.bias[:n])
    m11, q11, _ = cross(new1, old1, rebuilt.bias[n:], rebuilt.bias[:n])
    interaction = m11-m10-m01+m00
    delta = m11-m00
    # Additive decomposition at the original scale, then isolate restandardization.
    own_score = (q10-q00)/s00
    rival_score = (q01-q00)/s00
    scaling = m11-q11/s00
    np.testing.assert_allclose(own_score+rival_score+scaling, delta, atol=1e-12, rtol=1e-8)
    paths = [row["path"] for row in ledger["rows"]]
    crossed = np.array([sum(e["state"] in ("LU", "UL") for e in path) for path in paths])
    result = []
    for i, mask in enumerate(selected):
        row = n+i
        ids = np.flatnonzero(mask)
        ranked = np.lexsort((labels, m11[i]))[:len(ids)]
        def avg(matrix):
            return float(matrix[i, mask].mean())
        values = dict(original=avg(m00), new_only=avg(m10), old_only=avg(m01), both=avg(m11))
        result.append(dict(label=base.classes[row], **values,
                           new_delta=avg(m10-m00), old_delta=avg(m01-m00),
                           interaction=avg(interaction), delta=avg(delta),
                           new_share=avg(m10-m00+interaction/2),
                           old_share=avg(m01-m00+interaction/2),
                           own_score=avg(own_score), rival_score=avg(rival_score),
                           scaling=avg(scaling), all_old=float(delta[i].mean()),
                           outside=float(delta[i, ~mask].mean()) if (~mask).any() else None,
                           retained_top_k=int(mask[ranked].sum()), k=len(ids),
                           new_cross=int(crossed[row]), rival_cross=int(crossed[ids].sum()),
                           gain_u=sum(e["delta_u"] for e in paths[row])))
    return result


def semantic_audit(snap, names):
    """No future class names. Use the actual and original columns over training moments."""
    e, t = snap.axes, snap.text
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(names[c].casefold())
                                            for c in snap.stats.classes) + r")\b")
    q, cov = snap.stats.second, snap.stats.covariance
    eq, tq = e @ q, t @ q
    ev, tv = e @ cov, t @ cov
    xy, angle = rows_dot(eq, t), rows_dot(e, t)
    ve, vt = rows_dot(ev, e), rows_dot(tv, t)
    failure = np.array([
        [bool(pattern.search(w["text"].casefold())) or "source_class_name" in w["flags"],
         "check_nonvisual" in w["flags"]] for w in snap.words], dtype=np.uint8)
    flags = failure[:, 0] + 2 * failure[:, 1] + 4 * ((ve <= 1e-12) | (vt <= 1e-12))
    flags += 8 * (angle <= 0) + 16 * (xy <= 0)
    def cosine(x, xx, yy):
        ok = (xx > 1e-14) & (yy > 1e-14)
        return np.divide(x, np.sqrt(np.maximum(0, xx * yy)),
                         out=np.full(len(x), np.nan), where=ok)
    return dict(flags=flags, angle_cosine=angle,
                response_cosine=cosine(xy, rows_dot(eq, e), rows_dot(tq, t)),
                centered_cosine=cosine(rows_dot(ev, t), ve, vt),
                born=np.array([w["born"] for w in snap.words]),
                learned_at=snap.learned_at, used_at=snap.used_at,
                changed=np.any(e != t, axis=1))


def basis(rows):
    _, s, vt = linalg.svd(rows, full_matrices=False)
    return vt[s > s[0] * max(rows.shape) * np.finfo(float).eps]


class Deletions:
    """Whitened rows. Deleting one row removes at most one orthogonal direction."""
    def __init__(self, rows, deltas):
        u, s, vt = linalg.svd(rows, full_matrices=False)
        rank = int(np.sum(s > max(rows.shape) * np.finfo(float).eps * s[0]))
        self.space = vt[:rank]
        self.target = self.space @ deltas
        self.fisher = np.sum(self.target**2, axis=0)
        if rank == len(rows):
            # Dual row k is orthogonal to all rows except k.
            exclusive = u @ (vt / s[:, None])
            exclusive /= np.linalg.norm(exclusive, axis=1)[:, None]
        else:
            exclusive = np.zeros_like(rows)
            for k, row in enumerate(rows):
                other = basis(np.delete(rows, k, axis=0))
                if len(other) < rank:
                    residual = row - row @ other.T @ other
                    exclusive[k] = residual / np.linalg.norm(residual)
        self.exclusive = exclusive
        self.lost = exclusive @ deltas
        self.deltas = deltas

    def exchanges(self, candidates, slots):
        """Return F after each exchange, and independent near-duplicate flags."""
        projection = candidates @ self.space.T
        energy = rows_dot(candidates, candidates)
        remaining = np.maximum(0., energy - rows_dot(projection, projection))
        z = candidates @ self.exclusive[slots].T
        denom = remaining[:, None] + z**2
        repeated = denom <= 1e-6 * energy[:, None]
        # The residual at deletion is the full residual plus the removed component.
        full = candidates @ self.deltas - projection @ self.target
        lost = self.lost[slots]
        gain = full[:, None, :] + z[:, :, None] * lost
        np.square(gain, out=gain)
        np.divide(gain, denom[:, :, None], out=gain, where=~repeated[:, :, None])
        gain[repeated] = 0.  # undefined comparisons are excluded from utility tests
        gain += np.maximum(0., self.fisher - lost**2)
        return gain, repeated


def tally(hist):
    flags = np.arange(len(hist))
    total = int(hist.sum())
    valid = int(hist[0])
    first, independent, sole = {}, {}, {}
    for k, label in enumerate(REASONS):
        bit = 1 << k
        first[label] = int(hist[(flags & (2 * bit - 1)) == bit].sum())
        independent[label] = int(hist[(flags & bit) != 0].sum())
        sole[label] = int(hist[bit])
    if valid + sum(first.values()) != total:
        raise ArithmeticError("rejection ledger mismatch")
    return dict(total=total, feasible=valid, first_reject=first, independent=independent,
                exclusive=sole, multiple=total-valid-sum(sole.values()),
                undefined_gain=independent["redundant"],
                bitmap={int(i): int(hist[i]) for i in np.flatnonzero(hist)})


def _best(valid, delta, primary, source, contrast, ids, removed):
    if not valid.any():
        return None
    # Only lexsort actual ties, not millions of losing candidates.
    best = np.max(delta, where=valid, initial=-np.inf)
    a, b = np.nonzero(valid & (delta == best))
    k = np.lexsort((removed[b], ids[a], -contrast[a], -source[a], -primary[a, b]))[0]
    i, j = a[k], b[k]
    key = (delta[i, j], primary[i, j], source[i], contrast[i], -ids[i], -removed[j])
    return key, i, j


def _search(snap, i, graph, audit, white, means, text_means, cap, block):
    original = snap.base.support[i]
    support = np.array(original)
    slots = np.arange(len(support))
    n = snap.n_old
    targets = graph.rivals[i][:5]
    guards = np.flatnonzero(graph.masks[2 + int(i >= n), i])
    opponents = np.r_[targets, guards]
    relevant = {snap.stats.classes[k] for k in [i, *targets]}
    source = np.array([int(any(v["class"] in relevant for v in w["sources"]))
                       for w in snap.words])
    contrast = np.max(np.abs(text_means[i] - text_means[targets]), axis=0)
    deltas = (means[i] - means[opponents]).T
    cut = len(targets)
    def utility(f):
        log = np.log1p(f)
        return log[..., :cut].mean(-1), log[..., cut:].mean(-1)

    m = len(white)
    learned = snap.learned_at >= 0
    later = audit["born"] > snap.births[i]
    eligible = np.ones(m, bool)
    eligible[support] = False
    rounds = []
    path = []
    stop = "cap"
    base_guard = None
    for iteration in range(cap):
        if not len(slots) or not eligible.any():
            stop = "exhausted"
            break
        model = Deletions(white[support], deltas)
        target, guard = utility(model.fisher)
        if base_guard is None:
            base_guard = guard
        cost = max(0., base_guard - guard)
        current = target - cost
        removed = support[slots]
        pool = np.flatnonzero(eligible)
        hist = np.zeros((4, 2, 256), dtype=np.int64)
        top = matched = None
        examples = {}
        for start in range(0, len(pool), block):
            ids = pool[start:start+block]
            values, duplicate = model.exchanges(white[ids], slots)
            u, v = utility(values)
            primary = u - target
            penalty = np.maximum(0., base_guard - v)
            delta = u - penalty - current
            code = audit["flags"][ids, None] + 32 * duplicate
            code += 64 * (~duplicate & (primary <= 1e-10 * max(1., abs(target))))
            code += 128 * (~duplicate & (delta <= 1e-10 * max(1., abs(current))))
            state = 2 * (~learned[removed])[None, :] + (~learned[ids])[:, None]
            index = code + 256 * (2 * state + later[ids, None])
            hist += np.bincount(index.ravel(), minlength=hist.size).reshape(hist.shape)
            for k, label in enumerate(REASONS):
                if label not in examples:
                    hit = (code & (1 << k)) != 0
                    if hit.any():
                        a, b = np.unravel_index(hit.argmax(), hit.shape)
                        examples[label] = dict(incoming=ids[a], outgoing=removed[b], mask=code[a, b])
            valid = code == 0
            same = valid & ((state == 0) | (state == 3))
            if same.any():
                value = float(delta[same].max())
                matched = value if matched is None else max(matched, value)
            pick = _best(valid, delta, primary, source[ids], contrast[ids], ids, removed)
            if pick is None:
                continue
            key, a, b = pick
            if top is None or key > top[0]:
                entry = dict(round=iteration+1, slot=slots[b], incoming=ids[a],
                             outgoing=removed[b], state=STATES[state[a, b]],
                             born=audit["born"][ids[a]], out_born=audit["born"][removed[b]],
                             learned_at=snap.learned_at[ids[a]], out_learned_at=snap.learned_at[removed[b]],
                             first_used=snap.used_at[ids[a]], out_first_used=snap.used_at[removed[b]],
                             contrast_by_rival=text_means[i, ids[a]]-text_means[targets, ids[a]],
                             later=later[ids[a]], fresh=audit["born"][ids[a]] == snap.t,
                             primary=u[a, b], guard=v[a, b], guard_loss=penalty[a, b],
                             delta_u=primary[a, b], delta_guard=v[a, b]-guard,
                             delta_j=delta[a, b], fisher_delta=values[a, b]-model.fisher,
                             source_match=source[ids[a]], text_contrast=contrast[ids[a]])
                top = key, entry
        summary = tally(hist.sum(axis=(0, 1)))
        strata = {name: {age: {int(k): int(h[k]) for k in np.flatnonzero(h)}
                         for age, h in zip(("earlier_or_same", "later"), pair)}
                  for name, pair in zip(STATES, hist)}
        rounds.append(dict(visible=m, candidates=len(pool), learned=learned[pool].sum(),
                           fresh=(audit["born"][pool] == snap.t).sum(), later=later[pool].sum(),
                           lexical_ok=((audit["flags"][pool] & 3) == 0).sum(),
                           target=target, guard=guard, utility=current, counts=summary,
                           by_state_and_age=strata, matched_best=matched, examples=examples,
                           matched_gap=top[0][0]-matched if matched is not None else None,
                           word_flags={label: np.count_nonzero(audit["flags"][pool] & (1 << k))
                                       for k, label in enumerate(REASONS[:5])},
                           unselected=summary["feasible"] - int(top is not None)))
        if top is None:
            stop = "no_feasible_gain"
            break
        entry = top[1]
        eligible[entry["incoming"]] = False
        support[entry["slot"]] = entry["incoming"]
        slots = slots[slots != entry["slot"]]
        entry["prefix"] = support.copy()
        path.append(entry)
    return tuple(support.tolist()), dict(label=snap.stats.classes[i], birth=snap.births[i],
                                         opponents=opponents, rounds=rounds, path=path, stop=stop)


def exchange_support(snap, graph, audit, cap=4, block=512):
    if not 0 <= cap <= 32 or block < 1:
        raise ValueError("invalid search limits")
    chol = linalg.cholesky(graph.metric, lower=True)
    white = snap.axes @ chol
    means = linalg.solve_triangular(chol, snap.stats.means.T, lower=True).T
    scale = np.linalg.norm(snap.text @ chol, axis=1)
    text_means = (snap.stats.means @ snap.text.T) / scale
    result = [_search(snap, i, graph, audit, white, means, text_means, cap, block)
              for i in range(len(snap.base.classes))]
    supports, ledger = zip(*result)
    rates = {}
    for name, indices in [("old", range(snap.n_old)), ("new", range(snap.n_old, len(ledger))),
                          ("all", range(len(ledger))),
                          ("incremental", np.flatnonzero(snap.births > 0)),
                          *((f"born_{t}", np.flatnonzero(snap.births == t))
                            for t in np.unique(snap.births))]:
        rows = [ledger[i] for i in indices]
        paths = [v for row in rows for v in row["path"]]
        changed = sum(bool(row["path"]) for row in rows)
        opportunities = sum(bool(r["rounds"] and r["rounds"][0]["later"]) for r in rows)
        available = sum(bool(r["rounds"] and r["rounds"][0]["candidates"]) for r in rows)
        late = sum(e["later"] for e in paths)
        with_late = sum(any(e["later"] for e in r["path"]) for r in rows)
        rates[name] = dict(classes=len(rows), changed=changed, fraction=changed / len(rows),
                           with_candidates=available, conditional=changed/available if available else None,
                           slots=len(paths), slot_fraction=len(paths)/(32*len(rows)),
                           histogram=np.bincount([len(r["path"]) for r in rows], minlength=cap+1),
                           states={s: sum(e["state"] == s for e in paths) for s in STATES},
                           later=late, later_opportunities=opportunities, later_classes=with_late,
                           later_fraction=late/len(paths) if paths else None,
                           later_conditional=with_late/opportunities if opportunities else None)
    return supports, dict(rows=ledger, rates=rates, reasons=REASONS)
