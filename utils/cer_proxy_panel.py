"""Diagnostics for fixed probe panels. Never feed these summaries into learning."""
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

from models.cer_joint_train import L1


def _rho(x, y):
    if not np.ptp(x) or not np.ptp(y):
        return None
    return float(spearmanr(x, y)[0])


def _relative(v, base):
    scale = np.linalg.norm(base)
    return float(np.linalg.norm(v-base) / scale) if scale else None


def _slots(swaps):
    positions = defaultdict(list)
    for s in swaps:
        positions[s["position"]].append(s)
    groups = Counter(gradient=2, random=2)
    if not positions or any(Counter(s["proposal"] for s in items) != groups
                            or len({s["slot"] for s in items}) != 1
                            or len({s["word"] for s in items}) != 4 for items in positions.values()):
        raise ValueError("expected two distinct proposals per method at each deletion")
    return positions


def _diversity(swaps, t):
    result = {}
    for method in ("gradient", "random"):
        items = [s for s in swaps if s["proposal"] == method]
        born = Counter(int(s["born"]) for s in items)
        if max(born) > t or any(not s["sources"] for s in items):
            raise ValueError("future or untraceable concept")
        result[method] = dict(n=len(items), unique_ids=len({s["word"] for s in items}),
                              unique_sources=len({c for s in items for c in s["sources"]}),
                              current=born[t], by_birth=dict(born))
    return result


def panel(U, W, active, pool, allowed, x, y, n_old, t, specs):
    """Re-evaluate the same free dictionary with and without each deletion."""
    free = np.setdiff1d(allowed, active)
    text = pool.axes[free]
    births = Counter(int(pool.records[i]["born"]) for i in free)
    counts = np.bincount(y, minlength=len(W))
    if (len(free) < 4 or max(births) > t or counts[:n_old].any()
            or (counts[n_old:] == 0).any() or len(counts) != len(W)):
        raise ValueError("invalid panel or class range")
    swaps = [dict(s, sources={src["class"] for src in pool.records[s["word"]]["sources"]})
             for s in specs if s["kind"] == "swap"]
    features = x / counts[y, None]

    def score(logits):
        p = softmax(logits, axis=1)
        p[np.arange(len(y)), y] -= 1
        g = (p.T @ features) / len(W)
        values = np.linalg.norm(np.maximum(abs(g @ text.T)-L1, 0.), axis=0)
        return g, values, np.lexsort((free, -values))

    z = x @ U.T
    full = z @ W.T
    g0, s0, order0 = score(full)
    first = order0[:2]
    slots, scores = [], []
    for pos, items in _slots(swaps).items():
        j = items[0]["slot"]
        g, s, order = score(full - np.outer(z[:, j], W[:, j]))
        scores.append(s)
        for item in items:
            idx = np.searchsorted(free, item["word"])
            if (idx == len(free) or free[idx] != item["word"]
                    or not np.isclose(s[idx], item["score"], rtol=1e-9, atol=1e-12)):
                raise ValueError("recorded proposal differs from its deleted-model score")
        # The norm and soft thresholding are nonexpansive. A positive margin
        # certifies that the full model's top two remain the top two after deletion.
        bound = np.linalg.norm((g-g0) @ text.T, axis=0)
        margin = (s0[first] - bound[first]).min() - (s0[order0[2:]] + bound[order0[2:]]).max()
        top = free[order[:2]]
        random = [r["word"] for r in items if r["proposal"] == "random"]
        slots.append(dict(
            position=pos, slot=j, removed_born=int(pool.records[active[j]]["born"]),
            relative_gradient=_relative(g, g0), relative_scores=_relative(s, s0),
            rho=_rho(s, s0), max_abs_shift=float(np.max(abs(s-s0))),
            top2=top.tolist(), top2_unchanged=set(first) == set(order[:2]),
            ordered_unchanged=bool(np.array_equal(first, order[:2])),
            certified=bool(margin > 0.), certificate_margin=float(margin),
            random_excluded_top2=bool(set(top).intersection(random)),
            positive_fraction=float(np.mean(s > 0.))))
    return dict(free=len(free), free_by_birth=dict(births), free_current_share=births[t]/len(free),
                proposal=_diversity(swaps, t), slots=slots, full_top2=free[first].tolist(),
                full_gap=float(s0[first[-1]]-s0[order0[2]]),
                between_rho=_rho(*scores) if len(scores) == 2 else None)


def _comparisons(pairs):
    """Positive differences favor random on old and gradient on new. Count exact ties."""
    n = len(pairs)
    old = np.asarray([r["old"]-g["old"] for g, r in pairs])
    new = np.asarray([g["new"]-r["new"] for g, r in pairs])
    old_wins, new_wins = int((old > 0).sum()), int((new > 0).sum())
    return dict(pairs=n, positions=len({g["position"] for g, _ in pairs}),
                random_old_wins=old_wins, gradient_new_wins=new_wins,
                random_old_rate=old_wins/n if n else None, gradient_new_rate=new_wins/n if n else None,
                tradeoff=int(((old > 0) & (new > 0)).sum()),
                old_ties=int((old == 0).sum()), new_ties=int((new == 0).sum()))


def matched(rows, truth, t):
    """Post-seal only. Cross the two methods within the original slot, epoch and budget.

    Pairs share actions and cannot be interpreted as independent trials. For a
    multi-source ID, same_source means at least one visible owner in common.
    """
    if len({(r["epoch"], r["budget"]) for r in rows}) != 1:
        raise ValueError("mixed probe times or budgets")
    keep, = (r for r in rows if r["spec"]["kind"] == "keep")
    base_old = truth[keep["point"]]["value"]
    base_new = keep["fit"]["current_ce"]
    swaps = [dict(r["spec"], old=base_old-truth[r["point"]]["value"],
                  new=base_new-r["fit"]["current_ce"], feasible=r["feasible"])
             for r in rows if r["spec"]["kind"] == "swap"]
    methods = _diversity(swaps, t)
    for name, summary in methods.items():
        items = [a for a in swaps if a["proposal"] == name]
        summary.update(old_better=sum(a["old"] > 0 for a in items),
                       new_better=sum(a["new"] > 0 for a in items),
                       both_better=sum(a["old"] > 0 and a["new"] > 0 for a in items),
                       feasible=sum(a["feasible"] for a in items))
    pairs, slots = [], []
    for pos, items in _slots(swaps).items():
        gradient = [a for a in items if a["proposal"] == "gradient"]
        random = [a for a in items if a["proposal"] == "random"]
        pairs.extend(product(gradient, random))
        score = [a["score"] for a in items]
        slots.append(dict(
            position=pos, slot=items[0]["slot"],
            rho_old=_rho(score, [a["old"] for a in items]),
            rho_new=_rho(score, [a["new"] for a in items]),
            best_random_old=max(a["old"] for a in random) > max(a["old"] for a in gradient),
            best_gradient_new=max(a["new"] for a in gradient) > max(a["new"] for a in random)))
    same_birth = [(g, r) for g, r in pairs if g["born"] == r["born"]]
    same_source = [(g, r) for g, r in pairs if set(g["sources"]).intersection(r["sources"])]
    comparisons = dict(
        all=_comparisons(pairs),
        same_current=_comparisons([(g,r) for g,r in pairs if (g["born"] == t) == (r["born"] == t)]),
        same_birth=_comparisons(same_birth), same_source=_comparisons(same_source),
        same_birth_source=_comparisons([(g,r) for g,r in same_source if g["born"] == r["born"]]))
    return dict(proposal=methods, slots=slots, comparisons=comparisons)
