"""Deterministic feature-only fixtures. Run directly for a T10-sized resource check."""
from collections import Counter
from time import perf_counter

import numpy as np

from models.cer_e0 import fit_head
from utils.cer_competition import build_graph, exchange_support, margins, semantic_audit, slopes
from utils.cer_joint import (Coordinates, direct_margins, line_search, noise_budget, overall,
                             solve_direction, solve_joint)
from utils.cer_resources import PhaseResources
from utils.cer_snapshot import Snapshot, refit
from utils.cer_statistics import Moments, unit_rows


def fixture(seed=1, n=6, new=3, d=45, m=90, samples=30):
    rng = np.random.RandomState(seed)
    labels = tuple(map(int, rng.permutation(n+new)))
    centers = rng.randn(n+new, d)*.32
    x = unit_rows(centers.repeat(samples, axis=0)+rng.randn((n+new)*samples, d))
    y = np.repeat(labels, samples)
    stats = Moments.from_task(x, y, labels)
    old = Moments.from_task(x[:n*samples], y[:n*samples], labels[:n])
    axes = unit_rows(rng.randn(m, d))
    axes[-1] = axes[-2]
    learned = np.where(np.arange(m) % 2, 0, -1)
    first = max(32, int(.85*m))
    learned[first:] = np.where(learned[first:] >= 0, 1, -1)
    raw = axes.copy()
    raw[learned >= 0] = unit_rows(raw[learned >= 0] + rng.randn(sum(learned >= 0), d)*.001)
    words = tuple(dict(id=j, born=int(j >= first), text=f"token{j}", flags=[],
                       sources=[dict(task=int(j >= first), **{"class": labels[0 if j < first else n]})])
                  for j in range(m))
    support = tuple(tuple(map(int, rng.choice(first if i < n else m, 32, replace=False)))
                    for i in range(n+new))
    penalty = np.array([r["raw_penalty"] for r in fit_head(stats, raw, support).fit])
    head = refit(stats, axes, support, penalty)
    return Snapshot(1, stats, old, raw, axes, head, penalty, np.r_[np.zeros(n,int),np.ones(new,int)],
                    words, learned, learned.copy()), {c: f"class{c}" for c in labels}


def inspect_directions(snap, graph, anchor, final, report):
    """Probe the alternative at each actual iterate, without taking that step."""
    coords = Coordinates(snap, anchor)
    origin = direct_margins(snap, graph, anchor)
    floors = graph.floors(origin, snap.stats.counts)
    x = np.zeros(coords.initial.size)
    head = anchor
    counts = Counter()
    for turn in report["iterations"]:
        if "accepted" not in turn:
            break
        attempt = turn["attempts"][turn["selected_attempt"]]
        for trial in attempt["rejected"]:
            reasons = [k for k in trial["failures"] if k != "protection"]
            if "protection" in trial["failures"]:
                reasons.extend(trial["failed_protections"])
            counts.update(["+".join(reasons)])
        a = turn["accepted"]
        m, std, _ = margins(snap.stats, slopes(head, snap.axes), head.bias, graph.metric)
        _, g = coords.gradients(head, graph, m, std)
        normal = -x/np.linalg.norm(x) if turn["boundary"] else None
        direction = solve_direction(g, normal, strict=True)
        print("ordinary", turn["iteration"], attempt["eta"], attempt["derivatives"],
              a["actual"], a["protection_slack"]/a["protection_tol"])
        if direction.eta > 0:
            alternative, _ = line_search(coords, graph, x, head, m, origin, floors,
                                         report["budget"], direction)
            if alternative is not None:
                probe = alternative[-1]
                print("strict probe", probe["backtracks"], probe["actual"],
                      probe["min_gain"]/a["min_gain"], probe["used_fraction"])
        x = x+a["delta_x"]
        head = coords.decode(x)
    np.testing.assert_allclose(head.weight, final.weight, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(head.bias, final.bias, rtol=1e-10, atol=1e-12)
    i, j = np.triu_indices(len(final.classes), 1)
    def normals(h):
        a = slopes(h, snap.axes)
        v = a[i]-a[j]
        return v/np.linalg.norm(v, axis=1)[:, None]
    cos = np.sum(normals(anchor)*normals(final), axis=1)
    print("rejections", counts, "pair rotation degrees p50/p95/max",
          np.percentile(np.degrees(np.arccos(np.clip(cos, -1, 1))), [50, 95, 100]))


def benchmark(diagnostics=False):
    with PhaseResources("cpu") as timer:
        start = perf_counter()
        snap, names = fixture(17, 95, 5, 512, 7092, 400)
        print("fixture", perf_counter()-start, flush=True)
        start = perf_counter()
        audit = semantic_audit(snap, names)
        graph = build_graph(snap)
        budget = noise_budget(snap, graph)
        print("graph/audit", perf_counter()-start, budget, flush=True)
        start = perf_counter()
        support, ledger = exchange_support(snap, graph, audit)
        h10 = refit(snap.stats, snap.axes, support, snap.penalties)
        assert all(len(set(ids)) == 32 and len(set(ids)-set(before)) <= 4
                   for ids, before in zip(support, snap.base.support))
        print("pair comparisons", sum(step["counts"]["total"] for row in ledger["rows"]
                                      for step in row["rounds"]))
        print("exchange/refit", perf_counter()-start, ledger["rates"]["all"], flush=True)
        heads = {"R00": snap.base, "R10": h10}
        for ref, name in (("R00", "R01"), ("R10", "R11")):
            start = perf_counter()
            heads[name], _, report = solve_joint(snap, heads[ref], graph, budget, strategy="A")
            assert report["used"] <= budget*(1+1e-8) and report["local_safe"]
            print("steps", [(k["accepted"]["backtracks"], k["accepted"]["min_gain"])
                            for k in report["iterations"] if "accepted" in k])
            print(name, perf_counter()-start, report["stop"], report["accepted"], report["used"],
                  report["final"]-report["initial"], flush=True)
            if diagnostics:
                inspect_directions(snap, graph, heads[ref], heads[name], report)
        total, _ = overall(snap, graph, heads)
        print("overall", [(k, v["passed"], v["violations"]) for k, v in total.items()])
    print(timer.report())


if __name__ == "__main__":
    benchmark()
